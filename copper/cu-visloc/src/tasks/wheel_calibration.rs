//! [`WheelCalibrationTask`]: the wheel odometry, calibrated while the robot
//! drives against the VIO and the map, as `visloc_wheel_calibration_node`
//! does it ([`visloc_map_localize::wheel_odom`]).

use std::path::PathBuf;

use cu29::prelude::*;
use nalgebra::Vector3;
use serde::Deserialize;
use visloc_core::geometry::SE3;
use visloc_localization::{
    GyroWheelConfig, GyroWheelOdometry, WheelCalibrationConfig, WheelCalibrationEstimate,
};
use visloc_map_localize::wheel_odom::{
    CalibrationProgress, SavedCalibration, WheelOdomCalibrator, WheelOutput,
};

use super::{bool_or_int, config_error, task_config};
use crate::msgs::{se3_arrays, se3_from_arrays, ImuBatch, VioFeedback, VioPose, WheelOdometry};

/// [`WheelCalibrationTask`]'s keys, named as
/// `visloc_wheel_calibration_node`'s parameters.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WheelCalibrationTaskConfig {
    /// JSON calibration: applied from the start if the file exists, and
    /// written at each new estimate.
    pub calibration_file: Option<PathBuf>,
    /// The VIO's offset once the wheel odometry has turned and travelled
    /// this much over this many pairs; the map's scale once its
    /// localizations span `min_travel_m`.
    pub min_turn_deg: f64,
    pub min_travel_m: f64,
    pub min_pairs: usize,
    /// Map localizations for the lean (and the scale).
    pub min_fixes: usize,
    /// Refit this often (s); 0 keeps the first estimate, or the saved one.
    pub refine_s: f64,
    /// Fit over this many seconds of pairs; 0 keeps them all.
    pub window_s: f64,
    /// Each stretch of this many seconds of VIO pairs, or of map
    /// localizations, gets its own heading against them (0: one for all).
    pub segment_s: f64,
    pub fix_segment_s: f64,
    /// Level the body against gravity (assumes a level floor). Also accepts
    /// 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub level: bool,
    /// Turn the wheels' travel by the gyro's heading instead of the wheels'
    /// own. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub gyro_heading: bool,
    /// Output at the map's scale. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub apply_scale: bool,
    /// Pass the wheel odometry through until calibrated. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub publish_uncalibrated: bool,
    /// `T_imu_wheel`: the wheel odometry's body (`base_link`) in the IMU
    /// (VIO body) frame, as in the fusion tasks.
    pub imu_from_wheel_translation: [f64; 3],
    pub imu_from_wheel_rotation_xyzw: [f64; 4],
}

impl Default for WheelCalibrationTaskConfig {
    fn default() -> Self {
        let defaults = WheelCalibrationConfig::default();
        Self {
            calibration_file: None,
            min_turn_deg: defaults.min_turn_deg,
            min_travel_m: defaults.min_travel_m,
            min_pairs: defaults.min_pairs,
            min_fixes: defaults.min_fixes,
            refine_s: 5.0,
            window_s: 120.0,
            segment_s: defaults.segment_s,
            fix_segment_s: defaults.fix_segment_s,
            level: defaults.level,
            gyro_heading: true,
            apply_scale: true,
            publish_uncalibrated: true,
            imu_from_wheel_translation: [0.0; 3],
            imu_from_wheel_rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl WheelCalibrationTaskConfig {
    /// The calibration's settings.
    pub fn calibration(&self) -> Result<WheelCalibrationConfig, String> {
        let non_negative = [
            ("refine_s", self.refine_s),
            ("window_s", self.window_s),
            ("segment_s", self.segment_s),
            ("fix_segment_s", self.fix_segment_s),
            ("min_turn_deg", self.min_turn_deg),
            ("min_travel_m", self.min_travel_m),
        ];
        if let Some((name, value)) = non_negative
            .iter()
            .find(|(_, value)| !(*value >= 0.0 && value.is_finite()))
        {
            return Err(format!(
                "`{name}` must be a non-negative number, got {value}"
            ));
        }
        Ok(WheelCalibrationConfig {
            min_turn_deg: self.min_turn_deg,
            min_travel_m: self.min_travel_m,
            min_pairs: self.min_pairs,
            min_fixes: self.min_fixes,
            window_s: self.window_s,
            segment_s: self.segment_s,
            fix_segment_s: self.fix_segment_s,
            level: self.level,
            ..WheelCalibrationConfig::default()
        })
    }

    fn imu_from_wheel(&self) -> SE3 {
        se3_from_arrays(
            self.imu_from_wheel_translation,
            self.imu_from_wheel_rotation_xyzw,
        )
    }
}

/// Diagnostics of a [`WheelCalibrationTask`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WheelCalibrationCounters {
    /// Wheel poses in, and those output calibrated.
    pub wheel_poses: u64,
    pub calibrated: u64,
    /// New estimates taken over (each one written to `calibration_file`).
    pub estimates: u64,
    /// VIO poses paired with (bridged ones are left out: they come from the
    /// wheels), and map localizations.
    pub vio_poses: u64,
    pub map_fixes: u64,
    /// Failed writes of `calibration_file`, and the last error.
    pub save_failures: u64,
    pub last_save_error: Option<String>,
}

/// `visloc_wheel_calibration_node` as a Copper task. It fits, in the plane,
/// where the wheel odometry is measured on the body (the offset), the
/// body's lean and the map's scale, against the VIO and map localization's
/// localizations ([`visloc_map_localize::wheel_odom`]), and outputs each
/// wheel pose as the body's pose: levelled, at the map's scale, continuous
/// wherever a new estimate takes over. Before the first estimate it passes
/// the wheel odometry through. With an IMU, the wheels' heading comes from
/// the gyro (wheels slip in turns).
///
/// Inputs, in connection order: [`WheelOdometry`] (raw, from the wheel
/// driver), [`ImuBatch`] (any IMU on the robot; its stamps on the wheel
/// odometry's clock), [`VioPose`] and [`VioFeedback`] (from a
/// [`crate::feedback::VioFeedbackLoopSource`]: map localization's
/// localizations, [`VioFeedback::map_fixes`]). Output: [`WheelOdometry`],
/// the calibrated pose with the twist as received, for
/// [`super::MapLocalizeFusionTask`]'s `wheel_fusion`. The VIO's
/// `wheel_velocity` takes the raw wheel odometry.
///
/// The VIO is assumed not to reset (a reset changes its world frame); with
/// the wheel bridge, [`super::BasaltVioFusionTask`]'s output frame does not.
///
/// Configuration: [`WheelCalibrationTaskConfig`].
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct WheelCalibrationTask {
    #[reflect(ignore)]
    calibrator: WheelOdomCalibrator,
    #[reflect(ignore)]
    gyro: Option<GyroWheelOdometry>,
    #[reflect(ignore)]
    calibration_file: Option<PathBuf>,
    #[reflect(ignore)]
    imu_from_wheel: SE3,
    publish_uncalibrated: bool,
    #[reflect(ignore)]
    counters: WheelCalibrationCounters,
}

impl Freezable for WheelCalibrationTask {}

impl WheelCalibrationTask {
    /// Builds the task outside a Copper runtime.
    pub fn open(config: &WheelCalibrationTaskConfig) -> Result<Self, String> {
        let imu_from_wheel = config.imu_from_wheel();
        let mut calibrator = WheelOdomCalibrator::new(config.calibration()?)
            .with_scale(config.apply_scale)
            .with_refine_s(config.refine_s);
        calibrator.set_imu_from_body(imu_from_wheel.clone());
        if let Some(path) = config
            .calibration_file
            .as_ref()
            .filter(|path| path.exists())
        {
            let text = std::fs::read_to_string(path)
                .map_err(|error| format!("reading {}: {error}", path.display()))?;
            calibrator = calibrator.with_prior(SavedCalibration::from_json(&text)?.estimate());
        }
        Ok(Self {
            calibrator,
            gyro: config
                .gyro_heading
                .then(|| GyroWheelOdometry::new(GyroWheelConfig::default())),
            calibration_file: config.calibration_file.clone(),
            imu_from_wheel,
            publish_uncalibrated: config.publish_uncalibrated,
            counters: WheelCalibrationCounters::default(),
        })
    }

    pub fn counters(&self) -> &WheelCalibrationCounters {
        &self.counters
    }

    /// The estimate in use, if any.
    pub fn estimate(&self) -> Option<&WheelCalibrationEstimate> {
        self.calibrator.estimate()
    }

    pub fn progress(&self) -> CalibrationProgress {
        self.calibrator.progress()
    }

    /// Feeds one cycle's inputs; returns the wheel pose as the body's.
    pub fn feed(
        &mut self,
        wheel: Option<&WheelOdometry>,
        imu: Option<&ImuBatch>,
        vio: Option<&VioPose>,
        feedback: Option<&VioFeedback>,
    ) -> Option<WheelOdometry> {
        if let (Some(gyro), Some(imu)) = (&mut self.gyro, imu) {
            for sample in &imu.samples {
                gyro.add_imu(
                    sample.stamp_ns,
                    &Vector3::from(sample.gyro_rad_s),
                    &Vector3::from(sample.accel_m_s2),
                );
            }
        }
        if let Some(vio) = vio.filter(|vio| !vio.on_wheels) {
            self.counters.vio_poses += 1;
            self.calibrator.add_vio(vio.camera_stamp_ns, &vio.se3());
        }
        for fix in feedback
            .into_iter()
            .flat_map(|feedback| &feedback.map_fixes)
        {
            self.counters.map_fixes += 1;
            let map_from_wheel = fix.se3().compose(&self.imu_from_wheel);
            self.calibrator.add_fix(fix.stamp_ns, &map_from_wheel);
        }
        let wheel = wheel?;
        self.counters.wheel_poses += 1;
        let mut odom_from_wheel = wheel.se3();
        if let Some(gyro) = &mut self.gyro {
            odom_from_wheel = gyro.wheel(wheel.stamp_ns, &odom_from_wheel);
        }
        let output = self.calibrator.wheel(wheel.stamp_ns, &odom_from_wheel);
        match &output {
            WheelOutput::PassThrough(_) if !self.publish_uncalibrated => return None,
            WheelOutput::PassThrough(_) => {}
            WheelOutput::Calibrated(_) => self.counters.calibrated += 1,
            WheelOutput::Updated(_, estimate) => {
                self.counters.calibrated += 1;
                self.counters.estimates += 1;
                self.save(estimate);
            }
        }
        let (translation, rotation_xyzw) = se3_arrays(output.pose());
        Some(WheelOdometry {
            translation,
            rotation_xyzw,
            ..wheel.clone()
        })
    }

    fn save(&mut self, estimate: &WheelCalibrationEstimate) {
        let Some(path) = &self.calibration_file else {
            return;
        };
        if let Err(error) = std::fs::write(path, SavedCalibration::from(estimate).to_json()) {
            self.counters.save_failures += 1;
            self.counters.last_save_error = Some(format!("writing {}: {error}", path.display()));
        }
    }
}

impl CuTask for WheelCalibrationTask {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, WheelOdometry, ImuBatch, VioPose, VioFeedback);
    type Output<'m> = output_msg!(WheelOdometry);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: WheelCalibrationTaskConfig = task_config("WheelCalibrationTask", config)?;
        Self::open(&config).map_err(|error| config_error("WheelCalibrationTask", error))
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        let (wheel, imu, vio, feedback) = *input;
        match self.feed(
            wheel.payload(),
            imu.payload(),
            vio.payload(),
            feedback.payload(),
        ) {
            Some(calibrated) => output.set_payload(calibrated),
            None => output.clear_payload(),
        }
        Ok(())
    }
}
