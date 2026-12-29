//! `visloc_vio_node`'s degeneracy watch: parameters, monitor and diagnostics.
//!
//! Each estimate carries [`crate::vio::VioEstimate::degeneracy`]
//! (`visloc_localization::vio_degeneracy`): how well the newest frame's view
//! of the window's landmarks determines its pose. Facing a blank wall, the
//! ground or a distant scene, the images stop constraining part of the motion
//! and the VIO coasts on its IMU. [`DegeneracyMonitor`] flags a rolling
//! median of the position's largest one-sigma above a bound; a frame with too
//! few observations to tell counts as degenerate. The bound belongs to the
//! platform: set it from healthy runs (docs/localization_integrity.md; on
//! Newer College's handheld Alphasense, 2.5 cm, twice the healthy maximum).
//! The flag says the images have gone weak, not that the pose has drifted:
//! the IMU bridges a moderate loss.

use std::collections::VecDeque;

use visloc_localization::VioDegeneracy;

use crate::msgs::{DiagnosticArray, DiagnosticStatus, Header, KeyValue, Time};
use crate::params::NodeArgs;

/// `vio_degeneracy*` parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DegeneracyParams {
    /// Bound on the rolling median of the position's largest one-sigma (m).
    pub max_position_stddev_m: f64,
    /// Rolling window (s).
    pub window_s: f64,
}

impl DegeneracyParams {
    /// Reads every `vio_degeneracy*` parameter (so unknown ones still fail);
    /// `None` unless `vio_degeneracy` is on.
    pub fn from_args(args: &NodeArgs) -> Result<Option<Self>, String> {
        let enabled = args.flag("vio_degeneracy", false)?;
        let params = Self {
            max_position_stddev_m: args
                .parsed_or("vio_degeneracy_max_position_stddev_m", 0.0f64)?,
            window_s: args.parsed_or("vio_degeneracy_window_s", 1.0f64)?,
        };
        if !enabled {
            return Ok(None);
        }
        if !(params.max_position_stddev_m > 0.0 && params.window_s > 0.0) {
            return Err(
                "vio_degeneracy needs vio_degeneracy_max_position_stddev_m above 0 (the \
                 platform's bound; see docs/localization_integrity.md) and a positive \
                 vio_degeneracy_window_s"
                    .into(),
            );
        }
        Ok(Some(params))
    }
}

/// The monitor's verdict on one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct DegeneracyStatus {
    /// Rolling median of the position's largest one-sigma (m; infinite when
    /// most frames in the window had too few observations), once the
    /// samples span the window.
    pub median_position_stddev_m: Option<f64>,
    pub flagged: bool,
}

/// Rolling median of the position's one-sigma against a bound.
#[derive(Clone, Debug)]
pub struct DegeneracyMonitor {
    params: DegeneracyParams,
    samples: VecDeque<(i64, f64)>,
    flagged_frames: u64,
}

impl DegeneracyMonitor {
    pub const fn new(params: DegeneracyParams) -> Self {
        Self {
            params,
            samples: VecDeque::new(),
            flagged_frames: 0,
        }
    }

    pub const fn params(&self) -> &DegeneracyParams {
        &self.params
    }

    /// Frames flagged since the start.
    pub const fn flagged_frames(&self) -> u64 {
        self.flagged_frames
    }

    /// Drops the samples, after the estimator was reset.
    pub fn reset(&mut self) {
        self.samples.clear();
    }

    pub fn update(
        &mut self,
        stamp_ns: i64,
        degeneracy: Option<&VioDegeneracy>,
    ) -> DegeneracyStatus {
        let value = degeneracy.map_or(f64::INFINITY, |d| d.position_stddev_m);
        if self
            .samples
            .back()
            .is_some_and(|(last, _)| stamp_ns <= *last)
        {
            self.samples.clear();
        }
        self.samples.push_back((stamp_ns, value));
        let window_ns = (self.params.window_s * 1e9) as i64;
        while self
            .samples
            .front()
            .is_some_and(|(stamp, _)| stamp_ns - stamp > window_ns)
        {
            self.samples.pop_front();
        }
        let spans = self
            .samples
            .front()
            .is_some_and(|(stamp, _)| stamp_ns - stamp >= window_ns * 9 / 10);
        let median = spans.then(|| {
            let mut values: Vec<f64> = self.samples.iter().map(|(_, v)| *v).collect();
            values.sort_by(f64::total_cmp);
            let mid = values.len() / 2;
            if values.len().is_multiple_of(2) {
                0.5 * (values[mid - 1] + values[mid])
            } else {
                values[mid]
            }
        });
        let flagged = median.is_some_and(|m| m > self.params.max_position_stddev_m);
        if flagged {
            self.flagged_frames += 1;
        }
        DegeneracyStatus {
            median_position_stddev_m: median,
            flagged,
        }
    }
}

/// The body axis a unit vector points along most (`x`, `y` or `z`; an
/// eigenvector's sign is arbitrary, so none is given).
pub fn axis_name(axis: &nalgebra::Vector3<f64>) -> &'static str {
    let index = axis
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map_or(0, |(index, _)| index);
    ["x", "y", "z"][index]
}

/// `/diagnostics` for one frame: WARN while flagged, OK otherwise.
pub fn degeneracy_msg(
    stamp: Time,
    params: &DegeneracyParams,
    status: &DegeneracyStatus,
    degeneracy: Option<&VioDegeneracy>,
    flagged_frames: u64,
    node_name: &str,
) -> DiagnosticArray {
    let format_m = |value: Option<f64>| value.map_or_else(String::new, |v| format!("{v:.4}"));
    let (level, message) = if status.flagged {
        (
            DiagnosticStatus::WARN,
            format!(
                "VIO degeneracy: the images constrain the pose weakly (position 1-sigma {} m, \
                 bound {} m); the IMU carries it{}",
                format_m(status.median_position_stddev_m),
                params.max_position_stddev_m,
                degeneracy.map_or_else(String::new, |d| format!(
                    ", least along IMU {}",
                    axis_name(&d.weakest_position_axis)
                ))
            ),
        )
    } else if status.median_position_stddev_m.is_none() {
        (
            DiagnosticStatus::OK,
            "VIO degeneracy: collecting the first window".to_owned(),
        )
    } else {
        (
            DiagnosticStatus::OK,
            "VIO degeneracy: within bounds".to_owned(),
        )
    };
    let value = |key: &str, value: String| KeyValue {
        key: key.to_owned(),
        value,
    };
    let mut values = vec![
        value(
            "median_position_stddev_m",
            format_m(status.median_position_stddev_m),
        ),
        value(
            "max_position_stddev_m",
            format!("{}", params.max_position_stddev_m),
        ),
        value("window_s", format!("{}", params.window_s)),
        value("flagged", status.flagged.to_string()),
        value("flagged_frames", flagged_frames.to_string()),
    ];
    if let Some(d) = degeneracy {
        let axis = &d.weakest_position_axis;
        values.extend([
            value("observations", d.observations.to_string()),
            value("position_stddev_m", format!("{:.4}", d.position_stddev_m)),
            value(
                "weakest_position_axis_imu",
                format!("{:.3},{:.3},{:.3}", axis.x, axis.y, axis.z),
            ),
            value(
                "translation_stddev_m",
                format!("{:.4}", d.translation_stddev_m),
            ),
            value(
                "weakest_direction_stddev_m",
                format!("{:.4}", d.weakest_direction_stddev_m()),
            ),
            value("median_range_m", format!("{:.2}", d.median_range_m)),
        ]);
    } else {
        values.push(value("observations", "too few".to_owned()));
    }
    DiagnosticArray {
        header: Header::new(stamp, ""),
        status: vec![DiagnosticStatus {
            level,
            name: format!("{node_name}: VIO degeneracy"),
            message,
            hardware_id: String::new(),
            values,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Vector3, Vector6};

    fn parse(arguments: &[&str]) -> Result<Option<DegeneracyParams>, String> {
        let args = NodeArgs::parse(arguments.iter().copied()).expect("parses");
        DegeneracyParams::from_args(&args)
    }

    fn degeneracy(position_stddev_m: f64) -> VioDegeneracy {
        VioDegeneracy {
            observations: 50,
            median_range_m: 10.0,
            min_information_eigenvalue: 100.0,
            weakest_direction: Vector6::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            position_stddev_m,
            position_min_stddev_m: 0.001,
            weakest_position_axis: Vector3::new(0.1, -0.9, 0.2),
            rotation_stddev_rad: 0.001,
            translation_stddev_m: position_stddev_m,
            weakest_translation_axis: Vector3::x(),
        }
    }

    #[test]
    fn off_by_default_and_needs_the_platforms_bound() {
        assert_eq!(parse(&[]).expect("ok"), None);
        assert!(parse(&["--vio-degeneracy"]).is_err());
        let params = parse(&[
            "--ros-args",
            "-p",
            "vio_degeneracy:=true",
            "-p",
            "vio_degeneracy_max_position_stddev_m:=0.025",
        ])
        .expect("ok")
        .expect("on");
        assert_eq!(
            params,
            DegeneracyParams {
                max_position_stddev_m: 0.025,
                window_s: 1.0
            }
        );
    }

    #[test]
    fn flags_a_median_above_the_bound_and_a_view_too_poor_to_tell() {
        let mut monitor = DegeneracyMonitor::new(DegeneracyParams {
            max_position_stddev_m: 0.025,
            window_s: 1.0,
        });
        let step = 100_000_000;
        let mut stamp = 0;
        // A healthy second: not flagged, the window is collected.
        for _ in 0..=10 {
            let status = monitor.update(stamp, Some(&degeneracy(0.004)));
            assert!(!status.flagged);
            stamp += step;
        }
        assert!(monitor
            .update(stamp, Some(&degeneracy(0.004)))
            .median_position_stddev_m
            .is_some());
        // One bad frame does not move the median.
        stamp += step;
        assert!(!monitor.update(stamp, Some(&degeneracy(0.5))).flagged);
        // A run of weak frames and frames with too few observations does.
        let mut flagged = false;
        for index in 0..10 {
            stamp += step;
            let sample = (index % 2 == 0).then(|| degeneracy(0.04));
            flagged = monitor.update(stamp, sample.as_ref()).flagged;
        }
        assert!(flagged);
        assert!(monitor.flagged_frames() > 0);
        let status = monitor.update(stamp + step, Some(&degeneracy(0.04)));
        let msg = degeneracy_msg(
            Time::from_nanos(stamp),
            monitor.params(),
            &status,
            Some(&degeneracy(0.04)),
            monitor.flagged_frames(),
            "vio",
        );
        assert_eq!(msg.status[0].level, DiagnosticStatus::WARN);
        assert!(msg.status[0].message.contains("IMU y"), "{msg:?}");
    }
}
