//! The Copper tasks.
//!
//! | task | kind | inputs -> outputs |
//! |---|---|---|
//! | [`BasaltVioTask`] | `CuTask` | [`ImuBatch`], [`CameraFrame`] -> [`VioPose`] |
//! | [`EurocSource`] | `CuSrcTask` | -> [`ImuBatch`], [`CameraFrame`] (EuRoC playback) |
//! | [`TumTrajectorySink`] | `CuSinkTask` | [`VioPose`] -> TUM trajectory file |
//!
//! Their configuration comes from the task's `config: {...}` map in the
//! Copper RON file; see each task's `*Config` struct for the keys.

use std::io::Write as _;
use std::path::PathBuf;

use cu29::prelude::*;
use serde::Deserialize;
use visloc_basalt::EurocSensorDataset;

use crate::msgs::{CameraFrame, GrayImage16, ImuBatch, ImuMeasurement, VioPose};
use crate::pipeline::{ThreadedVio, VioEvent, VioPipeline};
use crate::vio::{VioOptions, VioSetup};

fn config_error(task: &str, error: impl std::fmt::Display) -> CuError {
    CuError::from(format!("{task}: {error}"))
}

fn task_config<T: for<'de> Deserialize<'de> + Default>(
    task: &str,
    config: Option<&ComponentConfig>,
) -> CuResult<T> {
    match config {
        Some(config) => config
            .deserialize_into::<T>()
            .map_err(|error| config_error(task, format!("config: {error:?}"))),
        None => Ok(T::default()),
    }
}

fn bool_or_int<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Flag {
        Bool(bool),
        Int(i64),
    }
    Ok(match Flag::deserialize(deserializer)? {
        Flag::Bool(value) => value,
        Flag::Int(value) => value != 0,
    })
}

/// [`BasaltVioTask`]'s configuration keys.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BasaltVioConfig {
    /// Basalt calibration JSON (`{"value0": {...}}`). Required.
    pub calibration: Option<PathBuf>,
    /// Basalt VIO config JSON. Required.
    pub config: Option<PathBuf>,
    /// Monocular-inertial VIO on this camera of the calibration; unset is
    /// stereo.
    pub mono_camera: Option<usize>,
    /// Seed KLT with the IMU rotation.
    pub imu_seed_klt: bool,
    /// Overrides `config.vio_max_iterations`.
    pub max_iterations: Option<u32>,
    /// Keep the online demo's urgent-keyframe defaults (config values win).
    pub urgent_keyframes: bool,
    /// Frames waiting for IMU coverage before the oldest is dropped.
    pub max_queued_frames: usize,
    /// IMU samples buffered before the oldest is dropped.
    pub imu_capacity: usize,
    /// Run the estimator on its own thread (see [`crate::pipeline`]). Off by
    /// default: inline is deterministic per Copper cycle. Also accepts 0/1,
    /// since Copper's `Node::set_param` cannot set a bool.
    #[serde(deserialize_with = "bool_or_int")]
    pub threaded: bool,
}

impl Default for BasaltVioConfig {
    fn default() -> Self {
        Self {
            calibration: None,
            config: None,
            mono_camera: None,
            imu_seed_klt: false,
            max_iterations: None,
            urgent_keyframes: true,
            max_queued_frames: 4,
            imu_capacity: 4000,
            threaded: false,
        }
    }
}

impl BasaltVioConfig {
    pub fn build_pipeline(&self) -> Result<VioPipeline, String> {
        let calibration = self
            .calibration
            .as_ref()
            .ok_or("`calibration` is required")?;
        let config = self.config.as_ref().ok_or("`config` is required")?;
        let options = VioOptions {
            urgent_keyframes: self.urgent_keyframes,
            imu_seed_klt: self.imu_seed_klt,
            max_iterations: self.max_iterations,
            mono_camera: self.mono_camera,
        };
        let setup = VioSetup::from_files(calibration, config, &options)?;
        VioPipeline::new(setup, self.max_queued_frames, self.imu_capacity)
    }
}

enum Runner {
    Inline(Box<VioPipeline>),
    Threaded(ThreadedVio),
}

/// Diagnostics of a [`BasaltVioTask`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VioCounters {
    pub poses: u64,
    pub skipped: u64,
    pub resets: u64,
    pub invalid_frames: u64,
    pub invalid_imu: u64,
}

/// Stereo- (or mono-) inertial VIO: the repository's Basalt port.
///
/// Inputs, in connection order: the IMU readings ([`ImuBatch`]) and the
/// camera frames ([`CameraFrame`]); either may be absent in a cycle. Each
/// cycle it runs every frame whose IMU interval is complete and outputs the
/// newest estimate (no payload when none finished). Basalt's state cannot be
/// frozen, so Copper keyframes do not capture it: a replay re-runs the
/// estimator from the start of the log.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct BasaltVioTask {
    #[reflect(ignore)]
    runner: Option<Runner>,
    #[reflect(ignore)]
    counters: VioCounters,
}

impl Freezable for BasaltVioTask {}

impl BasaltVioTask {
    pub const fn counters(&self) -> VioCounters {
        self.counters
    }

    /// Feeds one cycle's inputs; returns the newest pose finished.
    pub fn feed(&mut self, imu: Option<&ImuBatch>, frame: Option<&CameraFrame>) -> Option<VioPose> {
        let runner = self.runner.as_mut()?;
        let samples: Vec<_> = imu
            .map(|batch| batch.samples.iter())
            .into_iter()
            .flatten()
            .filter_map(|measurement| {
                let sample = measurement.to_basalt();
                if sample.is_none() {
                    self.counters.invalid_imu += 1;
                }
                sample
            })
            .collect();
        let images = frame.and_then(|frame| {
            let left = frame.left.to_basalt().ok()?;
            let right = match &frame.right {
                Some(right) => Some(right.to_basalt().ok()?),
                None => None,
            };
            Some((frame.stamp_ns, left, right))
        });
        if frame.is_some() && images.is_none() {
            self.counters.invalid_frames += 1;
        }
        let events = match runner {
            Runner::Inline(pipeline) => {
                for sample in samples {
                    pipeline.push_imu(sample);
                }
                if let Some((stamp, left, right)) = images {
                    pipeline.push_frame(stamp, left, right);
                }
                pipeline.step()
            }
            Runner::Threaded(worker) => {
                worker.push_imu(samples);
                if let Some((stamp, left, right)) = images {
                    worker.push_frame(stamp, left, right);
                }
                worker.drain()
            }
        };
        self.absorb(events)
    }

    /// Stops a threaded estimator after it has processed every input fed so
    /// far, returning the newest pose it still finished.
    pub fn flush(&mut self) -> Option<VioPose> {
        match self.runner.take() {
            Some(Runner::Threaded(worker)) => {
                let events = worker.finish();
                self.absorb(events)
            }
            other => {
                self.runner = other;
                None
            }
        }
    }

    fn absorb(&mut self, events: Vec<VioEvent>) -> Option<VioPose> {
        let mut newest = None;
        for event in events {
            match event {
                VioEvent::Pose(pose) => {
                    self.counters.poses += 1;
                    newest = Some(pose);
                }
                VioEvent::Skipped(_) => self.counters.skipped += 1,
                VioEvent::Reset(_) => self.counters.resets += 1,
            }
        }
        newest
    }
}

impl CuTask for BasaltVioTask {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, ImuBatch, CameraFrame);
    type Output<'m> = output_msg!(VioPose);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: BasaltVioConfig = task_config("BasaltVioTask", config)?;
        let pipeline = config
            .build_pipeline()
            .map_err(|error| config_error("BasaltVioTask", error))?;
        let runner = if config.threaded {
            Runner::Threaded(
                ThreadedVio::spawn(pipeline)
                    .map_err(|error| config_error("BasaltVioTask", error))?,
            )
        } else {
            Runner::Inline(Box::new(pipeline))
        };
        Ok(Self {
            runner: Some(runner),
            counters: VioCounters::default(),
        })
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        let (imu, frame) = *input;
        match self.feed(imu.payload(), frame.payload()) {
            Some(pose) => output.set_payload(pose),
            None => output.clear_payload(),
        }
        Ok(())
    }
}

/// [`EurocSource`]'s configuration keys.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EurocSourceConfig {
    /// The EuRoC sequence directory (the one holding `mav0/`). Required.
    pub dataset: Option<PathBuf>,
    /// The Basalt calibration and config JSON the dataset reader uses (the
    /// same files as the VIO task's). Required.
    pub calibration: Option<PathBuf>,
    pub config: Option<PathBuf>,
    /// Read only cam0 (for monocular VIO).
    pub mono: bool,
    /// Stop after this many frames.
    pub max_frames: Option<usize>,
}

/// Plays a EuRoC (ASL) sequence back, one camera frame per Copper cycle.
///
/// Outputs, in connection order: the IMU readings up to the frame's stamp
/// ([`ImuBatch`]) and the frame ([`CameraFrame`]). After the last frame both
/// outputs stay empty and [`EurocSource::finished`] is true. Frames are
/// emitted on the dataset's clock, not paced to wall time.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct EurocSource {
    #[reflect(ignore)]
    dataset: EurocSensorDataset,
    #[reflect(ignore)]
    cam_time_offset_ns: i64,
    next_frame: usize,
    frame_count: usize,
    next_imu: usize,
}

impl Freezable for EurocSource {}

impl EurocSource {
    pub fn open(config: &EurocSourceConfig) -> Result<Self, String> {
        let dataset = config.dataset.as_ref().ok_or("`dataset` is required")?;
        let calibration = config
            .calibration
            .as_ref()
            .ok_or("`calibration` is required")?;
        let basalt_config = config.config.as_ref().ok_or("`config` is required")?;
        let dataset = if config.mono {
            EurocSensorDataset::open_monocular(dataset, calibration, basalt_config)
        } else {
            EurocSensorDataset::open(dataset, calibration, basalt_config)
        }
        .map_err(|error| format!("{}: {error}", dataset.display()))?;
        let calibration_json = std::fs::read_to_string(calibration)
            .map_err(|error| format!("reading {}: {error}", calibration.display()))?;
        let cam_time_offset_ns = visloc_basalt::BasaltCalibration::from_json_str(&calibration_json)
            .map_err(|error| format!("calibration JSON: {error}"))?
            .cam_time_offset_ns;
        let frame_count = config
            .max_frames
            .map_or(dataset.frame_count(), |max| max.min(dataset.frame_count()));
        Ok(Self {
            dataset,
            cam_time_offset_ns,
            next_frame: 0,
            frame_count,
            next_imu: 0,
        })
    }

    pub const fn frame_count(&self) -> usize {
        self.frame_count
    }

    pub const fn finished(&self) -> bool {
        self.next_frame >= self.frame_count
    }

    /// The next frame and the IMU readings up to its stamp (IMU clock).
    pub fn read_next(&mut self) -> Result<Option<(ImuBatch, CameraFrame)>, String> {
        if self.finished() {
            return Ok(None);
        }
        let frame = self
            .dataset
            .frame(self.next_frame)
            .map_err(|error| format!("frame {}: {error}", self.next_frame))?;
        self.next_frame += 1;
        // The reader stamps frames with cam0's own (camera clock) stamp, as
        // a driver would; the VIO task shifts it into the IMU clock.
        let camera_stamp_ns = frame.timestamp_ns;
        let imu_stamp_ns = frame.timestamp_ns + self.cam_time_offset_ns;
        let imu_samples = self.dataset.imu_samples();
        // Every reading up to the frame, plus the first one after it: Basalt
        // initializes from the first reading at or after the first frame,
        // and the VIO task releases a frame only once IMU reaches it.
        let mut samples = Vec::new();
        while let Some(sample) = imu_samples.get(self.next_imu) {
            samples.push(ImuMeasurement::from(sample));
            self.next_imu += 1;
            if sample.timestamp_ns >= imu_stamp_ns {
                break;
            }
        }
        let camera = CameraFrame {
            stamp_ns: camera_stamp_ns,
            left: GrayImage16::from_basalt(&frame.cam0),
            right: frame.cam1.as_ref().map(GrayImage16::from_basalt),
        };
        Ok(Some((ImuBatch { samples }, camera)))
    }
}

impl CuSrcTask for EurocSource {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(ImuBatch, CameraFrame);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: EurocSourceConfig = task_config("EurocSource", config)?;
        Self::open(&config).map_err(|error| config_error("EurocSource", error))
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        let (imu, camera) = output;
        match self
            .read_next()
            .map_err(|error| config_error("EurocSource", error))?
        {
            Some((batch, frame)) => {
                imu.set_payload(batch);
                camera.set_payload(frame);
            }
            None => {
                imu.clear_payload();
                camera.clear_payload();
            }
        }
        Ok(())
    }
}

/// [`TumTrajectorySink`]'s configuration keys.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TumTrajectorySinkConfig {
    /// Output file (`t tx ty tz qx qy qz qw` per line). Required.
    pub path: Option<PathBuf>,
}

/// Writes every [`VioPose`] it receives as a TUM trajectory line.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct TumTrajectorySink {
    #[reflect(ignore)]
    writer: std::io::BufWriter<std::fs::File>,
    lines: u64,
}

impl Freezable for TumTrajectorySink {}

impl TumTrajectorySink {
    pub const fn lines(&self) -> u64 {
        self.lines
    }
}

impl CuSinkTask for TumTrajectorySink {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(VioPose);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: TumTrajectorySinkConfig = task_config("TumTrajectorySink", config)?;
        let path = config
            .path
            .ok_or_else(|| config_error("TumTrajectorySink", "`path` is required"))?;
        let file = std::fs::File::create(&path).map_err(|error| {
            config_error("TumTrajectorySink", format!("{}: {error}", path.display()))
        })?;
        Ok(Self {
            writer: std::io::BufWriter::new(file),
            lines: 0,
        })
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        if let Some(pose) = input.payload() {
            writeln!(self.writer, "{}", pose.tum_line())
                .map_err(|error| config_error("TumTrajectorySink", error))?;
            self.lines += 1;
        }
        Ok(())
    }

    fn stop(&mut self, _ctx: &CuContext) -> CuResult<()> {
        self.writer
            .flush()
            .map_err(|error| config_error("TumTrajectorySink", error))
    }
}
