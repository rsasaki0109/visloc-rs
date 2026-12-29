//! The Copper tasks.
//!
//! | task | kind | inputs -> outputs |
//! |---|---|---|
//! | [`BasaltVioTask`] | `CuTask` | [`ImuBatch`], [`CameraFrame`] -> [`VioPose`] |
//! | [`BasaltVioMapperTask`] | `CuTask` | [`ImuBatch`], [`CameraFrame`] -> [`VioPose`], [`MapPose`] |
//! | [`BasaltVioFusionTask`] | `CuTask` | [`ImuBatch`], [`CameraFrame`], [`WheelOdometry`], [`VioFeedback`] -> [`VioPose`] |
//! | [`MapLocalizeTask`] | `CuTask` | [`CameraFrame`], [`VioPose`] -> [`MapPose`] |
//! | [`MapLocalizeFusionTask`] | `CuTask` | [`CameraFrame`], [`VioPose`], [`WheelOdometry`] -> [`MapPose`], [`VioFeedback`] |
//! | [`WheelCalibrationTask`] | `CuTask` | [`WheelOdometry`], [`ImuBatch`], [`VioPose`], [`VioFeedback`] -> [`WheelOdometry`] (calibrated) |
//! | [`ColmapLocalizeTask`] | `CuTask` | [`CameraFrame`] -> [`CameraLocalization`] |
//! | [`PeopleTask`] ([`YoloxPeopleTask`]) | `CuTask` | [`CameraFrame`], [`MapPose`] -> [`PeopleInMap`] |
//! | [`NoWheelOdometry`] | `CuSrcTask` | -> [`WheelOdometry`] (never a payload) |
//! | [`crate::feedback::VioFeedbackLoopSink`] | `CuSinkTask` | [`VioFeedback`] -> the next cycle's loop source |
//! | [`crate::feedback::VioFeedbackLoopSource`] | `CuSrcTask` | -> [`VioFeedback`] |
//! | [`EurocSource`] | `CuSrcTask` | -> [`ImuBatch`], [`CameraFrame`] (EuRoC playback) |
//! | [`TumTrajectorySink`] | `CuSinkTask` | [`VioPose`] -> TUM trajectory file |
//! | [`TumMapPoseSink`] | `CuSinkTask` | [`MapPose`] -> TUM trajectory file |
//! | [`PeopleCsvSink`] | `CuSinkTask` | [`PeopleInMap`] -> CSV (`visloc_people_node --record`'s columns) |
//!
//! Their configuration comes from the task's `config: {...}` map in the
//! Copper RON file; see each task's `*Config` struct for the keys.

use std::collections::VecDeque;
use std::io::Write as _;
use std::path::PathBuf;

use cu29::prelude::*;
use serde::Deserialize;
use visloc_basalt::EurocSensorDataset;

use crate::map_localize::{MapLocalizeCounters, MapLocalizeSession, SessionOptions};
use crate::mapper::{MapperOptions, VioMapper};
use crate::msgs::{CameraFrame, GrayImage16, ImuBatch, ImuMeasurement, MapPose, VioPose};
#[cfg(doc)]
use crate::msgs::{CameraLocalization, PeopleInMap, VioFeedback, WheelOdometry};
use crate::pipeline::{Overload, ThreadedVio, VioEvent, VioPipeline};
use crate::sync::InputStats;
use crate::vio::{VioOptions, VioSetup};

pub(crate) fn config_error(task: &str, error: impl std::fmt::Display) -> CuError {
    CuError::from(format!("{task}: {error}"))
}

pub(crate) fn task_config<T: for<'de> Deserialize<'de> + Default>(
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

pub(crate) fn bool_or_int<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<bool, D::Error> {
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
    /// Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub urgent_keyframes: bool,
    /// Frames waiting for IMU coverage (and, with `threaded`, for the
    /// worker) before the oldest is dropped. With `lossless` and `threaded`:
    /// frames waiting for the worker before a cycle waits for it.
    pub max_queued_frames: usize,
    /// IMU samples buffered before the oldest is dropped.
    pub imu_capacity: usize,
    /// Run the estimator on its own thread (see [`crate::pipeline`]). Off by
    /// default: inline is deterministic per Copper cycle. Also accepts 0/1,
    /// since Copper's `Node::set_param` cannot set a bool.
    #[serde(deserialize_with = "bool_or_int")]
    pub threaded: bool,
    /// Estimate every frame, for a recording played back: nothing is
    /// dropped, and a `threaded` estimator that falls behind holds the graph
    /// up instead. Off by default, for a live camera: a `threaded` estimator
    /// that falls behind goes on with the newest frame. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub lossless: bool,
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
            lossless: false,
        }
    }
}

impl BasaltVioConfig {
    pub fn build_pipeline(&self) -> Result<VioPipeline, String> {
        self.build_pipeline_with(false)
    }

    /// [`Self::build_pipeline`], optionally retaining mapper packets
    /// ([`VioOptions::retain_marg_data`]).
    pub fn build_pipeline_with(&self, retain_marg_data: bool) -> Result<VioPipeline, String> {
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
            retain_marg_data,
        };
        let setup = VioSetup::from_files(calibration, config, &options)?;
        let (max_frames, imu_capacity) = if self.lossless {
            (usize::MAX, usize::MAX)
        } else {
            (self.max_queued_frames, self.imu_capacity)
        };
        VioPipeline::new(setup, max_frames, imu_capacity)
    }

    /// The policy of a `threaded` estimator.
    pub const fn overload(&self) -> Overload {
        let (max_frames, max_readings) = (self.max_queued_frames, self.imu_capacity);
        if self.lossless {
            Overload::Wait {
                max_frames,
                max_readings,
            }
        } else {
            Overload::SkipToNewest {
                max_frames,
                max_readings,
            }
        }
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
    /// Finished poses dropped from a full output queue (never, unless the
    /// graph stops reading them for [`MAX_QUEUED_POSES`] cycles).
    pub poses_dropped: u64,
    pub skipped: u64,
    /// Estimates the lost-tracking monitor held back
    /// ([`BasaltVioFusionTask`]).
    pub held: u64,
    pub resets: u64,
    pub invalid_frames: u64,
    pub invalid_imu: u64,
    /// Frames never estimated: a `threaded` estimator that fell behind
    /// skipped them, or they waited for IMU too long.
    pub frames_dropped: u64,
    /// IMU readings dropped from a full buffer: the estimate has a gap.
    pub imu_evicted: u64,
    /// How far the newest frame fed was ahead of the last pose when that came
    /// out, on the camera's clock: 0 when the pose is the newest frame's.
    pub pose_age_ns: i64,
    /// The largest `pose_age_ns` so far.
    pub max_pose_age_ns: i64,
}

/// The estimator of a VIO task, inline or threaded, with its input
/// conversion and counters.
pub(crate) struct VioDriver {
    runner: Runner,
    counters: VioCounters,
    lossless: bool,
    newest_frame_ns: Option<i64>,
    /// Whether [`Self::report`] has been printed.
    reported: bool,
}

impl VioDriver {
    pub(crate) fn new(
        config: &BasaltVioConfig,
        pipeline: VioPipeline,
        task: &str,
    ) -> CuResult<Self> {
        let runner = if config.threaded {
            Runner::Threaded(
                ThreadedVio::spawn(pipeline, config.overload())
                    .map_err(|error| config_error(task, error))?,
            )
        } else {
            Runner::Inline(Box::new(pipeline))
        };
        Ok(Self {
            runner,
            counters: VioCounters::default(),
            lossless: config.lossless,
            newest_frame_ns: None,
            reported: false,
        })
    }

    /// Hands a wheel reading and map feedback to the estimator's fusion
    /// (before [`Self::feed`] in the same cycle).
    pub(crate) fn push_aux(
        &mut self,
        wheel: Option<&crate::msgs::WheelOdometry>,
        feedback: Option<&crate::msgs::VioFeedback>,
    ) {
        match &mut self.runner {
            Runner::Inline(pipeline) => {
                if let Some(wheel) = wheel {
                    pipeline.push_wheel(wheel.clone());
                }
                if let Some(feedback) = feedback {
                    pipeline.push_feedback(feedback.clone());
                }
            }
            Runner::Threaded(worker) => {
                if let Some(wheel) = wheel {
                    worker.push_wheel(wheel.clone());
                }
                if let Some(feedback) = feedback {
                    worker.push_feedback(feedback.clone());
                }
            }
        }
    }

    /// Feeds one cycle's inputs; returns the events finished so far.
    pub(crate) fn feed(
        &mut self,
        imu: Option<&ImuBatch>,
        frame: Option<&CameraFrame>,
    ) -> Vec<VioEvent> {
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
        if let Some((stamp, ..)) = &images {
            self.newest_frame_ns = self.newest_frame_ns.max(Some(*stamp));
        }
        let events = match &mut self.runner {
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
        self.count(&events);
        events
    }

    /// Stops a threaded estimator after it has processed every input fed so
    /// far; returns its remaining events.
    pub(crate) fn finish(&mut self) -> Vec<VioEvent> {
        let events = match &mut self.runner {
            Runner::Threaded(worker) => worker.finish(),
            Runner::Inline(_) => Vec::new(),
        };
        self.count(&events);
        events
    }

    fn count(&mut self, events: &[VioEvent]) {
        let stats: InputStats = match &self.runner {
            Runner::Inline(pipeline) => pipeline.stats(),
            Runner::Threaded(worker) => worker.stats(),
        };
        self.counters.frames_dropped = stats.frames_dropped;
        self.counters.imu_evicted = stats.imu_evicted;
        for event in events {
            match event {
                VioEvent::Pose(_) => self.counters.poses += 1,
                VioEvent::Skipped(_) => self.counters.skipped += 1,
                VioEvent::Reset(_) => self.counters.resets += 1,
                VioEvent::Held => self.counters.held += 1,
                VioEvent::MapperPacket(_) => {}
            }
        }
    }

    /// Finished poses kept for output, oldest first; beyond
    /// [`MAX_QUEUED_POSES`] the oldest is dropped and counted, unless the
    /// task is `lossless`.
    pub(crate) fn queue_pose<T>(&mut self, queue: &mut VecDeque<T>, item: T) {
        queue.push_back(item);
        if queue.len() > MAX_QUEUED_POSES && !self.lossless {
            queue.pop_front();
            self.counters.poses_dropped += 1;
        }
    }

    /// Notes the age of a pose that goes out in this cycle.
    pub(crate) fn output(&mut self, pose: &VioPose) {
        let Some(newest_ns) = self.newest_frame_ns else {
            return;
        };
        let age_ns = (newest_ns - pose.camera_stamp_ns).max(0);
        self.counters.pose_age_ns = age_ns;
        self.counters.max_pose_age_ns = self.counters.max_pose_age_ns.max(age_ns);
    }

    /// Says once, when the task stops, that the estimator could not keep up.
    pub(crate) fn report(&mut self, task: &str) {
        let counters = &self.counters;
        if self.reported || counters.frames_dropped == 0 {
            return;
        }
        self.reported = true;
        eprintln!(
            "{task}: dropped {} frames ({} estimated); the pose was at most {} ms behind \
             the newest frame",
            counters.frames_dropped,
            counters.poses,
            counters.max_pose_age_ns / 1_000_000
        );
    }
}

/// Stereo- (or mono-) inertial VIO: the repository's Basalt port.
///
/// Inputs, in connection order: the IMU readings ([`ImuBatch`]) and the
/// camera frames ([`CameraFrame`]); either may be absent in a cycle. Each
/// cycle it runs every frame whose IMU interval is complete and outputs one
/// estimate, the oldest not yet output (no payload when none is waiting):
/// estimates that finish together (a threaded estimator catching up, or two
/// frames released by one IMU batch) come out in the following cycles, so
/// every estimate reaches the graph and in order. Basalt's state cannot be
/// frozen, so Copper keyframes do not capture it: a replay re-runs the
/// estimator from the start of the log.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct BasaltVioTask {
    #[reflect(ignore)]
    driver: VioDriver,
    #[reflect(ignore)]
    queued: VecDeque<VioPose>,
}

/// Finished poses kept for output at most; the oldest is dropped beyond.
pub const MAX_QUEUED_POSES: usize = 64;

impl Freezable for BasaltVioTask {}

impl BasaltVioTask {
    pub const fn counters(&self) -> VioCounters {
        self.driver.counters
    }

    /// Feeds one cycle's inputs; returns the oldest finished pose not yet
    /// returned.
    pub fn feed(&mut self, imu: Option<&ImuBatch>, frame: Option<&CameraFrame>) -> Option<VioPose> {
        let events = self.driver.feed(imu, frame);
        self.absorb(events);
        let pose = self.queued.pop_front()?;
        self.driver.output(&pose);
        Some(pose)
    }

    /// Stops a threaded estimator after it has processed every input fed so
    /// far, returning every pose not yet output, oldest first.
    pub fn flush(&mut self) -> Vec<VioPose> {
        let events = self.driver.finish();
        self.absorb(events);
        self.queued.drain(..).collect()
    }

    /// Poses finished but not yet output.
    pub fn queued_poses(&self) -> usize {
        self.queued.len()
    }

    fn absorb(&mut self, events: Vec<VioEvent>) {
        for event in events {
            if let VioEvent::Pose(pose) = event {
                self.driver.queue_pose(&mut self.queued, pose);
            }
        }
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
        Ok(Self {
            driver: VioDriver::new(&config, pipeline, "BasaltVioTask")?,
            queued: VecDeque::new(),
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

    fn stop(&mut self, _ctx: &CuContext) -> CuResult<()> {
        self.driver.report("BasaltVioTask");
        Ok(())
    }
}

/// [`BasaltVioMapperTask`]'s mapper keys, next to every
/// [`BasaltVioConfig`] key.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MapperConfig {
    /// Mapper packets queued before new ones are dropped (default 64).
    pub mapper_queue: Option<usize>,
    /// New keyframes between background global BA passes (default 100).
    pub mapper_optimize_every_k: Option<usize>,
    /// TUM file the loop-closed trajectory is written to when the task
    /// stops (after the mapper's final global optimization). Unset: the
    /// final optimization is skipped.
    pub mapper_trajectory_out: Option<PathBuf>,
}

impl MapperConfig {
    pub fn options(&self) -> MapperOptions {
        let defaults = MapperOptions::default();
        MapperOptions {
            queue_capacity: self.mapper_queue.unwrap_or(defaults.queue_capacity),
            optimize_every_k: self
                .mapper_optimize_every_k
                .unwrap_or(defaults.optimize_every_k),
        }
    }
}

/// Splits a [`BasaltVioMapperTask`] config into its VIO and mapper keys
/// (the `mapper_*` ones).
pub fn split_mapper_config(
    config: Option<&ComponentConfig>,
) -> CuResult<(BasaltVioConfig, MapperConfig)> {
    split_config("BasaltVioMapperTask", config, |key| {
        key.starts_with("mapper_")
    })
}

/// Splits a task's config into the keys of a base task (`B`) and its own
/// (`E`, those `is_own` picks), each still checked for unknown keys.
pub(crate) fn split_config<B, E>(
    task: &str,
    config: Option<&ComponentConfig>,
    is_own: impl Fn(&str) -> bool,
) -> CuResult<(B, E)>
where
    B: for<'de> Deserialize<'de> + Default,
    E: for<'de> Deserialize<'de> + Default,
{
    let Some(config) = config else {
        return Ok((B::default(), E::default()));
    };
    let mut base = ComponentConfig::new();
    let mut own = ComponentConfig::new();
    for (key, value) in config.entries() {
        let part = if is_own(key) { &mut own } else { &mut base };
        part.set(key, value.into_owned());
    }
    Ok((
        task_config(task, Some(&base))?,
        task_config(task, Some(&own))?,
    ))
}

/// Diagnostics of a [`BasaltVioMapperTask`].
#[derive(Clone, Debug, Default)]
pub struct VioMapperCounters {
    pub vio: VioCounters,
    pub mapper: visloc_basalt::mapper_live::MapperStatus,
    /// Mapper restarts after VIO resets.
    pub mapper_restarts: u64,
}

/// [`BasaltVioTask`] plus Basalt's online mapper (loop closure + global
/// BA), as `visloc_vio_node`'s `mapper:=true`.
///
/// Inputs as [`BasaltVioTask`]'s. Outputs, in connection order: the VIO
/// pose ([`VioPose`], in the VIO's odometry frame, exactly as
/// [`BasaltVioTask`] outputs it) and the same pose in the map frame
/// ([`MapPose`]), by the mapper's latest `map -> odom` correction (identity
/// until the first optimized keyframe; then
/// `T_map_odom = T_mapper(k) * T_vio(k)^-1` for the newest optimized
/// keyframe `k`, which [`MapPose::seconds_since_fix`] and
/// [`MapPose::metres_since_fix`] count from).
///
/// The VIO retains MargData; each frame's mapper packet goes to the mapper
/// thread through a bounded queue that drops packets when the mapper falls
/// behind (`mapper_queue`) rather than stalling the graph. A VIO reset
/// restarts the mapper. When the task stops, with `mapper_trajectory_out`
/// set, the mapper runs its final global optimization and the loop-closed
/// trajectory of every VIO frame is written there.
///
/// Configuration: every [`BasaltVioConfig`] key plus [`MapperConfig`]'s.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct BasaltVioMapperTask {
    #[reflect(ignore)]
    driver: VioDriver,
    #[reflect(ignore)]
    mapper: VioMapper,
    /// Finished poses with their odometry path length.
    #[reflect(ignore)]
    queued: VecDeque<(VioPose, f64)>,
    #[reflect(ignore)]
    trajectory_out: Option<PathBuf>,
}

impl Freezable for BasaltVioMapperTask {}

impl BasaltVioMapperTask {
    /// Builds the task outside a Copper runtime.
    pub fn open(vio: &BasaltVioConfig, mapper: &MapperConfig) -> Result<Self, String> {
        let pipeline = vio.build_pipeline_with(true)?;
        let mapper_core = VioMapper::new(pipeline.setup().clone(), mapper.options())?;
        let driver = VioDriver::new(vio, pipeline, "BasaltVioMapperTask")
            .map_err(|error| error.to_string())?;
        Ok(Self {
            driver,
            mapper: mapper_core,
            queued: VecDeque::new(),
            trajectory_out: mapper.mapper_trajectory_out.clone(),
        })
    }

    pub fn counters(&self) -> VioMapperCounters {
        VioMapperCounters {
            vio: self.driver.counters,
            mapper: self.mapper.status(),
            mapper_restarts: self.mapper.restarts(),
        }
    }

    /// Feeds one cycle's inputs; returns the oldest finished pose not yet
    /// returned, in the odometry and the map frame.
    pub fn feed(
        &mut self,
        imu: Option<&ImuBatch>,
        frame: Option<&CameraFrame>,
    ) -> Result<Option<(VioPose, MapPose)>, String> {
        let events = self.driver.feed(imu, frame);
        self.absorb(events)?;
        let output = self.pop();
        if let Some((pose, _)) = &output {
            self.driver.output(pose);
        }
        Ok(output)
    }

    /// Stops a threaded estimator after it has processed every input fed so
    /// far, returning every pose not yet output, oldest first.
    pub fn flush(&mut self) -> Result<Vec<(VioPose, MapPose)>, String> {
        let events = self.driver.finish();
        self.absorb(events)?;
        Ok(std::iter::from_fn(|| self.pop()).collect())
    }

    /// [`Self::flush`]es, then runs the mapper's final global optimization:
    /// the loop-closed trajectory of every VIO frame since the last reset.
    /// `None` once finished.
    pub fn finish(&mut self) -> Option<Result<visloc_basalt::mapper_live::FinishedMap, String>> {
        if let Err(error) = self.flush() {
            return Some(Err(error));
        }
        self.mapper.finish()
    }

    fn pop(&mut self) -> Option<(VioPose, MapPose)> {
        let (pose, path) = self.queued.pop_front()?;
        let map_pose = self.mapper.map_pose(&pose, path);
        Some((pose, map_pose))
    }

    fn absorb(&mut self, events: Vec<VioEvent>) -> Result<(), String> {
        for event in events {
            match event {
                VioEvent::Pose(pose) => {
                    let path = self.mapper.add_pose(&pose);
                    self.driver.queue_pose(&mut self.queued, (pose, path));
                }
                VioEvent::MapperPacket(packet) => {
                    self.mapper.add_packet(*packet);
                }
                VioEvent::Reset(_) => self.mapper.restart()?,
                VioEvent::Skipped(_) | VioEvent::Held => {}
            }
        }
        Ok(())
    }
}

impl CuTask for BasaltVioMapperTask {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, ImuBatch, CameraFrame);
    type Output<'m> = output_msg!(VioPose, MapPose);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let (vio, mapper) = split_mapper_config(config)?;
        Self::open(&vio, &mapper).map_err(|error| config_error("BasaltVioMapperTask", error))
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        let (imu, frame) = *input;
        let (vio_out, map_out) = output;
        match self
            .feed(imu.payload(), frame.payload())
            .map_err(|error| config_error("BasaltVioMapperTask", error))?
        {
            Some((pose, map_pose)) => {
                vio_out.set_payload(pose);
                map_out.set_payload(map_pose);
            }
            None => {
                vio_out.clear_payload();
                map_out.clear_payload();
            }
        }
        Ok(())
    }

    fn stop(&mut self, _ctx: &CuContext) -> CuResult<()> {
        const TASK: &str = "BasaltVioMapperTask";
        self.driver.report(TASK);
        let Some(path) = self.trajectory_out.clone() else {
            return Ok(());
        };
        let finished = match self.finish() {
            Some(result) => result.map_err(|error| config_error(TASK, error))?,
            None => return Ok(()),
        };
        std::fs::write(
            &path,
            visloc_basalt::mapper_correction::tum_string(&finished.trajectory),
        )
        .map_err(|error| config_error(TASK, format!("{}: {error}", path.display())))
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

/// [`MapLocalizeTask`]'s configuration keys.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MapLocalizeConfig {
    /// Map directory saved by `basalt_euroc_online_slam_demo --save-map`.
    /// Required.
    pub map: Option<PathBuf>,
    /// Map camera the images come from: 0 is the frame's left image, 1 the
    /// right one.
    pub camera: u16,
    pub localize_every: u64,
    pub initial_localize_every: u64,
    pub initial_window_s: f64,
    pub prior_wait_s: f64,
    /// Localization tunables (`visloc_map_localize::MapLocalizeOptions`);
    /// unset keeps the measured defaults.
    pub min_inliers: Option<usize>,
    pub max_hamming: Option<u32>,
    pub projection_radius_px: Option<f64>,
    pub match_threads: Option<usize>,
    /// Localize on its own thread (an attempt takes tens of milliseconds).
    /// Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub threaded: bool,
}

impl Default for MapLocalizeConfig {
    fn default() -> Self {
        let session = SessionOptions::default();
        Self {
            map: None,
            camera: session.camera,
            localize_every: session.localize_every,
            initial_localize_every: session.initial_localize_every,
            initial_window_s: session.initial_window_s,
            prior_wait_s: session.prior_wait_s,
            min_inliers: None,
            max_hamming: None,
            projection_radius_px: None,
            match_threads: None,
            threaded: false,
        }
    }
}

impl MapLocalizeConfig {
    pub fn open_session(&self) -> Result<MapLocalizeSession, String> {
        self.open_session_with(visloc_map_localize::MapLocalizeOptions::default())
    }

    /// [`Self::open_session`] from `options` instead of the defaults.
    pub fn open_session_with(
        &self,
        mut options: visloc_map_localize::MapLocalizeOptions,
    ) -> Result<MapLocalizeSession, String> {
        let map = self.map.as_ref().ok_or("`map` is required")?;
        if let Some(value) = self.min_inliers {
            options.min_inliers = value;
        }
        if let Some(value) = self.max_hamming {
            options.max_hamming = value;
        }
        if let Some(value) = self.projection_radius_px {
            options.projection_radius_px = Some(value);
        }
        if let Some(value) = self.match_threads {
            options.match_threads = value;
        }
        let session = SessionOptions {
            camera: self.camera,
            localize_every: self.localize_every,
            initial_localize_every: self.initial_localize_every,
            initial_window_s: self.initial_window_s,
            prior_wait_s: self.prior_wait_s,
        };
        let mut session = MapLocalizeSession::open(map, &options, session)?;
        if self.threaded {
            session
                .spawn_worker()
                .map_err(|error| format!("worker thread: {error}"))?;
        }
        Ok(session)
    }
}

/// Map localization: the VIO odometry corrected into a saved map's frame.
///
/// Inputs, in connection order: the camera frames ([`CameraFrame`]) and the
/// VIO's poses ([`VioPose`]). Each cycle it adds the VIO pose to the
/// correction and outputs it in the map frame (no payload until the first
/// fixes set the correction), then localizes the camera image if the
/// cadence picks it (see [`crate::map_localize`]). A VIO reset
/// (`VioPose::reset_count` changing) restarts the correction.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct MapLocalizeTask {
    #[reflect(ignore)]
    session: MapLocalizeSession,
}

impl Freezable for MapLocalizeTask {}

impl MapLocalizeTask {
    pub const fn counters(&self) -> MapLocalizeCounters {
        self.session.counters()
    }

    /// Feeds one cycle's inputs; returns the VIO pose in the map frame.
    pub fn feed(&mut self, frame: Option<&CameraFrame>, vio: Option<&VioPose>) -> Option<MapPose> {
        feed_session(&mut self.session, frame, vio)
    }
}

/// [`MapLocalizeTask::feed`] on a bare session.
pub fn feed_session(
    session: &mut MapLocalizeSession,
    frame: Option<&CameraFrame>,
    vio: Option<&VioPose>,
) -> Option<MapPose> {
    let map_pose = vio.and_then(|pose| session.add_odometry(pose));
    if let Some(frame) = frame {
        let image = match session.camera() {
            0 => Some(&frame.left),
            _ => frame.right.as_ref(),
        };
        if let Some(image) = image.and_then(|image| image.to_basalt().ok()) {
            session.add_image(frame.stamp_ns, image);
        }
    }
    session.step();
    map_pose
}

impl CuTask for MapLocalizeTask {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, CameraFrame, VioPose);
    type Output<'m> = output_msg!(MapPose);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: MapLocalizeConfig = task_config("MapLocalizeTask", config)?;
        let session = config
            .open_session()
            .map_err(|error| config_error("MapLocalizeTask", error))?;
        Ok(Self { session })
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        let (frame, vio) = *input;
        match self.feed(frame.payload(), vio.payload()) {
            Some(pose) => output.set_payload(pose),
            None => output.clear_payload(),
        }
        Ok(())
    }
}

/// Writes every [`MapPose`] it receives as a TUM trajectory line (same
/// configuration as [`TumTrajectorySink`]).
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct TumMapPoseSink {
    #[reflect(ignore)]
    writer: std::io::BufWriter<std::fs::File>,
    lines: u64,
}

impl Freezable for TumMapPoseSink {}

impl TumMapPoseSink {
    pub const fn lines(&self) -> u64 {
        self.lines
    }
}

impl CuSinkTask for TumMapPoseSink {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(MapPose);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let config: TumTrajectorySinkConfig = task_config("TumMapPoseSink", config)?;
        let path = config
            .path
            .ok_or_else(|| config_error("TumMapPoseSink", "`path` is required"))?;
        let file = std::fs::File::create(&path).map_err(|error| {
            config_error("TumMapPoseSink", format!("{}: {error}", path.display()))
        })?;
        Ok(Self {
            writer: std::io::BufWriter::new(file),
            lines: 0,
        })
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        if let Some(pose) = input.payload() {
            writeln!(self.writer, "{}", pose.tum_line())
                .map_err(|error| config_error("TumMapPoseSink", error))?;
            self.lines += 1;
        }
        Ok(())
    }

    fn stop(&mut self, _ctx: &CuContext) -> CuResult<()> {
        self.writer
            .flush()
            .map_err(|error| config_error("TumMapPoseSink", error))
    }
}

mod colmap_localize;
mod fusion;
mod people;
mod wheel_calibration;
pub use colmap_localize::*;
pub use fusion::*;
pub use people::*;
pub use wheel_calibration::*;

// Every task is `Send + Sync`, as Copper's `reflect` feature (its monitors
// and debugger) requires of tasks, whichever cu29 features are enabled.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<BasaltVioTask>();
    send_sync::<BasaltVioMapperTask>();
    send_sync::<BasaltVioFusionTask>();
    send_sync::<MapLocalizeTask>();
    send_sync::<MapLocalizeFusionTask>();
    send_sync::<EurocSource>();
    send_sync::<NoWheelOdometry>();
    send_sync::<WheelCalibrationTask>();
    send_sync::<ColmapLocalizeTask>();
    send_sync::<YoloxPeopleTask>();
    send_sync::<PeopleCsvSink>();
    send_sync::<TumTrajectorySink>();
    send_sync::<TumMapPoseSink>();
    send_sync::<crate::feedback::VioFeedbackLoopSink>();
    send_sync::<crate::feedback::VioFeedbackLoopSource>();
};
