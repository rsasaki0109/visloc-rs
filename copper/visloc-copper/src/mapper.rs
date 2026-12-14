//! Copper-independent online mapper half of
//! [`crate::tasks::BasaltVioMapperTask`].
//!
//! The VIO runs with [`crate::vio::VioOptions::retain_marg_data`] and hands
//! every pose and mapper packet to [`VioMapper`], which drives a
//! [`MapperSession`] (Basalt's online mapper on its own thread, fed through
//! a bounded queue that drops packets instead of stalling the VIO) exactly
//! as `ros2/visloc-ros2`'s `visloc_vio_node` with `mapper:=true` does. Each
//! VIO pose comes out corrected into the map frame by the mapper's current
//! `T_map_odom`; at the end [`VioMapper::finish`] runs the final global
//! optimization and returns the loop-closed trajectory.

use std::collections::BTreeMap;

use visloc_basalt::mapper_live::{new_online_mapper, FinishedMap, MapperSession, MapperStatus};
use visloc_basalt::vio::MargData;

use crate::msgs::{se3_arrays, MapPose, VioPose};
use crate::vio::VioSetup;

/// The mapper's settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapperOptions {
    /// Mapper packets queued before new ones are dropped.
    pub queue_capacity: usize,
    /// New keyframes between background global BA passes.
    pub optimize_every_k: usize,
}

impl Default for MapperOptions {
    fn default() -> Self {
        Self {
            queue_capacity: visloc_basalt::mapper_live::DEFAULT_QUEUE_CAPACITY,
            optimize_every_k: visloc_basalt::mapper_online::OnlineMapperConfig::default()
                .optimize_every_k,
        }
    }
}

/// The online mapper of one VIO, restarted with the VIO.
pub struct VioMapper {
    setup: VioSetup,
    options: MapperOptions,
    session: Option<MapperSession>,
    /// `frame_id -> (camera stamp, odometry path length)` of the current
    /// session's frames, for [`MapPose::seconds_since_fix`] and
    /// [`MapPose::metres_since_fix`].
    travel: BTreeMap<u64, (i64, f64)>,
    last_position: Option<[f64; 3]>,
    restarts: u64,
}

impl VioMapper {
    /// Starts the mapper thread. `setup` is the VIO's (the mapper reads its
    /// settings from the same Basalt config).
    pub fn new(setup: VioSetup, options: MapperOptions) -> Result<Self, String> {
        if options.queue_capacity == 0 {
            return Err("the mapper queue capacity must be positive".into());
        }
        if options.optimize_every_k == 0 {
            return Err("mapper optimize_every_k must be positive".into());
        }
        let session = Self::spawn(&setup, &options)?;
        Ok(Self {
            setup,
            options,
            session: Some(session),
            travel: BTreeMap::new(),
            last_position: None,
            restarts: 0,
        })
    }

    fn spawn(setup: &VioSetup, options: &MapperOptions) -> Result<MapperSession, String> {
        MapperSession::spawn(
            new_online_mapper(&setup.calibration, &setup.config, options.optimize_every_k)?,
            options.queue_capacity,
        )
    }

    /// Records a VIO pose; call it for every pose, in order, before the
    /// frame's [`Self::add_packet`]. Returns the odometry path length at
    /// the pose, for [`Self::map_pose`].
    pub fn add_pose(&mut self, pose: &VioPose) -> f64 {
        let step = self.last_position.map_or(0.0, |last| {
            let d: f64 = (0..3)
                .map(|i| (pose.translation[i] - last[i]).powi(2))
                .sum();
            d.sqrt()
        });
        let path = self.travel.values().next_back().map_or(0.0, |(_, p)| *p) + step;
        self.last_position = Some(pose.translation);
        self.travel
            .insert(pose.frame_id, (pose.camera_stamp_ns, path));
        if let Some(session) = &self.session {
            // The IMU pose, as the mapper's keyframe poses are; stamped with
            // the camera stamp, as the final trajectory is.
            session.record_vio_pose(pose.frame_id, pose.camera_stamp_ns, &pose.se3());
        }
        path
    }

    /// Offers the frame's mapper packet without blocking; returns whether
    /// it was queued (a full queue drops it).
    pub fn add_packet(&mut self, packet: MargData) -> bool {
        self.session
            .as_mut()
            .is_some_and(|session| session.offer(packet))
    }

    /// The VIO was reset (its frame ids restart): the map so far is dropped
    /// and a new mapper starts, as `visloc_vio_node` does.
    pub fn restart(&mut self) -> Result<(), String> {
        drop(self.session.take());
        self.travel.clear();
        self.last_position = None;
        self.restarts += 1;
        self.session = Some(Self::spawn(&self.setup, &self.options)?);
        Ok(())
    }

    /// Mapper restarts after VIO resets.
    pub const fn restarts(&self) -> u64 {
        self.restarts
    }

    pub fn status(&self) -> MapperStatus {
        self.session
            .as_ref()
            .map(MapperSession::status)
            .unwrap_or_default()
    }

    /// `pose` (with path length `path_m` from [`Self::add_pose`]) in the
    /// map frame, by the current `T_map_odom` (identity until the mapper's
    /// first optimized keyframe). The `*_since_fix` fields count from the
    /// keyframe the correction was computed from; infinite before the
    /// first correction.
    pub fn map_pose(&self, pose: &VioPose, path_m: f64) -> MapPose {
        let status = self.status();
        let (seconds_since_fix, metres_since_fix) = status
            .correction_keyframe
            .and_then(|keyframe| self.travel.get(&keyframe))
            .map_or((f64::INFINITY, f64::INFINITY), |(stamp, path)| {
                (
                    ((pose.camera_stamp_ns - stamp) as f64 * 1e-9).max(0.0),
                    (path_m - path).max(0.0),
                )
            });
        let (translation, rotation_xyzw) = se3_arrays(&status.map_from_odom.compose(&pose.se3()));
        let (map_from_odom_translation, map_from_odom_rotation_xyzw) =
            se3_arrays(&status.map_from_odom);
        MapPose {
            stamp_ns: pose.camera_stamp_ns,
            translation,
            rotation_xyzw,
            map_from_odom_translation,
            map_from_odom_rotation_xyzw,
            seconds_since_fix,
            metres_since_fix,
        }
    }

    /// Lets the mapper ingest the queued packets, runs its final global
    /// optimization and corrects every VIO frame since the last restart.
    /// `None` once finished.
    pub fn finish(&mut self) -> Option<Result<FinishedMap, String>> {
        self.session.take().map(MapperSession::finish)
    }
}
