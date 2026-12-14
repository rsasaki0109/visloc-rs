//! Opt-in online mapper (loop closure + global BA) for `visloc_vio_node`.
//!
//! The transport-agnostic session (mapper thread, bounded packet queue,
//! `T_map_odom` correction, final optimization) lives in
//! [`visloc_basalt::mapper_live`], shared with the Copper tasks; this module
//! adds the node's parameters and the ROS message conversions.

use std::path::PathBuf;

use visloc_basalt::config::BasaltConfig;
pub use visloc_basalt::mapper_live::{
    packet_pose_ids, FinishedMap, MapperSession, MapperStatus, OptimizedPoseTracker,
    DEFAULT_QUEUE_CAPACITY,
};
use visloc_basalt::mapper_online::{OnlineMapperConfig, OnlineNfrMapper};
use visloc_basalt::BasaltCalibration;
use visloc_core::geometry::SE3;

use crate::msgs::{
    Header, PoseStamped, TfMessage, Time, Transform, TransformStamped, Vector3 as RosVector3,
};
use crate::params::NodeArgs;
use crate::vio::ros_pose;

/// The mapper's settings from the node's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct MapperParams {
    /// `map_frame`: the frame the corrected outputs are expressed in.
    pub map_frame: String,
    /// `mapper_queue`: packets waiting for the mapper before new ones drop.
    pub queue_capacity: usize,
    /// `mapper_optimize_every_k`: new keyframes between background global
    /// BA passes (a loop closure can start one earlier).
    pub optimize_every_k: usize,
    /// `mapper_trajectory_out`: TUM file for the final corrected trajectory.
    pub trajectory_out: Option<PathBuf>,
}

impl MapperParams {
    /// Reads the mapper parameters; `None` unless `mapper` is true. All of
    /// them are read either way, so they never count as unknown.
    pub fn from_args(args: &NodeArgs) -> Result<Option<Self>, String> {
        let enabled = args.flag("mapper", false)?;
        let map_frame = args.string_or("map_frame", "map");
        let queue_capacity = args.parsed_or("mapper_queue", DEFAULT_QUEUE_CAPACITY)?;
        let optimize_every_k = args.parsed_or(
            "mapper_optimize_every_k",
            OnlineMapperConfig::default().optimize_every_k,
        )?;
        let trajectory_out = args
            .string("mapper_trajectory_out")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from);
        if !enabled {
            return Ok(None);
        }
        if map_frame.is_empty() {
            return Err("parameter `map_frame` must not be empty".into());
        }
        if queue_capacity == 0 {
            return Err("parameter `mapper_queue` must be positive".into());
        }
        if optimize_every_k == 0 {
            return Err("parameter `mapper_optimize_every_k` must be positive".into());
        }
        Ok(Some(Self {
            map_frame,
            queue_capacity,
            optimize_every_k,
            trajectory_out,
        }))
    }
}

/// [`visloc_basalt::mapper_live::new_online_mapper`] with the node's
/// `mapper_optimize_every_k`.
pub fn new_online_mapper(
    calibration: &BasaltCalibration,
    config: &BasaltConfig,
    params: &MapperParams,
) -> Result<OnlineNfrMapper, String> {
    visloc_basalt::mapper_live::new_online_mapper(calibration, config, params.optimize_every_k)
}

/// `/tf` transform `map_frame -> odom_frame`.
pub fn map_to_odom_transform(
    map_from_odom: &SE3,
    stamp_ns: i64,
    map_frame: &str,
    odom_frame: &str,
) -> TransformStamped {
    let pose = ros_pose(map_from_odom);
    TransformStamped {
        header: Header::new(Time::from_nanos(stamp_ns), map_frame),
        child_frame_id: odom_frame.to_owned(),
        transform: Transform {
            translation: RosVector3 {
                x: pose.position.x,
                y: pose.position.y,
                z: pose.position.z,
            },
            rotation: pose.orientation,
        },
    }
}

/// `/tf` message carrying only [`map_to_odom_transform`].
pub fn map_to_odom_tf(
    map_from_odom: &SE3,
    stamp_ns: i64,
    map_frame: &str,
    odom_frame: &str,
) -> TfMessage {
    TfMessage {
        transforms: vec![map_to_odom_transform(
            map_from_odom,
            stamp_ns,
            map_frame,
            odom_frame,
        )],
    }
}

/// A pose in the odometry frame, moved into the map frame.
pub fn map_pose_msg(
    map_from_odom: &SE3,
    pose_in_odom: &SE3,
    stamp_ns: i64,
    map_frame: &str,
) -> PoseStamped {
    PoseStamped {
        header: Header::new(Time::from_nanos(stamp_ns), map_frame),
        pose: ros_pose(&map_from_odom.compose(pose_in_odom)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{UnitQuaternion, Vector3};
    use std::collections::{BTreeMap, BTreeSet};

    fn se3(x: f64, y: f64, yaw_deg: f64) -> SE3 {
        SE3::new(
            UnitQuaternion::from_euler_angles(0.0, 0.0, yaw_deg.to_radians()),
            Vector3::new(x, y, 0.0),
        )
    }

    fn close(a: &SE3, b: &SE3) -> bool {
        (a.translation - b.translation).norm() < 1e-12 && a.rotation.angle_to(&b.rotation) < 1e-12
    }

    #[test]
    fn mapper_params_default_off_and_parse() {
        let args = NodeArgs::parse(["--calibration", "c.json"]).unwrap();
        assert_eq!(MapperParams::from_args(&args).unwrap(), None);
        // Read even when off, so they are not reported as unknown.
        let args = NodeArgs::parse(["--mapper-queue", "8", "--map-frame", "world"]).unwrap();
        assert_eq!(MapperParams::from_args(&args).unwrap(), None);
        assert!(args.finish().is_ok());

        let args = NodeArgs::parse(["--ros-args", "-p", "mapper:=true"]).unwrap();
        assert_eq!(
            MapperParams::from_args(&args).unwrap(),
            Some(MapperParams {
                map_frame: "map".into(),
                queue_capacity: DEFAULT_QUEUE_CAPACITY,
                optimize_every_k: OnlineMapperConfig::default().optimize_every_k,
                trajectory_out: None,
            })
        );
        let args = NodeArgs::parse([
            "--ros-args",
            "-p",
            "mapper:=true",
            "-p",
            "map_frame:=world",
            "-p",
            "mapper_queue:=16",
            "-p",
            "mapper_optimize_every_k:=20",
            "-p",
            "mapper_trajectory_out:=/tmp/t.tum",
        ])
        .unwrap();
        let params = MapperParams::from_args(&args).unwrap().unwrap();
        assert_eq!(params.map_frame, "world");
        assert_eq!(params.queue_capacity, 16);
        assert_eq!(params.optimize_every_k, 20);
        assert_eq!(params.trajectory_out, Some(PathBuf::from("/tmp/t.tum")));
        assert!(args.finish().is_ok());

        let bad: [&[&str]; 4] = [
            &["--mapper", "--mapper-queue", "0"],
            &["--mapper", "--mapper-optimize-every-k", "0"],
            &["--mapper", "--map-frame", ""],
            &["--mapper", "maybe"],
        ];
        for bad in bad {
            let args = NodeArgs::parse(bad.iter().copied()).unwrap();
            assert!(MapperParams::from_args(&args).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn correction_moves_odom_poses_onto_the_map() {
        // The VIO drifted: it puts keyframe 7 at (10, 0) heading +x, the
        // optimized map at (10, 1) heading +10 deg.
        let vio_k = se3(10.0, 0.0, 0.0);
        let map_k = se3(10.0, 1.0, 10.0);
        let mapper = BTreeMap::from([(3, se3(3.0, 0.0, 0.0)), (7, map_k.clone())]);
        let vio = BTreeMap::from([(3, (30, se3(3.0, 0.0, 0.0))), (7, (70, vio_k.clone()))]);
        let mut tracker = OptimizedPoseTracker::default();
        // As ingested, nothing is optimized yet.
        tracker.record_ingested(
            &BTreeSet::from([3, 7]),
            &BTreeMap::from([(3, se3(3.0, 0.0, 0.0)), (7, vio_k.clone())]),
        );
        assert!(!tracker.is_optimized(3, &mapper[&3]));
        assert!(tracker.is_optimized(7, &mapper[&7]));
        let (keyframe, map_from_odom) = tracker.newest_correction(&mapper, &vio).unwrap();
        assert_eq!(keyframe, 7);
        assert!(close(&map_from_odom.compose(&vio_k), &map_k));
        // A later odom pose keeps its VIO motion relative to keyframe 7.
        let later = vio_k.compose(&se3(1.0, 0.0, 0.0));
        let msg = map_pose_msg(&map_from_odom, &later, 80, "map");
        assert_eq!(msg.header.frame_id, "map");
        let expected = map_k.compose(&se3(1.0, 0.0, 0.0));
        assert!((msg.pose.position.x - expected.translation.x).abs() < 1e-12);
        assert!((msg.pose.position.y - expected.translation.y).abs() < 1e-12);
        let tf = map_to_odom_tf(&map_from_odom, 80, "map", "odom");
        assert_eq!(tf.transforms[0].header.frame_id, "map");
        assert_eq!(tf.transforms[0].child_frame_id, "odom");
        assert_eq!(tf.transforms[0].header.stamp, Time::from_nanos(80));
    }
}
