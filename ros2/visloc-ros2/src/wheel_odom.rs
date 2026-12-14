//! Wheel odometry calibrated while the robot drives, for
//! `visloc_wheel_calibration_node`: the transport-agnostic calibrator,
//! shared with the Copper tasks
//! ([`visloc_map_localize::wheel_odom`]), and its `/tf` output.

pub use visloc_map_localize::wheel_odom::*;

use crate::msgs::{Odometry, TfMessage, Transform, TransformStamped, Vector3 as RosVector3};

/// The odometry's frame -> its child frame on `/tf`, from an odometry
/// message (the calibrated wheel odometry, in place of the wheel driver's).
pub fn odom_tf(odom: &Odometry) -> TfMessage {
    let pose = &odom.pose.pose;
    TfMessage {
        transforms: vec![TransformStamped {
            header: odom.header.clone(),
            child_frame_id: odom.child_frame_id.clone(),
            transform: Transform {
                translation: RosVector3 {
                    x: pose.position.x,
                    y: pose.position.y,
                    z: pose.position.z,
                },
                rotation: pose.orientation,
            },
        }],
    }
}
