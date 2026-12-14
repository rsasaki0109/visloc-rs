//! Live-VIO helpers shared by the ROS 2 node (`ros2/visloc-ros2`'s
//! `visloc_vio_node`) and the Copper tasks (`copper/visloc-copper`):
//!
//! - [`external`]: map fixes and a wheel odometry's velocity as
//!   [`crate::vio::ExternalFactor`]s of the estimator's window;
//! - [`tracking`]: the lost-tracking monitor;
//! - [`odom_bridge`]: carrying the odometry through lost tracking on wheel
//!   odometry, without a jump in the output frame.
//!
//! None of them depends on a transport.

pub mod external;
pub mod odom_bridge;
pub mod tracking;
