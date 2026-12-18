//! Copper (copper-rs) tasks for visloc-rs.
//!
//! The Basalt stereo-inertial VIO port (`visloc-basalt`) as a Copper
//! [`tasks::BasaltVioTask`], map localization correcting it into a saved
//! map ([`tasks::MapLocalizeTask`], the ROS 2 node's core from
//! `visloc-map-localize`), the VIO with Basalt's online mapper (loop
//! closure + global BA, [`tasks::BasaltVioMapperTask`]), plus a EuRoC playback source and TUM trajectory
//! sinks for running them on recorded data. Message payloads are in
//! [`msgs`]; the Copper-independent parts ([`sync`], [`vio`], [`pipeline`], [`map_localize`],
//! [`mapper`], [`worker`])
//! are usable and testable without a Copper runtime.

pub mod feedback;
pub mod fusion;
pub mod map_localize;
pub mod mapper;
pub mod msgs;
pub mod pipeline;
pub mod sync;
pub mod tasks;
pub mod vio;
pub mod worker;
