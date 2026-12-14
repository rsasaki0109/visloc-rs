//! Copper (copper-rs) tasks for visloc-rs.
//!
//! The Basalt stereo-inertial VIO port (`visloc-basalt`) as a Copper
//! [`tasks::BasaltVioTask`], plus a EuRoC playback source and a TUM
//! trajectory sink for running it on recorded data. Message payloads are in
//! [`msgs`]; the Copper-independent parts ([`sync`], [`vio`], [`pipeline`])
//! are usable and testable without a Copper runtime.

pub mod msgs;
pub mod pipeline;
pub mod sync;
pub mod tasks;
pub mod vio;
