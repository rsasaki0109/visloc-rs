//! Feedback from map localization into the VIO, across Copper cycles.
//!
//! A Copper graph is acyclic: map localization runs after the VIO in a
//! cycle, so its output cannot be an input of the same cycle's VIO. The
//! map fixes and recovery requests ([`VioFeedback`]) go back through a named
//! in-process channel instead: [`VioFeedbackLoopSink`] at the end of the
//! map localization puts them in, and [`VioFeedbackLoopSource`], a source
//! of the next cycle, takes them out for the VIO, one cycle later, as the
//! ROS 2 nodes' `odom_fix` and `vio_recover` topics arrive after a delay
//! too. The source's output is a regular Copper message, so it is logged
//! and replayed like any other input.
//!
//! Both tasks of a pair name the same `channel` in their config; the
//! channels live in this process, so a pair must run in one process.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use cu29::prelude::*;
use serde::Deserialize;

use crate::msgs::VioFeedback;

fn channels() -> &'static Mutex<HashMap<String, VioFeedback>> {
    static CHANNELS: OnceLock<Mutex<HashMap<String, VioFeedback>>> = OnceLock::new();
    CHANNELS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Adds `feedback` to `channel` (merged with what is waiting there).
pub fn send(channel: &str, feedback: VioFeedback) {
    let mut channels = channels().lock().unwrap_or_else(|e| e.into_inner());
    channels
        .entry(channel.to_owned())
        .or_default()
        .merge(feedback);
}

/// Takes what is waiting on `channel` (`None` when nothing is).
pub fn receive(channel: &str) -> Option<VioFeedback> {
    let mut channels = channels().lock().unwrap_or_else(|e| e.into_inner());
    channels
        .remove(channel)
        .filter(|feedback| !feedback.is_empty())
}

/// Configuration of both loop tasks.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoopConfig {
    /// Name shared by a sink and its source.
    pub channel: String,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            channel: "vio_feedback".into(),
        }
    }
}

fn loop_config(task: &str, config: Option<&ComponentConfig>) -> CuResult<LoopConfig> {
    match config {
        Some(config) => config
            .deserialize_into::<LoopConfig>()
            .map_err(|error| CuError::from(format!("{task}: config: {error:?}"))),
        None => Ok(LoopConfig::default()),
    }
}

/// Puts the [`VioFeedback`] it receives on its channel.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct VioFeedbackLoopSink {
    #[reflect(ignore)]
    channel: String,
}

impl Freezable for VioFeedbackLoopSink {}

impl CuSinkTask for VioFeedbackLoopSink {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(VioFeedback);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self {
            channel: loop_config("VioFeedbackLoopSink", config)?.channel,
        })
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        if let Some(feedback) = input.payload() {
            if !feedback.is_empty() {
                send(&self.channel, feedback.clone());
            }
        }
        Ok(())
    }
}

/// Outputs what waits on its channel (no payload when nothing does).
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct VioFeedbackLoopSource {
    #[reflect(ignore)]
    channel: String,
}

impl Freezable for VioFeedbackLoopSource {}

impl CuSrcTask for VioFeedbackLoopSource {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(VioFeedback);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let channel = loop_config("VioFeedbackLoopSource", config)?.channel;
        // A new graph starts with an empty channel.
        receive(&channel);
        Ok(Self { channel })
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        match receive(&self.channel) {
            Some(feedback) => output.set_payload(feedback),
            None => output.clear_payload(),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msgs::OdomFix;

    #[test]
    fn a_channel_merges_until_taken() {
        let channel = "feedback-test-merge";
        assert!(receive(channel).is_none());
        let fix = |stamp_ns| OdomFix {
            stamp_ns,
            ..OdomFix::default()
        };
        send(
            channel,
            VioFeedback {
                fixes: vec![fix(1)],
                recover_requests: 0,
                ..VioFeedback::default()
            },
        );
        send(
            channel,
            VioFeedback {
                fixes: vec![fix(2)],
                recover_requests: 1,
                ..VioFeedback::default()
            },
        );
        let taken = receive(channel).unwrap();
        assert_eq!(taken.fixes, vec![fix(1), fix(2)]);
        assert_eq!(taken.recover_requests, 1);
        assert!(receive(channel).is_none());
        // Other channels are separate.
        send("feedback-test-other", taken);
        assert!(receive(channel).is_none());
        assert!(receive("feedback-test-other").is_some());
    }
}
