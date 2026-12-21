//! Input bookkeeping + estimator, run inline or on a worker thread.
//!
//! Copper runs a task's `process` inside its cycle. A Basalt step (KLT
//! tracking plus the sliding-window solve) takes tens of milliseconds and
//! allocates, which is fine for offline replay but stalls every other task
//! of a real-time graph. [`ThreadedVio`] moves the whole pipeline to its own
//! thread: the task only hands the inputs over and picks up whatever
//! estimates are ready, so its `process` returns in microseconds. Inline
//! ([`VioPipeline`]) is the deterministic choice: the same inputs give the
//! same estimates in the same cycles, which Copper's log replay relies on.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;

use visloc_basalt::{vio::MargData, ImuSample, RawU16Image};

use crate::fusion::{Verdict, VioFusion};
use crate::msgs::{VioFeedback, VioPose, WheelOdometry};
use crate::sync::{InputStats, VioInputs};
use crate::vio::{VioCore, VioError, VioSetup};

/// What one pipeline step produced.
#[derive(Debug, Clone)]
pub enum VioEvent {
    Pose(VioPose),
    /// The mapper packet of the frame whose [`VioEvent::Pose`] precedes it
    /// (only with [`crate::vio::VioOptions::retain_marg_data`]).
    MapperPacket(Box<MargData>),
    /// An estimate held back by the lost-tracking monitor
    /// ([`crate::fusion`]).
    Held,
    /// A frame was skipped (e.g. wrong resolution); the estimator is intact.
    Skipped(String),
    /// The estimator failed and was reset; the next frame starts a new world
    /// frame.
    Reset(String),
}

/// Inputs, queue and estimator, driven synchronously.
pub struct VioPipeline {
    inputs: VioInputs,
    core: VioCore,
    fusion: Option<VioFusion>,
}

impl VioPipeline {
    pub fn new(setup: VioSetup, max_frames: usize, imu_capacity: usize) -> Result<Self, String> {
        let inputs = VioInputs::new(max_frames, imu_capacity, setup.cam_time_offset_ns());
        Ok(Self {
            inputs,
            core: VioCore::new(setup)?,
            fusion: None,
        })
    }

    /// Adds the wheel odometry, map feedback and tracking logic of
    /// [`VioFusion`].
    pub fn with_fusion(mut self, fusion: VioFusion) -> Self {
        self.fusion = Some(fusion);
        self
    }

    pub const fn fusion(&self) -> Option<&VioFusion> {
        self.fusion.as_ref()
    }

    /// A wheel odometry reading (ignored without fusion).
    pub fn push_wheel(&mut self, wheel: WheelOdometry) {
        if let Some(fusion) = &mut self.fusion {
            fusion.add_wheel(wheel);
        }
    }

    /// Map localization's feedback (ignored without fusion).
    pub fn push_feedback(&mut self, feedback: VioFeedback) {
        if let Some(fusion) = &mut self.fusion {
            fusion.add_feedback(feedback);
        }
    }

    pub const fn setup(&self) -> &VioSetup {
        self.core.setup()
    }

    pub fn push_imu(&mut self, sample: ImuSample) -> bool {
        self.inputs.push_imu(sample)
    }

    pub fn push_frame(&mut self, stamp_ns: i64, left: RawU16Image, right: Option<RawU16Image>) {
        self.inputs.push_frame(stamp_ns, left, right);
    }

    pub const fn stats(&self) -> InputStats {
        self.inputs.stats()
    }

    /// Runs every frame whose IMU interval is complete.
    pub fn step(&mut self) -> Vec<VioEvent> {
        let mut events = Vec::new();
        if let Some(reason) = self.fusion.as_mut().and_then(VioFusion::take_recovery) {
            self.reset(reason, &mut events);
        }
        while let Some(packet) = self.inputs.pop_ready() {
            let (still, gyro) = match &mut self.fusion {
                Some(fusion) => (
                    fusion.observe_imu(&packet.imu),
                    packet.imu.last().map(|sample| sample.gyro_rad_s),
                ),
                None => (false, None),
            };
            match self.core.process(packet) {
                Ok((pose, marg_data)) => {
                    let verdict = match &mut self.fusion {
                        None => Verdict::Output(pose),
                        Some(fusion) => fusion.estimated(&mut self.core, pose, still, gyro),
                    };
                    match verdict {
                        Verdict::Output(pose) => {
                            events.push(VioEvent::Pose(pose));
                            if let Some(packet) = marg_data {
                                events.push(VioEvent::MapperPacket(Box::new(packet)));
                            }
                        }
                        Verdict::Hold => events.push(VioEvent::Held),
                        Verdict::Reset(reason) => self.reset(reason, &mut events),
                    }
                }
                Err(VioError {
                    message,
                    needs_reset: false,
                }) => events.push(VioEvent::Skipped(message)),
                Err(VioError { message, .. }) => self.reset(message, &mut events),
            }
        }
        if let Some(fusion) = &mut self.fusion {
            events.extend(fusion.bridged_poses().into_iter().map(VioEvent::Pose));
        }
        events
    }

    fn reset(&mut self, message: String, events: &mut Vec<VioEvent>) {
        if let Err(reset_error) = self.core.reset() {
            // The setup was valid at start, so this cannot happen; report
            // it rather than panic.
            events.push(VioEvent::Skipped(reset_error));
        }
        self.inputs.reset_stream();
        if let Some(fusion) = &mut self.fusion {
            fusion.reset();
        }
        events.push(VioEvent::Reset(message));
    }
}

enum Input {
    Imu(Vec<ImuSample>),
    Wheel(WheelOdometry),
    Feedback(VioFeedback),
    Frame(i64, RawU16Image, Option<RawU16Image>),
}

/// [`VioPipeline`] on its own thread.
pub struct ThreadedVio {
    tx: Option<Sender<Input>>,
    /// In a `Mutex` only to make the task `Sync` (cu29's `reflect` feature
    /// needs it); reached through `get_mut`, never locked.
    rx: Mutex<Receiver<VioEvent>>,
    worker: Option<JoinHandle<()>>,
}

impl ThreadedVio {
    fn events(&mut self) -> &Receiver<VioEvent> {
        self.rx.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    pub fn spawn(pipeline: VioPipeline) -> std::io::Result<Self> {
        let (tx, input_rx) = mpsc::channel::<Input>();
        let (event_tx, rx) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("visloc-vio".into())
            .spawn(move || worker_loop(pipeline, &input_rx, &event_tx))?;
        Ok(Self {
            tx: Some(tx),
            rx: Mutex::new(rx),
            worker: Some(worker),
        })
    }

    pub fn push_imu(&self, samples: Vec<ImuSample>) {
        if !samples.is_empty() {
            self.send(Input::Imu(samples));
        }
    }

    pub fn push_frame(&self, stamp_ns: i64, left: RawU16Image, right: Option<RawU16Image>) {
        self.send(Input::Frame(stamp_ns, left, right));
    }

    pub fn push_wheel(&self, wheel: WheelOdometry) {
        self.send(Input::Wheel(wheel));
    }

    pub fn push_feedback(&self, feedback: VioFeedback) {
        self.send(Input::Feedback(feedback));
    }

    fn send(&self, input: Input) {
        if let Some(tx) = &self.tx {
            // A send fails only once the worker is gone (it panicked); its
            // estimates simply stop.
            let _ = tx.send(input);
        }
    }

    /// The events the worker finished since the last call, without waiting.
    pub fn drain(&mut self) -> Vec<VioEvent> {
        self.events().try_iter().collect()
    }

    /// Waits for the worker to process every input sent so far and returns
    /// the remaining events (used at shutdown and in tests).
    pub fn finish(mut self) -> Vec<VioEvent> {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.events().try_iter().collect()
    }
}

impl Drop for ThreadedVio {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn worker_loop(mut pipeline: VioPipeline, inputs: &Receiver<Input>, events: &Sender<VioEvent>) {
    fn apply(pipeline: &mut VioPipeline, input: Input) {
        match input {
            Input::Imu(samples) => {
                for sample in samples {
                    pipeline.push_imu(sample);
                }
            }
            Input::Frame(stamp, left, right) => pipeline.push_frame(stamp, left, right),
            Input::Wheel(wheel) => pipeline.push_wheel(wheel),
            Input::Feedback(feedback) => pipeline.push_feedback(feedback),
        }
    }
    // Block for the next input, then take everything already queued before
    // solving: when the estimator falls behind, the bounded frame queue
    // drops the oldest frames instead of the channel growing.
    while let Ok(input) = inputs.recv() {
        apply(&mut pipeline, input);
        for input in inputs.try_iter() {
            apply(&mut pipeline, input);
        }
        for event in pipeline.step() {
            if events.send(event).is_err() {
                return;
            }
        }
    }
}
