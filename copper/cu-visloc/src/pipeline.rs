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
//!
//! What the worker does when it cannot keep up is its [`Overload`] policy:
//! [`Overload::SkipToNewest`] for a live robot, [`Overload::Wait`] for a
//! recording.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use visloc_basalt::{vio::MargData, ImuSample, RawU16Image};

use crate::fusion::{Verdict, VioFusion};
use crate::msgs::{VioFeedback, VioPose, WheelOdometry};
use crate::sync::{InputStats, SensorPacket, VioInputs};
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
        while self.step_frame(&mut events) {}
        events
    }

    /// Runs the oldest frame whose IMU interval is complete. False when there
    /// was none.
    fn step_frame(&mut self, events: &mut Vec<VioEvent>) -> bool {
        if let Some(reason) = self.fusion.as_mut().and_then(VioFusion::take_recovery) {
            self.reset(reason, events);
        }
        let packet = self.inputs.pop_ready();
        let estimated = packet.is_some();
        if let Some(packet) = packet {
            self.estimate(packet, events);
        }
        // Poses carried by the wheels follow the frames before them.
        if self.inputs.newest_ready_ns().is_none() {
            if let Some(fusion) = &mut self.fusion {
                events.extend(fusion.bridged_poses().into_iter().map(VioEvent::Pose));
            }
        }
        estimated
    }

    fn estimate(&mut self, packet: SensorPacket, events: &mut Vec<VioEvent>) {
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
                    Verdict::Reset(reason) => self.reset(reason, events),
                }
            }
            Err(VioError {
                message,
                needs_reset: false,
            }) => events.push(VioEvent::Skipped(message)),
            Err(VioError { message, .. }) => self.reset(message, events),
        }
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

/// What [`ThreadedVio`] does with frames it cannot estimate in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overload {
    /// Live input: a push never waits. When newer frames became ready during
    /// a solve, the worker goes on with the newest and drops the others, so
    /// the pose stays as recent as one solve allows. Frames that became ready
    /// together while the worker was idle (a late IMU batch) are all
    /// estimated.
    SkipToNewest {
        /// Frames handed over but not yet taken by the worker; beyond, the
        /// oldest is dropped.
        max_frames: usize,
        /// Likewise for IMU readings, and for wheel readings and feedback.
        max_readings: usize,
    },
    /// Recorded input: every frame is estimated, and a push waits while the
    /// worker has this much left to take.
    Wait {
        max_frames: usize,
        max_readings: usize,
    },
}

impl Overload {
    const fn limits(self) -> (usize, usize) {
        match self {
            Self::SkipToNewest {
                max_frames,
                max_readings,
            }
            | Self::Wait {
                max_frames,
                max_readings,
            } => (max_frames, max_readings),
        }
    }
}

/// Finished events a [`ThreadedVio`] keeps for a caller that stopped
/// draining; beyond, [`Overload::SkipToNewest`] drops the oldest.
pub const MAX_QUEUED_EVENTS: usize = 256;

/// The inputs and events between the task and the worker.
#[derive(Default)]
struct Queues {
    inputs: VecDeque<Input>,
    frames: usize,
    imu: usize,
    aux: usize,
    events: VecDeque<VioEvent>,
    /// The pipeline's counters after its last frame.
    pipeline: InputStats,
    /// Dropped here, before the pipeline saw them.
    frames_dropped: u64,
    imu_evicted: u64,
    events_dropped: u64,
    /// No more inputs will come.
    closed: bool,
    /// The worker ended.
    ended: bool,
}

impl Queues {
    fn count(&mut self, input: &Input, added: bool) {
        let (counter, n) = match input {
            Input::Frame(..) => (&mut self.frames, 1),
            Input::Imu(samples) => (&mut self.imu, samples.len()),
            Input::Wheel(_) | Input::Feedback(_) => (&mut self.aux, 1),
        };
        if added {
            *counter += n;
        } else {
            *counter -= n;
        }
    }

    /// Whether `input`'s kind is at its limit.
    fn full(&self, input: &Input, (max_frames, max_readings): (usize, usize)) -> bool {
        match input {
            Input::Frame(..) => self.frames >= max_frames.max(1),
            Input::Imu(_) => self.imu >= max_readings.max(1),
            Input::Wheel(_) | Input::Feedback(_) => self.aux >= max_readings.max(1),
        }
    }

    /// Drops the oldest input of `input`'s kind.
    fn evict_like(&mut self, input: &Input) {
        let same = |other: &Input| match input {
            Input::Frame(..) => matches!(other, Input::Frame(..)),
            Input::Imu(_) => matches!(other, Input::Imu(_)),
            Input::Wheel(_) | Input::Feedback(_) => {
                matches!(other, Input::Wheel(_) | Input::Feedback(_))
            }
        };
        let Some(evicted) = self
            .inputs
            .iter()
            .position(same)
            .and_then(|index| self.inputs.remove(index))
        else {
            return;
        };
        self.count(&evicted, false);
        match evicted {
            Input::Frame(..) => self.frames_dropped += 1,
            Input::Imu(samples) => self.imu_evicted += samples.len() as u64,
            Input::Wheel(_) | Input::Feedback(_) => {}
        }
    }

    /// Drops the oldest event that is not a reset.
    fn evict_event(&mut self) {
        let index = self
            .events
            .iter()
            .position(|event| !matches!(event, VioEvent::Reset(_)))
            .unwrap_or(0);
        self.events.remove(index);
        self.events_dropped += 1;
    }
}

struct Exchange {
    queues: Mutex<Queues>,
    /// Signals the worker: an input came, or the end.
    filled: Condvar,
    /// Signals a waiting push: the worker took the inputs, or ended.
    taken: Condvar,
    overload: Overload,
}

impl Exchange {
    fn lock(&self) -> MutexGuard<'_, Queues> {
        self.queues.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, input: Input) {
        let limits = self.overload.limits();
        let mut queues = self.lock();
        while queues.full(&input, limits) && !queues.ended {
            match self.overload {
                Overload::SkipToNewest { .. } => queues.evict_like(&input),
                Overload::Wait { .. } => {
                    queues = self.taken.wait(queues).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        // The worker ends early only by a panic; its estimates simply stop.
        if queues.ended {
            return;
        }
        queues.count(&input, true);
        queues.inputs.push_back(input);
        drop(queues);
        self.filled.notify_one();
    }
}

/// Marks the worker as ended even when it panics, so that no push waits for
/// it forever.
struct EndGuard<'a>(&'a Exchange);

impl Drop for EndGuard<'_> {
    fn drop(&mut self) {
        let mut queues = self.0.lock();
        queues.ended = true;
        queues.inputs.clear();
        drop(queues);
        self.0.taken.notify_all();
    }
}

/// [`VioPipeline`] on its own thread.
pub struct ThreadedVio {
    exchange: Arc<Exchange>,
    worker: Option<JoinHandle<()>>,
}

impl ThreadedVio {
    pub fn spawn(pipeline: VioPipeline, overload: Overload) -> std::io::Result<Self> {
        let exchange = Arc::new(Exchange {
            queues: Mutex::default(),
            filled: Condvar::new(),
            taken: Condvar::new(),
            overload,
        });
        let shared = Arc::clone(&exchange);
        let worker = std::thread::Builder::new()
            .name("visloc-vio".into())
            .spawn(move || worker_loop(pipeline, &shared))?;
        Ok(Self {
            exchange,
            worker: Some(worker),
        })
    }

    pub fn push_imu(&self, samples: Vec<ImuSample>) {
        if !samples.is_empty() {
            self.exchange.push(Input::Imu(samples));
        }
    }

    pub fn push_frame(&self, stamp_ns: i64, left: RawU16Image, right: Option<RawU16Image>) {
        self.exchange.push(Input::Frame(stamp_ns, left, right));
    }

    pub fn push_wheel(&self, wheel: WheelOdometry) {
        self.exchange.push(Input::Wheel(wheel));
    }

    pub fn push_feedback(&self, feedback: VioFeedback) {
        self.exchange.push(Input::Feedback(feedback));
    }

    /// The events the worker finished since the last call, without waiting.
    pub fn drain(&mut self) -> Vec<VioEvent> {
        self.exchange.lock().events.drain(..).collect()
    }

    /// The input counters, including what was dropped before the pipeline
    /// saw it.
    pub fn stats(&self) -> InputStats {
        let queues = self.exchange.lock();
        let mut stats = queues.pipeline;
        stats.frames_dropped += queues.frames_dropped;
        stats.imu_evicted += queues.imu_evicted;
        stats
    }

    /// Events dropped because the caller did not [`Self::drain`] them.
    pub fn events_dropped(&self) -> u64 {
        self.exchange.lock().events_dropped
    }

    /// Waits for the worker to work through the inputs pushed so far, under
    /// its [`Overload`] policy, and returns the remaining events (used at
    /// shutdown and in tests).
    pub fn finish(&mut self) -> Vec<VioEvent> {
        self.join();
        self.drain()
    }

    fn join(&mut self) {
        self.exchange.lock().closed = true;
        self.exchange.filled.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for ThreadedVio {
    fn drop(&mut self) {
        // Nobody will read what is left.
        self.exchange.lock().inputs.clear();
        self.join();
    }
}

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

/// One frame at a time: its events go out at once, and the inputs that came
/// meanwhile are taken before the next frame is chosen.
fn worker_loop(mut pipeline: VioPipeline, exchange: &Exchange) {
    let _guard = EndGuard(exchange);
    let live = matches!(exchange.overload, Overload::SkipToNewest { .. });
    let mut events = Vec::new();
    // Whether the last step estimated a frame: it took time, and another
    // frame may be ready.
    let mut solved = false;
    loop {
        let newest = pipeline.inputs.newest_ready_ns();
        let mut waited = false;
        // Lossless: nothing more is taken while a frame is ready, or the
        // frames would pile up here instead of making the pushes wait.
        let inputs = if !live && newest.is_some() && solved {
            VecDeque::new()
        } else {
            let mut queues = exchange.lock();
            while queues.inputs.is_empty() && !solved {
                if queues.closed {
                    return;
                }
                waited = true;
                queues = exchange
                    .filled
                    .wait(queues)
                    .unwrap_or_else(|e| e.into_inner());
            }
            (queues.frames, queues.imu, queues.aux) = (0, 0, 0);
            std::mem::take(&mut queues.inputs)
        };
        exchange.taken.notify_all();
        for input in inputs {
            apply(&mut pipeline, input);
        }
        if live && solved && !waited && pipeline.inputs.newest_ready_ns() != newest {
            pipeline.inputs.skip_to_newest_ready();
        }
        solved = pipeline.step_frame(&mut events);
        let mut queues = exchange.lock();
        queues.pipeline = pipeline.stats();
        for event in events.drain(..) {
            queues.events.push_back(event);
            if live && queues.events.len() > MAX_QUEUED_EVENTS {
                queues.evict_event();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;
    use std::time::Duration;

    fn frame(ns: i64) -> Input {
        Input::Frame(ns, RawU16Image::new(1, 1, vec![0]).unwrap(), None)
    }

    fn imu(ns: i64) -> Input {
        Input::Imu(vec![ImuSample::new(ns, Vector3::zeros(), Vector3::zeros())])
    }

    fn exchange(overload: Overload) -> Exchange {
        Exchange {
            queues: Mutex::default(),
            filled: Condvar::new(),
            taken: Condvar::new(),
            overload,
        }
    }

    /// A worker stuck in one solve: a live push neither waits nor grows the
    /// queue, and what is kept is the newest of each kind.
    #[test]
    fn live_inputs_stay_bounded_while_the_worker_is_stuck() {
        let exchange = exchange(Overload::SkipToNewest {
            max_frames: 2,
            max_readings: 3,
        });
        for ns in 0..100 {
            exchange.push(imu(ns));
            exchange.push(frame(ns));
        }
        let queues = exchange.lock();
        let mut stamps = (Vec::new(), Vec::new());
        for input in &queues.inputs {
            match input {
                Input::Imu(samples) => stamps.0.push(samples[0].timestamp_ns),
                Input::Frame(ns, ..) => stamps.1.push(*ns),
                _ => unreachable!(),
            }
        }
        assert_eq!(stamps, (vec![97, 98, 99], vec![98, 99]));
        assert_eq!((queues.frames_dropped, queues.imu_evicted), (98, 97));
        assert_eq!((queues.frames, queues.imu), (2, 3));
    }

    #[test]
    fn a_waiting_push_ends_with_the_worker() {
        let exchange = exchange(Overload::Wait {
            max_frames: 1,
            max_readings: 1,
        });
        exchange.push(frame(0));
        std::thread::scope(|scope| {
            let push = scope.spawn(|| exchange.push(frame(1)));
            std::thread::sleep(Duration::from_millis(50));
            assert!(!push.is_finished());
            // As when the worker panics.
            drop(EndGuard(&exchange));
            push.join().unwrap();
        });
        assert!(exchange.lock().inputs.is_empty());
    }

    #[test]
    fn undrained_events_are_dropped_oldest_first_but_resets_stay() {
        let mut queues = Queues::default();
        queues.events.extend([
            VioEvent::Reset("lost".into()),
            VioEvent::Held,
            VioEvent::Skipped("size".into()),
        ]);
        queues.evict_event();
        assert_eq!(queues.events_dropped, 1);
        assert!(matches!(
            queues.events.make_contiguous(),
            [VioEvent::Reset(_), VioEvent::Skipped(_)]
        ));
    }
}
