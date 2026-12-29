//! IMU interval bookkeeping between the Copper inputs and the estimator.
//!
//! The same release policy as `ros2/visloc-ros2`'s `VioInputs` (and the
//! EuRoC reader the Basalt demos use), minus stereo pairing: Copper delivers
//! a [`crate::msgs::CameraFrame`] with both images already together.
//!
//! * a frame is released only once IMU data reaches its stamp, so every
//!   released IMU interval is complete;
//! * frame `k` gets the samples in `(t_{k-1}, t_k]` (the first frame: every
//!   buffered sample `<= t_0`) and the first frame also gets the first sample
//!   at or after `t_0` as Basalt's initialization sample;
//! * the frame queue and the IMU buffer are bounded (drop-oldest), so a dead
//!   IMU cannot grow memory.

use std::collections::VecDeque;

use visloc_basalt::{ImuSample, RawU16Image};

/// One estimator input: a camera frame plus its IMU interval.
#[derive(Clone, Debug, PartialEq)]
pub struct SensorPacket {
    /// Frame time in the IMU clock (camera stamp + `cam_time_offset_ns`).
    pub stamp_ns: i64,
    /// The camera frame's own stamp.
    pub camera_stamp_ns: i64,
    pub left: RawU16Image,
    pub right: Option<RawU16Image>,
    pub imu: Vec<ImuSample>,
    pub initialization_imu: Option<ImuSample>,
}

/// Counters for diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputStats {
    pub frames_released: u64,
    /// Frames evicted from the full queue or not newer than the last one.
    pub frames_dropped: u64,
    pub imu_out_of_order: u64,
    pub imu_evicted: u64,
}

struct QueuedFrame {
    camera_stamp_ns: i64,
    left: RawU16Image,
    right: Option<RawU16Image>,
}

/// The VIO task's input side.
pub struct VioInputs {
    cam_time_offset_ns: i64,
    max_frames: usize,
    imu_capacity: usize,
    frames: VecDeque<QueuedFrame>,
    imu: VecDeque<ImuSample>,
    last_released_ns: Option<i64>,
    stats: InputStats,
}

impl VioInputs {
    pub fn new(max_frames: usize, imu_capacity: usize, cam_time_offset_ns: i64) -> Self {
        Self {
            cam_time_offset_ns,
            max_frames: max_frames.max(1),
            imu_capacity: imu_capacity.max(2),
            frames: VecDeque::new(),
            imu: VecDeque::new(),
            last_released_ns: None,
            stats: InputStats::default(),
        }
    }

    pub const fn stats(&self) -> InputStats {
        self.stats
    }

    /// Stamp (IMU clock) of the newest queued frame that IMU data covers.
    pub fn newest_ready_ns(&self) -> Option<i64> {
        let latest_imu = self.imu.back()?.timestamp_ns;
        self.frames
            .iter()
            .rev()
            .map(|frame| frame.camera_stamp_ns + self.cam_time_offset_ns)
            .find(|&frame_ns| {
                frame_ns <= latest_imu && self.last_released_ns.is_none_or(|last| frame_ns > last)
            })
    }

    /// Drops every queued frame older than the newest one that is ready, so
    /// the next [`Self::pop_ready`] releases that one. Its IMU interval still
    /// starts at the last released frame. Frames that wait for IMU stay.
    pub fn skip_to_newest_ready(&mut self) {
        let Some(newest_ns) = self.newest_ready_ns() else {
            return;
        };
        while self
            .frames
            .front()
            .is_some_and(|frame| frame.camera_stamp_ns + self.cam_time_offset_ns < newest_ns)
        {
            self.frames.pop_front();
            self.stats.frames_dropped += 1;
        }
    }

    pub fn queued_frames(&self) -> usize {
        self.frames.len()
    }

    /// Appends an IMU sample. Non-increasing stamps are rejected (Basalt's
    /// IMU queue requires strictly increasing time).
    pub fn push_imu(&mut self, sample: ImuSample) -> bool {
        if self
            .imu
            .back()
            .is_some_and(|last| sample.timestamp_ns <= last.timestamp_ns)
        {
            self.stats.imu_out_of_order += 1;
            return false;
        }
        self.imu.push_back(sample);
        while self.imu.len() > self.imu_capacity {
            self.imu.pop_front();
            self.stats.imu_evicted += 1;
        }
        true
    }

    /// Queues a camera frame (drop-oldest when full).
    pub fn push_frame(
        &mut self,
        camera_stamp_ns: i64,
        left: RawU16Image,
        right: Option<RawU16Image>,
    ) {
        self.frames.push_back(QueuedFrame {
            camera_stamp_ns,
            left,
            right,
        });
        while self.frames.len() > self.max_frames {
            self.frames.pop_front();
            self.stats.frames_dropped += 1;
        }
    }

    /// Releases the oldest queued frame with its IMU interval once IMU data
    /// covers its stamp.
    pub fn pop_ready(&mut self) -> Option<SensorPacket> {
        loop {
            let frame_ns = self.frames.front()?.camera_stamp_ns + self.cam_time_offset_ns;
            if self.last_released_ns.is_some_and(|last| frame_ns <= last) {
                self.frames.pop_front();
                self.stats.frames_dropped += 1;
                continue;
            }
            let latest_imu = self.imu.back()?.timestamp_ns;
            if latest_imu < frame_ns {
                return None;
            }
            let frame = self.frames.pop_front().expect("front exists");
            let initialization_imu = if self.last_released_ns.is_none() {
                self.imu
                    .iter()
                    .find(|sample| sample.timestamp_ns >= frame_ns)
                    .copied()
            } else {
                None
            };
            let mut imu = Vec::new();
            while let Some(sample) = self.imu.front() {
                if sample.timestamp_ns > frame_ns {
                    break;
                }
                let sample = self.imu.pop_front().expect("front exists");
                if self
                    .last_released_ns
                    .is_none_or(|after| sample.timestamp_ns > after)
                {
                    imu.push(sample);
                }
            }
            self.last_released_ns = Some(frame_ns);
            self.stats.frames_released += 1;
            return Some(SensorPacket {
                stamp_ns: frame_ns,
                camera_stamp_ns: frame.camera_stamp_ns,
                left: frame.left,
                right: frame.right,
                imu,
                initialization_imu,
            });
        }
    }

    /// Forgets the released-frame history (after an estimator reset): the
    /// next frame is a first frame again.
    pub fn reset_stream(&mut self) {
        self.last_released_ns = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;

    fn imu(ns: i64) -> ImuSample {
        ImuSample::new(ns, Vector3::zeros(), Vector3::new(9.81, 0.0, 0.0))
    }

    fn image() -> RawU16Image {
        RawU16Image::new(2, 2, vec![0; 4]).unwrap()
    }

    #[test]
    fn frames_wait_for_imu_coverage_and_get_half_open_intervals() {
        let mut inputs = VioInputs::new(4, 100, 0);
        for ns in [0, 10, 20, 30] {
            inputs.push_imu(imu(ns));
        }
        inputs.push_frame(25, image(), None);
        inputs.push_frame(45, image(), None);
        let first = inputs.pop_ready().unwrap();
        assert_eq!(first.stamp_ns, 25);
        let stamps: Vec<_> = first.imu.iter().map(|s| s.timestamp_ns).collect();
        assert_eq!(stamps, [0, 10, 20]);
        assert_eq!(first.initialization_imu.unwrap().timestamp_ns, 30);
        // IMU only reaches 30 < 45.
        assert!(inputs.pop_ready().is_none());
        inputs.push_imu(imu(40));
        inputs.push_imu(imu(50));
        let second = inputs.pop_ready().unwrap();
        let stamps: Vec<_> = second.imu.iter().map(|s| s.timestamp_ns).collect();
        assert_eq!(stamps, [30, 40]);
        assert!(second.initialization_imu.is_none());
    }

    #[test]
    fn skipping_keeps_the_newest_ready_frame_and_those_waiting_for_imu() {
        let mut inputs = VioInputs::new(8, 100, 0);
        inputs.push_imu(imu(0));
        inputs.push_frame(0, image(), None);
        assert_eq!(inputs.pop_ready().unwrap().stamp_ns, 0);
        assert_eq!(inputs.newest_ready_ns(), None);
        for ns in [10, 20, 30, 40] {
            inputs.push_imu(imu(ns));
        }
        for ns in [10, 20, 30, 50] {
            inputs.push_frame(ns, image(), None);
        }
        assert_eq!(inputs.newest_ready_ns(), Some(30));
        inputs.skip_to_newest_ready();
        assert_eq!(inputs.stats().frames_dropped, 2);
        let packet = inputs.pop_ready().unwrap();
        assert_eq!(packet.stamp_ns, 30);
        // No IMU reading is lost with the skipped frames.
        let stamps: Vec<_> = packet.imu.iter().map(|s| s.timestamp_ns).collect();
        assert_eq!(stamps, [10, 20, 30]);
        // 50 still waits for its IMU.
        inputs.skip_to_newest_ready();
        assert!(inputs.pop_ready().is_none());
        inputs.push_imu(imu(50));
        assert_eq!(inputs.pop_ready().unwrap().stamp_ns, 50);
        assert_eq!(inputs.stats().frames_dropped, 2);
    }

    #[test]
    fn camera_offset_shifts_into_the_imu_clock() {
        let mut inputs = VioInputs::new(4, 100, 5);
        for ns in [0, 10, 20, 30] {
            inputs.push_imu(imu(ns));
        }
        inputs.push_frame(25, image(), None);
        let packet = inputs.pop_ready().unwrap();
        assert_eq!(packet.stamp_ns, 30);
        assert_eq!(packet.camera_stamp_ns, 25);
        assert_eq!(packet.imu.len(), 4);
    }

    #[test]
    fn queues_are_bounded_and_stale_frames_dropped() {
        let mut inputs = VioInputs::new(2, 3, 0);
        for ns in [0, 10, 20, 30] {
            inputs.push_imu(imu(ns));
        }
        assert!(!inputs.push_imu(imu(30)));
        assert_eq!(inputs.stats().imu_out_of_order, 1);
        assert_eq!(inputs.stats().imu_evicted, 1);
        for ns in [5, 15, 25] {
            inputs.push_frame(ns, image(), None);
        }
        assert_eq!(inputs.stats().frames_dropped, 1);
        assert_eq!(inputs.pop_ready().unwrap().stamp_ns, 15);
        inputs.push_frame(10, image(), None);
        assert_eq!(inputs.pop_ready().unwrap().stamp_ns, 25);
        assert!(inputs.pop_ready().is_none());
        assert_eq!(inputs.stats().frames_dropped, 2);
    }
}
