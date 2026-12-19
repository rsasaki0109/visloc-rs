//! Online camera-IMU time offset, from the estimator's own reprojection
//! errors.
//!
//! A frame stamped `t` whose pixels were really taken at IMU time `t + d`
//! shows each point where the camera's pose at `t + d` puts it: about
//! `v d` from where the pose at `t` puts it, `v` being the point's image
//! velocity. The estimator places the frame's pose at `t` from the IMU, so
//! its reprojection errors `r = project(pose(t), X) - observed` lean
//! against the image velocities, and `d = -sum(v . r) / sum(v . v)` over a
//! second of tracked points measures the offset (the image-velocity term of
//! VINS-Mono's online temporal calibration, Qin and Shen 2018). The window
//! also bends its poses and points towards the wrongly timed images, so a
//! measurement sees only part of the offset: [`OffsetTracker`] adds a
//! fraction of it to the frame stamps, starts measuring afresh, and repeats.
//!
//! Unlike [`crate::sync::TimeSync`], which matches visual and gyroscope
//! rotations, this needs no rotation-dominated motion: any motion that
//! moves points in the image measures it, and translation as well.

use std::collections::{HashMap, VecDeque};

use nalgebra::Vector3;
use visloc_core::geometry::SE3;

/// Seconds of tracked points behind one measurement.
const MEASURE_S: f64 = 1.0;
/// Points (with a previous position and a landmark) a measurement needs, and
/// the RMS image speed (pixels per second) below which the image moved too
/// little to show an offset.
const MIN_POINTS: usize = 200;
const MIN_SPEED_PX_S: f64 = 20.0;
/// Reprojection errors beyond this (pixels) are outliers, not timing.
const MAX_ERROR_PX: f64 = 3.0;
/// Fraction of each measurement applied, the largest step and the largest
/// offset (seconds).
const GAIN: f64 = 3.0;
const MAX_STEP_S: f64 = 0.005;
const MAX_OFFSET_S: f64 = 0.1;

/// Frames back from the newest whose pose is measured: the window has
/// refined it with the frames since, where the newest pose is still mostly
/// the IMU's prediction (and lags it, biasing the measurement).
pub const LAG_FRAMES: u64 = 3;

/// Estimates and applies the offset; see the module documentation.
#[derive(Debug, Clone, Default)]
pub struct OffsetTracker {
    pub enabled: bool,
    /// Seconds added to the frame stamps before the estimator sees them.
    pub offset_s: f64,
    /// The last measurement (seconds, of the offset left over) and how many
    /// have been applied.
    pub last_measured_s: Option<f64>,
    pub updates: u32,
    /// Recent frames: estimator frame id, (shifted) stamp, points by id.
    frames: VecDeque<(u64, i64, HashMap<u64, (f64, f64)>)>,
    since_ns: Option<i64>,
    sum_vr: f64,
    sum_vv: f64,
    points: usize,
}

impl OffsetTracker {
    /// The stamp the estimator gets for a frame stamped `timestamp_ns`.
    pub fn shift(&self, timestamp_ns: i64) -> i64 {
        if self.enabled {
            timestamp_ns + (self.offset_s * 1e9).round() as i64
        } else {
            timestamp_ns
        }
    }

    /// Forget the recent frames (after a reset).
    pub fn break_chain(&mut self) {
        self.frames.clear();
    }

    /// One tracked frame: its estimator frame id, (shifted) stamp and points
    /// `(id, x, y)` in the pinhole image.
    pub fn push_frame(&mut self, frame_id: u64, timestamp_ns: i64, tracks: &[(u64, f32, f32)]) {
        if !self.enabled {
            return;
        }
        if self
            .frames
            .back()
            .is_some_and(|&(id, _, _)| id + 1 != frame_id)
        {
            self.frames.clear();
        }
        let points = tracks
            .iter()
            .map(|&(id, x, y)| (id, (f64::from(x), f64::from(y))))
            .collect();
        self.frames.push_back((frame_id, timestamp_ns, points));
        while self.frames.len() > 2 * LAG_FRAMES as usize + 2 {
            self.frames.pop_front();
        }
    }

    /// Measures frame `frame_id` (pushed, with its neighbours) at its
    /// refined camera pose, against the landmarks by id (both in the
    /// estimator's world); every [`MEASURE_S`] applies what was measured.
    pub fn measure(
        &mut self,
        frame_id: u64,
        camera_to_world: &SE3,
        landmarks: &HashMap<u64, Vector3<f64>>,
        (fx, fy, cx, cy): (f64, f64, f64, f64),
    ) {
        if !self.enabled {
            return;
        }
        let find = |id: u64| self.frames.iter().find(|f| f.0 == id);
        let (Some(before), Some(frame), Some(after)) = (
            frame_id.checked_sub(1).and_then(find),
            find(frame_id),
            find(frame_id + 1),
        ) else {
            return;
        };
        let dt = (after.1 - before.1) as f64 * 1e-9;
        if !(dt > 0.0 && dt < 0.4) {
            return;
        }
        let world_to_camera = camera_to_world.inverse();
        let (mut vr, mut vv, mut n) = (0.0, 0.0, 0);
        for (id, &(x, y)) in &frame.2 {
            let (Some(&(x0, y0)), Some(&(x1, y1)), Some(point)) =
                (before.2.get(id), after.2.get(id), landmarks.get(id))
            else {
                continue;
            };
            let p = world_to_camera.transform_point(&(*point).into());
            if p.z < 0.1 {
                continue;
            }
            let (rx, ry) = (fx * p.x / p.z + cx - x, fy * p.y / p.z + cy - y);
            if rx * rx + ry * ry > MAX_ERROR_PX * MAX_ERROR_PX {
                continue;
            }
            // The point's image velocity, central difference.
            let (vx, vy) = ((x1 - x0) / dt, (y1 - y0) / dt);
            vr += vx * rx + vy * ry;
            vv += vx * vx + vy * vy;
            n += 1;
        }
        self.sum_vr += vr;
        self.sum_vv += vv;
        self.points += n;
        let timestamp_ns = frame.1;
        let since = *self.since_ns.get_or_insert(timestamp_ns);
        if ((timestamp_ns - since) as f64) * 1e-9 < MEASURE_S {
            return;
        }
        let speed = (self.sum_vv / self.points.max(1) as f64).sqrt();
        if self.points >= MIN_POINTS && speed >= MIN_SPEED_PX_S {
            let measured = -self.sum_vr / self.sum_vv;
            self.last_measured_s = Some(measured);
            let step = (GAIN * measured).clamp(-MAX_STEP_S, MAX_STEP_S);
            self.offset_s = (self.offset_s + step).clamp(-MAX_OFFSET_S, MAX_OFFSET_S);
            self.updates += 1;
        }
        self.since_ns = Some(timestamp_ns);
        self.sum_vr = 0.0;
        self.sum_vv = 0.0;
        self.points = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    /// A camera swaying sideways in front of points about 4 m ahead, its
    /// frames stamped `offset` early: the tracker's stamps converge to the
    /// truth.
    #[test]
    fn recovers_a_constant_offset() {
        let offset = 0.012;
        let k = (300.0, 300.0, 160.0, 120.0);
        let landmarks: HashMap<u64, Vector3<f64>> = (0..400u64)
            .map(|i| {
                let (a, b) = ((i % 20) as f64, (i / 20) as f64);
                (
                    i,
                    Vector3::new(a * 0.3 - 3.0, b * 0.2 - 2.0, 4.0 + 0.1 * (a % 3.0)),
                )
            })
            .collect();
        let pose_at = |t: f64| {
            SE3::new(
                UnitQuaternion::identity(),
                Vector3::new(0.4 * (2.0 * t).sin(), 0.1 * (3.0 * t).sin(), 0.0),
            )
        };
        let mut tracker = OffsetTracker {
            enabled: true,
            ..OffsetTracker::default()
        };
        let mut stamps = Vec::new();
        for frame in 0..600u64 {
            let stamp = frame as f64 / 30.0;
            // Pixels from the true capture time; the pose from the stamp the
            // estimator is given.
            let truth = pose_at(stamp + offset).inverse();
            let tracks: Vec<(u64, f32, f32)> = landmarks
                .iter()
                .filter_map(|(&id, x)| {
                    let p = truth.transform_point(&(*x).into());
                    let (u, v) = (k.0 * p.x / p.z + k.2, k.1 * p.y / p.z + k.3);
                    (0.0..320.0)
                        .contains(&u)
                        .then_some((id, u as f32, v as f32))
                })
                .collect();
            let shifted = tracker.shift((stamp * 1e9) as i64);
            tracker.push_frame(frame, shifted, &tracks);
            stamps.push(shifted);
            if let Some(target) = frame.checked_sub(LAG_FRAMES) {
                let at = stamps[target as usize] as f64 * 1e-9;
                tracker.measure(target, &pose_at(at), &landmarks, k);
            }
        }
        assert!(tracker.updates > 10);
        assert!(
            (tracker.offset_s - offset).abs() < 5e-4,
            "offset {} s",
            tracker.offset_s
        );
    }

    #[test]
    fn disabled_leaves_stamps_alone() {
        let tracker = OffsetTracker {
            offset_s: 0.01,
            ..OffsetTracker::default()
        };
        assert_eq!(tracker.shift(1_000), 1_000);
    }
}
