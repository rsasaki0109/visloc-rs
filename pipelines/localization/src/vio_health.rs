//! Health of a visual-inertial odometry from its own state, to tell a sensor
//! fault from a hard stretch of a healthy run.
//!
//! The map fixes' NIS ([`crate::sequential`]) compares the odometry with the
//! map. A moderate fault and a hard but healthy stretch both raise it. Two
//! signals of the VIO itself separate them (measured on EuRoC with injected
//! faults, `docs/localization_integrity.md`):
//!
//! - **Rotation correction:** how far the window optimization turned the
//!   newest frame's IMU-propagated attitude. A camera-IMU clock offset makes
//!   the IMU and the images disagree on every turn, so the optimizer keeps
//!   pulling the prediction (2× at 10 ms, 6× at 30 ms on EuRoC).
//! - **Accelerometer bias:** the norm of its estimate. A wrong camera-IMU
//!   rotation tilts the visual gravity against the IMU's, and the estimator
//!   absorbs the tilt into the accelerometer bias (3× at 1°, 10× at 3°).
//!
//! [`VioHealthMonitor`] keeps a rolling median of each over a time window per
//! [`VioHealthCheck`] and flags a check whose median exceeds its bound, once
//! the window is full and past a warm-up for the biases to settle. Run a slow
//! check (30 s window) for subtle faults next to a fast one (5 s) for gross
//! ones. The bounds belong to the platform: set them from healthy runs of it
//! (`scripts/evaluate_vio_health.py`).

use std::collections::VecDeque;

/// One rolling-median check. A bound of 0 (or less) turns that signal off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VioHealthCheck {
    /// Rolling window (s); the median is reported once samples span it.
    pub window_s: f64,
    /// Time after the start (or a reset) before the check can flag (s).
    pub warmup_s: f64,
    /// Bound on the median rotation correction (degrees).
    pub max_rotation_correction_deg: f64,
    /// Bound on the median accelerometer bias norm (m/s²).
    pub max_accel_bias_m_s2: f64,
}

impl VioHealthCheck {
    /// Whether the check has a usable window and at least one bound.
    pub fn is_valid(&self) -> bool {
        self.window_s.is_finite()
            && self.window_s > 0.0
            && self.warmup_s.is_finite()
            && self.warmup_s >= 0.0
            && !self.max_rotation_correction_deg.is_nan()
            && !self.max_accel_bias_m_s2.is_nan()
            && (self.max_rotation_correction_deg > 0.0 || self.max_accel_bias_m_s2 > 0.0)
    }
}

/// Which signal broke a check's bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VioHealthFault {
    /// The rotation correction: a likely camera-IMU clock offset.
    RotationCorrection,
    /// The accelerometer bias: a likely camera-IMU extrinsic error.
    AccelBias,
}

impl std::fmt::Display for VioHealthFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::RotationCorrection => {
                "rotation correction above its bound (camera-IMU clock offset?)"
            }
            Self::AccelBias => "accelerometer bias above its bound (camera-IMU extrinsic?)",
        })
    }
}

/// One check's state after a sample.
#[derive(Clone, Debug, PartialEq)]
pub struct VioHealthStatus {
    /// Rolling medians, once the window is full.
    pub rotation_correction_deg: Option<f64>,
    pub accel_bias_m_s2: Option<f64>,
    /// The bounds broken now (empty while warming up or healthy).
    pub faults: Vec<VioHealthFault>,
}

/// Rolling-median health checks over a VIO's per-frame signals.
#[derive(Clone, Debug)]
pub struct VioHealthMonitor {
    checks: Vec<VioHealthCheck>,
    longest_window_ns: i64,
    /// `(stamp_ns, rotation correction deg, accel bias norm)`, oldest first.
    samples: VecDeque<(i64, f64, f64)>,
    start_ns: Option<i64>,
    /// Frames on which each check flagged, since construction.
    flagged_frames: Vec<u64>,
}

impl VioHealthMonitor {
    /// `None` unless every check [`VioHealthCheck::is_valid`] and there is
    /// at least one.
    pub fn new(checks: Vec<VioHealthCheck>) -> Option<Self> {
        if checks.is_empty() || !checks.iter().all(VioHealthCheck::is_valid) {
            return None;
        }
        let longest_window_ns = checks
            .iter()
            .map(|check| (check.window_s * 1e9).ceil() as i64)
            .max()
            .unwrap_or(0);
        Some(Self {
            flagged_frames: vec![0; checks.len()],
            checks,
            longest_window_ns,
            samples: VecDeque::new(),
            start_ns: None,
        })
    }

    pub fn checks(&self) -> &[VioHealthCheck] {
        &self.checks
    }

    /// Frames each check flagged on since construction (survives resets).
    pub fn flagged_frames(&self) -> &[u64] {
        &self.flagged_frames
    }

    /// Forgets the samples and restarts the warm-up, e.g. after the VIO was
    /// reset.
    pub fn reset(&mut self) {
        self.samples.clear();
        self.start_ns = None;
    }

    /// Adds one frame and returns each check's status, in order. A sample
    /// older than the newest one, or with a non-finite value, is ignored
    /// (the statuses are those of the current window).
    pub fn update(
        &mut self,
        stamp_ns: i64,
        rotation_correction_deg: f64,
        accel_bias_m_s2: f64,
    ) -> Vec<VioHealthStatus> {
        let in_order = self
            .samples
            .back()
            .is_none_or(|&(newest, _, _)| stamp_ns > newest);
        if in_order && rotation_correction_deg.is_finite() && accel_bias_m_s2.is_finite() {
            self.start_ns.get_or_insert(stamp_ns);
            self.samples
                .push_back((stamp_ns, rotation_correction_deg, accel_bias_m_s2));
            while self
                .samples
                .front()
                .is_some_and(|&(oldest, _, _)| stamp_ns - oldest > self.longest_window_ns)
            {
                self.samples.pop_front();
            }
        }
        let Some(&(newest, _, _)) = self.samples.back() else {
            return self
                .checks
                .iter()
                .map(|_| VioHealthStatus {
                    rotation_correction_deg: None,
                    accel_bias_m_s2: None,
                    faults: Vec::new(),
                })
                .collect();
        };
        let start = self.start_ns.unwrap_or(newest);
        let mut statuses = Vec::with_capacity(self.checks.len());
        for (index, check) in self.checks.iter().enumerate() {
            let window_ns = (check.window_s * 1e9).ceil() as i64;
            let first_in_window = newest - window_ns;
            let full = newest - start >= window_ns;
            let (rotation, bias) = if full {
                let mut rotations = Vec::new();
                let mut biases = Vec::new();
                for &(stamp, rotation, bias) in self.samples.iter().rev() {
                    if stamp < first_in_window {
                        break;
                    }
                    rotations.push(rotation);
                    biases.push(bias);
                }
                (median(&mut rotations), median(&mut biases))
            } else {
                (None, None)
            };
            let mut faults = Vec::new();
            if in_order && newest - start >= (check.warmup_s * 1e9) as i64 {
                if check.max_rotation_correction_deg > 0.0
                    && rotation.is_some_and(|r| r > check.max_rotation_correction_deg)
                {
                    faults.push(VioHealthFault::RotationCorrection);
                }
                if check.max_accel_bias_m_s2 > 0.0
                    && bias.is_some_and(|b| b > check.max_accel_bias_m_s2)
                {
                    faults.push(VioHealthFault::AccelBias);
                }
            }
            if !faults.is_empty() {
                self.flagged_frames[index] += 1;
            }
            statuses.push(VioHealthStatus {
                rotation_correction_deg: rotation,
                accel_bias_m_s2: bias,
                faults,
            });
        }
        statuses
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[middle]
    } else {
        0.5 * (values[middle - 1] + values[middle])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME_NS: i64 = 50_000_000; // 20 Hz

    fn check(window_s: f64, warmup_s: f64) -> VioHealthCheck {
        VioHealthCheck {
            window_s,
            warmup_s,
            max_rotation_correction_deg: 0.03,
            max_accel_bias_m_s2: 0.06,
        }
    }

    #[test]
    fn rejects_unusable_checks() {
        assert!(VioHealthMonitor::new(Vec::new()).is_none());
        let off = VioHealthCheck {
            max_rotation_correction_deg: 0.0,
            max_accel_bias_m_s2: 0.0,
            ..check(5.0, 0.0)
        };
        assert!(VioHealthMonitor::new(vec![off]).is_none());
        assert!(VioHealthMonitor::new(vec![check(0.0, 0.0)]).is_none());
        assert!(VioHealthMonitor::new(vec![check(5.0, -1.0)]).is_none());
        assert!(VioHealthMonitor::new(vec![check(f64::NAN, 0.0)]).is_none());
        assert!(VioHealthMonitor::new(vec![check(5.0, 10.0)]).is_some());
    }

    #[test]
    fn median_waits_for_a_full_window_and_matches_the_samples() {
        let mut monitor = VioHealthMonitor::new(vec![check(1.0, 0.0)]).expect("valid");
        // Rotation corrections 0, 0.001, ..., bias constant.
        for i in 0..20 {
            let status = &monitor.update(i * FRAME_NS, i as f64 * 0.001, 0.02)[0];
            assert_eq!(status.rotation_correction_deg, None, "frame {i}");
        }
        let status = &monitor.update(20 * FRAME_NS, 0.020, 0.02)[0];
        // Frames 0..=20 span 1 s: the median of 0..0.020 is 0.010.
        assert!((status.rotation_correction_deg.expect("full") - 0.010).abs() < 1e-12);
        assert_eq!(status.accel_bias_m_s2, Some(0.02));
        assert!(status.faults.is_empty());
    }

    #[test]
    fn a_clock_like_fault_is_flagged_after_half_a_window_and_not_before() {
        // Healthy: 10 mdeg; from 60 s on, 60 mdeg (a 30 ms clock offset on
        // EuRoC). Fast check: 5 s, bound 30 mdeg.
        let mut monitor =
            VioHealthMonitor::new(vec![check(5.0, 10.0), check(30.0, 30.0)]).expect("valid");
        let onset = 1200;
        let mut first = [None, None];
        for i in 0..2400 {
            let rotation = if i < onset { 0.010 } else { 0.060 };
            for (k, status) in monitor
                .update(i * FRAME_NS, rotation, 0.03)
                .iter()
                .enumerate()
            {
                if !status.faults.is_empty() {
                    assert!(i >= onset, "check {k} flagged before the onset");
                    assert_eq!(status.faults, vec![VioHealthFault::RotationCorrection]);
                    first[k].get_or_insert(i);
                }
            }
        }
        // The median crosses once more than half its window is faulty.
        let delay_s = |frame: Option<i64>| (frame.expect("flagged") - onset) as f64 * 0.05;
        assert!(
            (delay_s(first[0]) - 2.5).abs() <= 0.1,
            "{}",
            delay_s(first[0])
        );
        assert!(
            (delay_s(first[1]) - 15.0).abs() <= 0.1,
            "{}",
            delay_s(first[1])
        );
        assert_eq!(monitor.flagged_frames()[0], (2400 - onset - 50) as u64);
    }

    #[test]
    fn warm_up_and_reset_hold_flags_back() {
        let mut monitor = VioHealthMonitor::new(vec![check(1.0, 10.0)]).expect("valid");
        // A bias still settling: high, but inside the warm-up.
        for i in 0..200 {
            let status = &monitor.update(i * FRAME_NS, 0.01, 0.2)[0];
            assert!(status.faults.is_empty(), "frame {i}");
        }
        let status = &monitor.update(200 * FRAME_NS, 0.01, 0.2)[0];
        assert_eq!(status.faults, vec![VioHealthFault::AccelBias]);
        monitor.reset();
        let status = &monitor.update(201 * FRAME_NS, 0.01, 0.2)[0];
        assert!(status.faults.is_empty());
        assert_eq!(status.accel_bias_m_s2, None);
        assert_eq!(monitor.flagged_frames(), &[1]);
    }

    #[test]
    fn ignores_stale_and_non_finite_samples() {
        let mut monitor = VioHealthMonitor::new(vec![check(1.0, 0.0)]).expect("valid");
        for i in 0..=20 {
            monitor.update(i * FRAME_NS, 0.01, 0.02);
        }
        let status = &monitor.update(21 * FRAME_NS, f64::NAN, 0.02)[0];
        assert_eq!(status.rotation_correction_deg, Some(0.01));
        // Older than the newest: ignored, and never flags.
        let status = &monitor.update(5 * FRAME_NS, 9.0, 9.0)[0];
        assert_eq!(status.rotation_correction_deg, Some(0.01));
        assert!(status.faults.is_empty());
    }
}
