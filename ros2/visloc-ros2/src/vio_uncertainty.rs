//! `visloc_vio_node`'s uncertainty watch: parameters, monitor, diagnostics.
//!
//! Each estimate carries [`crate::vio::VioEstimate::velocity_stddev_m_s`],
//! the largest one-sigma of the velocity in the covariance the estimator
//! itself holds (`BasaltVioEstimator::state_covariance`: prior, IMU and
//! landmarks). With a view the images pin the velocity; on the IMU alone its
//! uncertainty can only grow. [`UncertaintyMonitor`] reports ERROR above a
//! bound: the state is getting uncertain, stop.
//!
//! It comes later than [`crate::vio_degeneracy`], whose WARN says the images
//! have gone weak. The scale of the covariance is too small by a factor that
//! differs between recordings, so the bound is a detection threshold set from
//! healthy runs, not an error in m/s (docs/localization_integrity.md).

use crate::msgs::{DiagnosticArray, DiagnosticStatus, Header, KeyValue, Time};
use crate::params::NodeArgs;

/// `vio_uncertainty*` parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UncertaintyParams {
    /// Bound on the velocity's largest one-sigma (m/s).
    pub max_velocity_stddev_m_s: f64,
    /// After a start or reset, above the bound is only a WARN this long (s).
    pub warmup_s: f64,
}

impl UncertaintyParams {
    /// Reads every `vio_uncertainty*` parameter (so unknown ones still fail);
    /// `None` unless `vio_uncertainty` is on.
    pub fn from_args(args: &NodeArgs) -> Result<Option<Self>, String> {
        let enabled = args.flag("vio_uncertainty", false)?;
        let params = Self {
            max_velocity_stddev_m_s: args
                .parsed_or("vio_uncertainty_max_velocity_stddev_m_s", 0.0f64)?,
            warmup_s: args.parsed_or("vio_uncertainty_warmup_s", 2.0f64)?,
        };
        if !enabled {
            return Ok(None);
        }
        if !(params.max_velocity_stddev_m_s > 0.0 && params.warmup_s >= 0.0) {
            return Err(
                "vio_uncertainty needs vio_uncertainty_max_velocity_stddev_m_s above 0 (set \
                 from healthy runs; see docs/localization_integrity.md) and a \
                 vio_uncertainty_warmup_s of at least 0"
                    .into(),
            );
        }
        Ok(Some(params))
    }
}

/// The monitor's verdict on one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UncertaintyStatus {
    Within,
    /// Above the bound, but the estimator has only just started.
    Starting,
    /// Above the bound, or the estimator's system does not determine the
    /// velocity at all.
    Uncertain,
}

/// The velocity's one-sigma against a bound, after a warm-up.
#[derive(Clone, Debug)]
pub struct UncertaintyMonitor {
    params: UncertaintyParams,
    started_ns: Option<i64>,
    flagged_frames: u64,
}

impl UncertaintyMonitor {
    pub const fn new(params: UncertaintyParams) -> Self {
        Self {
            params,
            started_ns: None,
            flagged_frames: 0,
        }
    }

    pub const fn params(&self) -> &UncertaintyParams {
        &self.params
    }

    /// Frames found uncertain since the start.
    pub const fn flagged_frames(&self) -> u64 {
        self.flagged_frames
    }

    /// Starts a new warm-up, after the estimator was reset.
    pub fn reset(&mut self) {
        self.started_ns = None;
    }

    pub fn update(&mut self, stamp_ns: i64, velocity_stddev_m_s: Option<f64>) -> UncertaintyStatus {
        let started = *self.started_ns.get_or_insert(stamp_ns);
        if velocity_stddev_m_s.is_some_and(|v| v <= self.params.max_velocity_stddev_m_s) {
            return UncertaintyStatus::Within;
        }
        if ((stamp_ns - started) as f64) < self.params.warmup_s * 1e9 {
            return UncertaintyStatus::Starting;
        }
        self.flagged_frames += 1;
        UncertaintyStatus::Uncertain
    }
}

/// `/diagnostics` for one frame: ERROR while uncertain, WARN while starting.
pub fn uncertainty_msg(
    stamp: Time,
    params: &UncertaintyParams,
    status: UncertaintyStatus,
    velocity_stddev_m_s: Option<f64>,
    flagged_frames: u64,
    node_name: &str,
) -> DiagnosticArray {
    let (level, message) = match status {
        UncertaintyStatus::Within => (
            DiagnosticStatus::OK,
            "VIO uncertainty: within bounds".to_owned(),
        ),
        UncertaintyStatus::Starting => (
            DiagnosticStatus::WARN,
            "VIO uncertainty: the estimator is starting".to_owned(),
        ),
        UncertaintyStatus::Uncertain => (
            DiagnosticStatus::ERROR,
            format!(
                "VIO uncertainty: the estimate is drifting on the IMU, stop (velocity 1-sigma \
                 {}, bound {} m/s)",
                velocity_stddev_m_s.map_or_else(|| "unknown".into(), |v| format!("{v:.4} m/s")),
                params.max_velocity_stddev_m_s
            ),
        ),
    };
    let values = [
        (
            "velocity_stddev_m_s",
            velocity_stddev_m_s.map_or_else(String::new, |v| format!("{v:.4}")),
        ),
        (
            "max_velocity_stddev_m_s",
            params.max_velocity_stddev_m_s.to_string(),
        ),
        (
            "flagged",
            (status == UncertaintyStatus::Uncertain).to_string(),
        ),
        ("flagged_frames", flagged_frames.to_string()),
    ]
    .map(|(key, value)| KeyValue {
        key: key.to_owned(),
        value,
    })
    .to_vec();
    DiagnosticArray {
        header: Header::new(stamp, ""),
        status: vec![DiagnosticStatus {
            level,
            name: format!("{node_name}: VIO uncertainty"),
            message,
            hardware_id: String::new(),
            values,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(arguments: &[&str]) -> Result<Option<UncertaintyParams>, String> {
        let args = NodeArgs::parse(arguments.iter().copied()).expect("parses");
        UncertaintyParams::from_args(&args)
    }

    #[test]
    fn off_by_default_and_needs_a_bound() {
        assert_eq!(parse(&[]).expect("ok"), None);
        assert!(parse(&["--vio-uncertainty"]).is_err());
        let params = parse(&[
            "--ros-args",
            "-p",
            "vio_uncertainty:=true",
            "-p",
            "vio_uncertainty_max_velocity_stddev_m_s:=0.03",
        ])
        .expect("ok")
        .expect("on");
        assert_eq!(
            params,
            UncertaintyParams {
                max_velocity_stddev_m_s: 0.03,
                warmup_s: 2.0
            }
        );
    }

    #[test]
    fn errors_above_the_bound_once_started() {
        let mut monitor = UncertaintyMonitor::new(UncertaintyParams {
            max_velocity_stddev_m_s: 0.03,
            warmup_s: 2.0,
        });
        let s = |seconds: f64| (seconds * 1e9) as i64;
        assert_eq!(monitor.update(s(10.0), None), UncertaintyStatus::Starting);
        assert_eq!(
            monitor.update(s(11.0), Some(0.05)),
            UncertaintyStatus::Starting
        );
        assert_eq!(
            monitor.update(s(11.5), Some(0.01)),
            UncertaintyStatus::Within
        );
        assert_eq!(
            monitor.update(s(12.0), Some(0.05)),
            UncertaintyStatus::Uncertain
        );
        // Undetermined is no better than large.
        assert_eq!(monitor.update(s(12.1), None), UncertaintyStatus::Uncertain);
        assert_eq!(monitor.flagged_frames(), 2);
        let level = |status, value| {
            uncertainty_msg(
                Time::from_nanos(0),
                monitor.params(),
                status,
                value,
                2,
                "vio",
            )
            .status[0]
                .level
        };
        assert_eq!(
            level(UncertaintyStatus::Uncertain, None),
            DiagnosticStatus::ERROR
        );
        assert_eq!(
            level(UncertaintyStatus::Starting, Some(0.05)),
            DiagnosticStatus::WARN
        );
        assert_eq!(
            level(UncertaintyStatus::Within, Some(0.01)),
            DiagnosticStatus::OK
        );
        monitor.reset();
        assert_eq!(
            monitor.update(s(13.0), Some(0.05)),
            UncertaintyStatus::Starting
        );
    }
}
