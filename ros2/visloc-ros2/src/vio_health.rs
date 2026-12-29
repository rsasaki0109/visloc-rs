//! `visloc_vio_node`'s VIO health monitor: parameters and diagnostics.
//!
//! The monitor itself is [`visloc_localization::VioHealthMonitor`]: rolling
//! medians of the rotation correction the window optimization applies to the
//! IMU prediction (a camera-IMU clock offset raises it) and of the
//! accelerometer bias (a wrong camera-IMU rotation raises it). The node runs a
//! slow check for subtle faults and, optionally, a fast one for gross faults,
//! reports both on `/diagnostics`, and logs when a check starts or stops
//! flagging. The bounds belong to the platform: set them from healthy runs
//! (docs/localization_integrity.md, `scripts/evaluate_vio_health.py`).

use visloc_localization::{VioHealthCheck, VioHealthFault, VioHealthStatus};

use crate::msgs::{DiagnosticArray, DiagnosticStatus, Header, KeyValue, Time};
use crate::params::NodeArgs;

/// The checks `vio_health` turns on, in order: slow, then fast (if any of
/// its bounds is set).
#[derive(Clone, Debug, PartialEq)]
pub struct VioHealthParams {
    pub checks: Vec<VioHealthCheck>,
}

impl VioHealthParams {
    /// Reads every `vio_health*` parameter (so unknown ones still fail);
    /// `None` unless `vio_health` is on.
    pub fn from_args(args: &NodeArgs) -> Result<Option<Self>, String> {
        let enabled = args.flag("vio_health", false)?;
        let slow = VioHealthCheck {
            window_s: args.parsed_or("vio_health_window_s", 30.0f64)?,
            warmup_s: args.parsed_or("vio_health_warmup_s", 30.0f64)?,
            max_rotation_correction_deg: args
                .parsed_or("vio_health_max_rotation_correction_deg", 0.0f64)?,
            max_accel_bias_m_s2: args.parsed_or("vio_health_max_accel_bias", 0.0f64)?,
        };
        let fast = VioHealthCheck {
            window_s: args.parsed_or("vio_health_fast_window_s", 5.0f64)?,
            warmup_s: args.parsed_or("vio_health_fast_warmup_s", 10.0f64)?,
            max_rotation_correction_deg: args
                .parsed_or("vio_health_fast_max_rotation_correction_deg", 0.0f64)?,
            max_accel_bias_m_s2: args.parsed_or("vio_health_fast_max_accel_bias", 0.0f64)?,
        };
        if !enabled {
            return Ok(None);
        }
        if !slow.is_valid() {
            return Err(
                "vio_health needs a positive vio_health_window_s, a non-negative \
                 vio_health_warmup_s, and vio_health_max_rotation_correction_deg or \
                 vio_health_max_accel_bias above 0 (the platform's bounds; see \
                 docs/localization_integrity.md)"
                    .into(),
            );
        }
        let mut checks = vec![slow];
        let fast_bounds = fast.max_rotation_correction_deg > 0.0 || fast.max_accel_bias_m_s2 > 0.0;
        if fast_bounds {
            if !fast.is_valid() {
                return Err("vio_health_fast_window_s must be positive and \
                     vio_health_fast_warmup_s non-negative"
                    .into());
            }
            checks.push(fast);
        }
        Ok(Some(Self { checks }))
    }
}

/// Name of the check at `index` (`slow`, `fast`).
pub fn check_name(index: usize) -> &'static str {
    if index == 0 {
        "slow"
    } else {
        "fast"
    }
}

/// `/diagnostics` for one frame: WARN while any check flags, naming the
/// likely cause, OK otherwise; each check's medians and bounds as values.
pub fn vio_health_msg(
    stamp: Time,
    checks: &[VioHealthCheck],
    statuses: &[VioHealthStatus],
    flagged_frames: &[u64],
    node_name: &str,
) -> DiagnosticArray {
    let mut faults: Vec<VioHealthFault> = Vec::new();
    for status in statuses {
        for fault in &status.faults {
            if !faults.contains(fault) {
                faults.push(*fault);
            }
        }
    }
    let (level, message) = if faults.is_empty() {
        let warming = statuses
            .iter()
            .any(|status| status.rotation_correction_deg.is_none());
        (
            DiagnosticStatus::OK,
            if warming {
                "VIO health: collecting the first window".to_owned()
            } else {
                "VIO health: within bounds".to_owned()
            },
        )
    } else {
        (
            DiagnosticStatus::WARN,
            format!(
                "VIO health: {}",
                faults
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
        )
    };
    let format = |value: Option<f64>, digits: usize| {
        value.map_or_else(String::new, |v| format!("{v:.digits$}"))
    };
    let mut values = Vec::new();
    for (index, (check, status)) in checks.iter().zip(statuses).enumerate() {
        let name = check_name(index);
        let value = |key: &str, value: String| KeyValue {
            key: format!("{name}_{key}"),
            value,
        };
        values.push(value("window_s", format!("{}", check.window_s)));
        values.push(value(
            "rotation_correction_deg",
            format(status.rotation_correction_deg, 5),
        ));
        values.push(value(
            "max_rotation_correction_deg",
            format!("{}", check.max_rotation_correction_deg),
        ));
        values.push(value("accel_bias_m_s2", format(status.accel_bias_m_s2, 4)));
        values.push(value(
            "max_accel_bias_m_s2",
            format!("{}", check.max_accel_bias_m_s2),
        ));
        values.push(value("flagged", (!status.faults.is_empty()).to_string()));
        values.push(value(
            "flagged_frames",
            flagged_frames.get(index).copied().unwrap_or(0).to_string(),
        ));
    }
    DiagnosticArray {
        header: Header::new(stamp, ""),
        status: vec![DiagnosticStatus {
            level,
            name: format!("{node_name}: VIO health"),
            message,
            hardware_id: String::new(),
            values,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use visloc_localization::VioHealthMonitor;

    fn parse(arguments: &[&str]) -> Result<Option<VioHealthParams>, String> {
        let args = NodeArgs::parse(arguments.iter().copied()).expect("parses");
        VioHealthParams::from_args(&args)
    }

    #[test]
    fn off_by_default_and_needs_the_platforms_bounds() {
        assert_eq!(parse(&[]).expect("ok"), None);
        // Bounds alone do not turn it on.
        assert_eq!(
            parse(&["--vio-health-max-accel-bias", "0.06"]).expect("ok"),
            None
        );
        assert!(parse(&["--vio-health"]).is_err());
        assert!(parse(&[
            "--vio-health",
            "--vio-health-max-accel-bias",
            "0.06",
            "--vio-health-window-s",
            "0"
        ])
        .is_err());
        let params = parse(&[
            "--ros-args",
            "-p",
            "vio_health:=true",
            "-p",
            "vio_health_max_rotation_correction_deg:=0.0225",
            "-p",
            "vio_health_max_accel_bias:=0.061",
        ])
        .expect("ok")
        .expect("on");
        assert_eq!(
            params.checks,
            vec![VioHealthCheck {
                window_s: 30.0,
                warmup_s: 30.0,
                max_rotation_correction_deg: 0.0225,
                max_accel_bias_m_s2: 0.061,
            }]
        );
        let params = parse(&[
            "--vio-health",
            "--vio-health-max-accel-bias",
            "0.061",
            "--vio-health-fast-max-rotation-correction-deg",
            "0.059",
        ])
        .expect("ok")
        .expect("on");
        assert_eq!(params.checks.len(), 2);
        assert_eq!(params.checks[1].window_s, 5.0);
        assert_eq!(params.checks[1].warmup_s, 10.0);
        assert_eq!(params.checks[1].max_rotation_correction_deg, 0.059);
        assert!(parse(&[
            "--vio-health",
            "--vio-health-max-accel-bias",
            "0.061",
            "--vio-health-fast-max-accel-bias",
            "0.14",
            "--vio-health-fast-window-s",
            "-1"
        ])
        .is_err());
    }

    #[test]
    fn diagnostics_warn_with_the_cause_while_a_check_flags() {
        let checks = vec![VioHealthCheck {
            window_s: 1.0,
            warmup_s: 0.0,
            max_rotation_correction_deg: 0.03,
            max_accel_bias_m_s2: 0.06,
        }];
        let mut monitor = VioHealthMonitor::new(checks.clone()).expect("valid");
        let mut last = None;
        for i in 0..=20 {
            last = Some(monitor.update(i * 50_000_000, 0.01, 0.03));
        }
        let msg = vio_health_msg(
            Time::from_nanos(1),
            &checks,
            &last.take().expect("updated"),
            monitor.flagged_frames(),
            "visloc_vio",
        );
        let status = &msg.status[0];
        assert_eq!(status.level, DiagnosticStatus::OK);
        assert_eq!(status.name, "visloc_vio: VIO health");
        let value = |key: &str| {
            status
                .values
                .iter()
                .find(|v| v.key == key)
                .map(|v| v.value.clone())
        };
        assert_eq!(
            value("slow_rotation_correction_deg").as_deref(),
            Some("0.01000")
        );
        assert_eq!(value("slow_flagged").as_deref(), Some("false"));

        for i in 21..=60 {
            last = Some(monitor.update(i * 50_000_000, 0.01, 0.2));
        }
        let msg = vio_health_msg(
            Time::from_nanos(2),
            &checks,
            &last.expect("updated"),
            monitor.flagged_frames(),
            "visloc_vio",
        );
        let status = &msg.status[0];
        assert_eq!(status.level, DiagnosticStatus::WARN);
        assert!(
            status.message.contains("accelerometer bias"),
            "{}",
            status.message
        );
        assert!(status.message.contains("extrinsic"), "{}", status.message);
    }
}
