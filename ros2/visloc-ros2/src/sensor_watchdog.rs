//! `visloc_vio_node`'s sensor watchdog: dropouts, timestamp jumps and silent
//! streams on its camera and IMU inputs, reported on `/diagnostics`.
//!
//! The estimator copes with none of these by itself: a camera gap leaves the
//! IMU to integrate alone, an IMU gap breaks the preintegration between two
//! frames, a stamp that jumps (a driver re-syncing its clock) or runs
//! backwards is dropped as out of order, and a stream that stops leaves the
//! frontend waiting. Each stream is checked on its own header stamps:
//!
//! - **gap**: the stamp advanced by more than `max_gap_periods` times the
//!   stream's own nominal period (the median of its recent intervals), so at
//!   least one message is missing. The arrival times advanced with it.
//! - **jump**: the stamp advanced by more than `max_jump_s` beyond what the
//!   arrival times did: the clock jumped while messages kept coming.
//! - **backwards**: the stamp did not advance.
//! - **silent**: nothing has arrived for `timeout_s` (arrival time); a
//!   stream never heard from is silent once another stream has been
//!   arriving for `timeout_s` (a topic remapped wrong), and until any stream
//!   arrives the diagnostics are STALE rather than an error.
//!
//! Across streams, a camera stamp more than `max_skew_s` away from the newest
//! IMU stamp (while the IMU is not silent) is a **skew**: two drivers on
//! different clocks. The frontend pairs nothing across such a skew, so the
//! VIO stops; a skew, like a silent stream, holds the diagnostics at ERROR
//! until it clears, and is logged once when it starts and once when it ends. Arrival times are the node's own clock, passed in, so
//! the checks run the same under a replay at any rate.

use std::collections::VecDeque;
use std::fmt;

use crate::msgs::{DiagnosticArray, DiagnosticStatus, Header, KeyValue, Time};
use crate::params::NodeArgs;

/// Bounds of the watchdog's checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorWatchdogParams {
    /// A gap is an interval above this many nominal periods.
    pub max_gap_periods: f64,
    /// A jump is a stamp advance this much (s) beyond the arrival advance.
    pub max_jump_s: f64,
    /// A stream is silent after this long (s) without a message.
    pub timeout_s: f64,
    /// Largest camera-to-IMU stamp difference (s).
    pub max_skew_s: f64,
    /// Diagnostics stay WARN for this long (s) after an event.
    pub hold_s: f64,
}

impl Default for SensorWatchdogParams {
    fn default() -> Self {
        Self {
            max_gap_periods: 2.5,
            max_jump_s: 1.0,
            timeout_s: 1.0,
            max_skew_s: 0.5,
            hold_s: 5.0,
        }
    }
}

impl SensorWatchdogParams {
    /// Reads every `sensor_watchdog*` parameter (so unknown ones still
    /// fail); `None` unless `sensor_watchdog` is on.
    pub fn from_args(args: &NodeArgs) -> Result<Option<Self>, String> {
        let defaults = Self::default();
        let enabled = args.flag("sensor_watchdog", false)?;
        let params = Self {
            max_gap_periods: args
                .parsed_or("sensor_watchdog_max_gap_periods", defaults.max_gap_periods)?,
            max_jump_s: args.parsed_or("sensor_watchdog_max_jump_s", defaults.max_jump_s)?,
            timeout_s: args.parsed_or("sensor_watchdog_timeout_s", defaults.timeout_s)?,
            max_skew_s: args.parsed_or("sensor_watchdog_max_skew_s", defaults.max_skew_s)?,
            hold_s: args.parsed_or("sensor_watchdog_hold_s", defaults.hold_s)?,
        };
        if !enabled {
            return Ok(None);
        }
        let positive = [params.max_jump_s, params.timeout_s, params.max_skew_s]
            .iter()
            .all(|value| value.is_finite() && *value > 0.0);
        let valid = params.max_gap_periods.is_finite()
            && params.max_gap_periods > 1.0
            && positive
            && params.hold_s.is_finite()
            && params.hold_s >= 0.0;
        if !valid {
            return Err(
                "sensor_watchdog needs sensor_watchdog_max_gap_periods above 1, \
                 positive sensor_watchdog_max_jump_s, _timeout_s and _max_skew_s, and a \
                 non-negative sensor_watchdog_hold_s"
                    .into(),
            );
        }
        Ok(Some(params))
    }
}

/// What the watchdog saw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SensorEventKind {
    /// Stamp interval (s) above the bound, with the nominal period (s).
    Gap { interval_s: f64, period_s: f64 },
    /// Stamp advance (s) against the arrival advance (s).
    Jump { stamp_s: f64, arrival_s: f64 },
    /// Stamp step (s, not positive).
    Backwards { step_s: f64 },
    /// Arrival time (s) since the last message.
    Silent { for_s: f64 },
    /// Camera stamp minus the newest IMU stamp (s), on entering a skew.
    Skew { skew_s: f64 },
    /// The camera stamp back within `max_skew_s` of the IMU's.
    SkewCleared { skew_s: f64 },
    /// Messages again after a silence.
    Resumed,
}

/// One event on one stream, at its header stamp (the last one for
/// `Silent`).
#[derive(Clone, Debug, PartialEq)]
pub struct SensorEvent {
    pub stream: String,
    pub stamp_ns: i64,
    pub kind: SensorEventKind,
}

impl fmt::Display for SensorEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = self.stamp_ns as f64 * 1e-9;
        match self.kind {
            SensorEventKind::Gap {
                interval_s,
                period_s,
            } => write!(
                f,
                "{} gap of {interval_s:.3} s ({:.1} periods of {period_s:.4} s) ending at {at:.3} s",
                self.stream,
                interval_s / period_s
            ),
            SensorEventKind::Jump { stamp_s, arrival_s } => write!(
                f,
                "{} stamp jumped by {stamp_s:.3} s in {arrival_s:.3} s of arrivals, to {at:.3} s",
                self.stream
            ),
            SensorEventKind::Backwards { step_s } => write!(
                f,
                "{} stamp went back by {:.6} s, to {at:.3} s",
                self.stream, -step_s
            ),
            SensorEventKind::Silent { for_s } if self.stamp_ns == 0 => write!(
                f,
                "{} silent: nothing in the {for_s:.1} s since the other streams started",
                self.stream
            ),
            SensorEventKind::Silent { for_s } => write!(
                f,
                "{} silent for {for_s:.1} s after {at:.3} s",
                self.stream
            ),
            SensorEventKind::Skew { skew_s } => write!(
                f,
                "{} stamp {skew_s:+.3} s from the newest IMU stamp, at {at:.3} s",
                self.stream
            ),
            SensorEventKind::SkewCleared { skew_s } => write!(
                f,
                "{} stamp back within bounds of the IMU's ({skew_s:+.3} s), at {at:.3} s",
                self.stream
            ),
            SensorEventKind::Resumed => write!(f, "{} resumed at {at:.3} s", self.stream),
        }
    }
}

/// Intervals kept for a stream's nominal period.
const PERIOD_SAMPLES: usize = 64;
/// Intervals needed before gaps are judged.
const MIN_PERIOD_SAMPLES: usize = 8;

#[derive(Clone, Debug, Default)]
struct Stream {
    name: String,
    last: Option<(i64, i64)>,
    intervals: VecDeque<i64>,
    silent: bool,
    messages: u64,
    gaps: u64,
    jumps: u64,
    backwards: u64,
    skews: u64,
    skewed: bool,
    silences: u64,
    largest_gap_s: f64,
}

impl Stream {
    fn period_ns(&self) -> Option<i64> {
        if self.intervals.len() < MIN_PERIOD_SAMPLES {
            return None;
        }
        let mut sorted: Vec<i64> = self.intervals.iter().copied().collect();
        sorted.sort_unstable();
        Some(sorted[sorted.len() / 2])
    }
}

/// Identifies a stream given to [`SensorWatchdog::new`].
pub type StreamId = usize;

/// The checks themselves; arrival times are in ns on any monotonic clock.
#[derive(Clone, Debug)]
pub struct SensorWatchdog {
    params: SensorWatchdogParams,
    streams: Vec<Stream>,
    imu: StreamId,
    events: Vec<SensorEvent>,
    last_event_arrival_ns: Option<i64>,
    first_arrival_ns: Option<i64>,
}

impl SensorWatchdog {
    /// Watches `streams` (by name); `imu` indexes the IMU among them, the
    /// others are cameras checked for skew against it.
    pub fn new(params: SensorWatchdogParams, streams: &[&str], imu: StreamId) -> Self {
        Self {
            params,
            streams: streams
                .iter()
                .map(|name| Stream {
                    name: (*name).to_owned(),
                    ..Stream::default()
                })
                .collect(),
            imu,
            events: Vec::new(),
            last_event_arrival_ns: None,
            first_arrival_ns: None,
        }
    }

    pub fn params(&self) -> &SensorWatchdogParams {
        &self.params
    }

    fn push(&mut self, arrival_ns: i64, event: SensorEvent) {
        self.last_event_arrival_ns = Some(arrival_ns);
        self.events.push(event);
    }

    /// A message on `stream` with header stamp `stamp_ns`, arriving at
    /// `arrival_ns`.
    pub fn observe(&mut self, stream: StreamId, stamp_ns: i64, arrival_ns: i64) {
        let params = self.params;
        let mut events = Vec::new();
        self.first_arrival_ns.get_or_insert(arrival_ns);
        let state = &mut self.streams[stream];
        state.messages += 1;
        let name = state.name.clone();
        if state.silent {
            state.silent = false;
            events.push(SensorEventKind::Resumed);
        }
        match state.last {
            None => state.last = Some((stamp_ns, arrival_ns)),
            Some((last_stamp, last_arrival)) => {
                let step = stamp_ns - last_stamp;
                if step <= 0 {
                    // Keep the newest stamp: the next message is judged
                    // against the stream's progress, not the stray one.
                    state.backwards += 1;
                    events.push(SensorEventKind::Backwards {
                        step_s: step as f64 * 1e-9,
                    });
                } else {
                    let stamp_s = step as f64 * 1e-9;
                    let arrival_s = (arrival_ns - last_arrival) as f64 * 1e-9;
                    if stamp_s - arrival_s > params.max_jump_s {
                        state.jumps += 1;
                        events.push(SensorEventKind::Jump { stamp_s, arrival_s });
                    } else {
                        let period = state.period_ns();
                        match period {
                            Some(period)
                                if step as f64 > params.max_gap_periods * period as f64 =>
                            {
                                state.gaps += 1;
                                state.largest_gap_s = state.largest_gap_s.max(stamp_s);
                                events.push(SensorEventKind::Gap {
                                    interval_s: stamp_s,
                                    period_s: period as f64 * 1e-9,
                                });
                            }
                            _ => {
                                // Only regular intervals feed the nominal
                                // period.
                                if state.intervals.len() == PERIOD_SAMPLES {
                                    state.intervals.pop_front();
                                }
                                state.intervals.push_back(step);
                            }
                        }
                    }
                    state.last = Some((stamp_ns, arrival_ns));
                }
            }
        }
        if stream != self.imu {
            let imu = &self.streams[self.imu];
            if let (Some((imu_stamp, _)), false) = (imu.last, imu.silent) {
                let skew_s = (stamp_ns - imu_stamp) as f64 * 1e-9;
                let state = &mut self.streams[stream];
                if skew_s.abs() > params.max_skew_s {
                    if !state.skewed {
                        state.skewed = true;
                        state.skews += 1;
                        events.push(SensorEventKind::Skew { skew_s });
                    }
                } else if state.skewed {
                    state.skewed = false;
                    events.push(SensorEventKind::SkewCleared { skew_s });
                }
            }
        }
        for kind in events {
            self.push(
                arrival_ns,
                SensorEvent {
                    stream: name.clone(),
                    stamp_ns,
                    kind,
                },
            );
        }
    }

    /// Checks for silent streams at `now_ns`.
    pub fn poll(&mut self, now_ns: i64) {
        let timeout_ns = (self.params.timeout_s * 1e9) as i64;
        let Some(first_arrival_ns) = self.first_arrival_ns else {
            return;
        };
        let mut events = Vec::new();
        for state in &mut self.streams {
            if state.silent {
                continue;
            }
            let (stamp_ns, since_ns) = match state.last {
                Some((stamp, arrival)) => (stamp, arrival),
                // Never heard from: silent once another stream has been
                // arriving as long.
                None => (0, first_arrival_ns),
            };
            if now_ns - since_ns > timeout_ns {
                state.silent = true;
                state.silences += 1;
                events.push(SensorEvent {
                    stream: state.name.clone(),
                    stamp_ns,
                    kind: SensorEventKind::Silent {
                        for_s: (now_ns - since_ns) as f64 * 1e-9,
                    },
                });
            }
        }
        for event in events {
            self.push(now_ns, event);
        }
    }

    /// Events since the last call.
    pub fn take_events(&mut self) -> Vec<SensorEvent> {
        std::mem::take(&mut self.events)
    }

    /// `/diagnostics` at `now_ns`: ERROR while a stream is silent, WARN
    /// within `hold_s` of an event, OK otherwise; per-stream counts as
    /// values. Stamped with the newest header stamp seen.
    pub fn diagnostics(&self, now_ns: i64, node_name: &str) -> DiagnosticArray {
        let names = |pick: fn(&Stream) -> bool| {
            self.streams
                .iter()
                .filter(|s| pick(s))
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>()
        };
        let silent = names(|s| s.silent);
        let skewed = names(|s| s.skewed);
        let recent = self
            .last_event_arrival_ns
            .is_some_and(|at| (now_ns - at) as f64 * 1e-9 <= self.params.hold_s);
        let (level, message) = if self.first_arrival_ns.is_none() {
            (
                DiagnosticStatus::STALE,
                "sensor watchdog: waiting for the first message".to_owned(),
            )
        } else if !silent.is_empty() || !skewed.is_empty() {
            let mut parts = Vec::new();
            if !silent.is_empty() {
                parts.push(format!("silent {}", silent.join(", ")));
            }
            if !skewed.is_empty() {
                parts.push(format!("off the IMU clock {}", skewed.join(", ")));
            }
            (
                DiagnosticStatus::ERROR,
                format!("sensor watchdog: {}", parts.join("; ")),
            )
        } else if recent {
            (
                DiagnosticStatus::WARN,
                format!(
                    "sensor watchdog: gaps, jumps or skew in the last {} s",
                    self.params.hold_s
                ),
            )
        } else {
            (
                DiagnosticStatus::OK,
                "sensor watchdog: streams regular".to_owned(),
            )
        };
        let mut values = Vec::new();
        for s in &self.streams {
            let value = |key: &str, value: String| KeyValue {
                key: format!("{}_{key}", s.name),
                value,
            };
            values.push(value("messages", s.messages.to_string()));
            values.push(value(
                "period_s",
                s.period_ns()
                    .map_or_else(String::new, |p| format!("{:.5}", p as f64 * 1e-9)),
            ));
            values.push(value("gaps", s.gaps.to_string()));
            values.push(value("largest_gap_s", format!("{:.3}", s.largest_gap_s)));
            values.push(value("jumps", s.jumps.to_string()));
            values.push(value("backwards", s.backwards.to_string()));
            values.push(value("silences", s.silences.to_string()));
            values.push(value("silent", s.silent.to_string()));
            if !std::ptr::eq(s, &self.streams[self.imu]) {
                values.push(value("skews", s.skews.to_string()));
                values.push(value("skewed", s.skewed.to_string()));
            }
        }
        let stamp_ns = self
            .streams
            .iter()
            .filter_map(|s| s.last.map(|(stamp, _)| stamp))
            .max()
            .unwrap_or(0);
        DiagnosticArray {
            header: Header::new(Time::from_nanos(stamp_ns), ""),
            status: vec![DiagnosticStatus {
                level,
                name: format!("{node_name}: sensor watchdog"),
                message,
                hardware_id: String::new(),
                values,
            }],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;

    fn watchdog() -> SensorWatchdog {
        SensorWatchdog::new(SensorWatchdogParams::default(), &["cam0", "imu"], 1)
    }

    #[test]
    fn nothing_before_the_first_message() {
        let mut w = watchdog();
        w.poll(10_000 * MS);
        assert!(w.take_events().is_empty());
        assert_eq!(
            w.diagnostics(10_000 * MS, "n").status[0].level,
            DiagnosticStatus::STALE
        );
    }

    /// Feeds `count` messages every `period_ms`, stamps offset by
    /// `stamp_offset_ms` from arrivals.
    fn feed(w: &mut SensorWatchdog, stream: StreamId, from_ms: i64, count: i64, period_ms: i64) {
        for i in 0..count {
            let t = (from_ms + i * period_ms) * MS;
            w.observe(stream, t, t);
        }
    }

    fn kinds(w: &mut SensorWatchdog) -> Vec<SensorEventKind> {
        w.take_events().into_iter().map(|e| e.kind).collect()
    }

    #[test]
    fn regular_streams_raise_nothing() {
        let mut w = watchdog();
        for i in 0..400 {
            let t = i * 5 * MS;
            w.observe(1, t, t);
            if i % 10 == 0 {
                w.observe(0, t, t + MS);
            }
        }
        w.poll(2000 * MS);
        assert!(w.take_events().is_empty());
        let diag = w.diagnostics(2000 * MS, "n");
        assert_eq!(diag.status[0].level, DiagnosticStatus::OK);
        let period = diag.status[0]
            .values
            .iter()
            .find(|kv| kv.key == "imu_period_s")
            .expect("period");
        assert_eq!(period.value, "0.00500");
    }

    #[test]
    fn a_dropout_is_a_gap_and_a_clock_step_is_a_jump() {
        let mut w = watchdog();
        feed(&mut w, 1, 0, 20, 5);
        // One message missing: 2 periods, within 2.5.
        feed(&mut w, 1, 105, 10, 5);
        assert!(kinds(&mut w).is_empty());
        // Three missing: 4 periods.
        feed(&mut w, 1, 170, 10, 5);
        match kinds(&mut w)[..] {
            [SensorEventKind::Gap {
                interval_s,
                period_s,
            }] => {
                assert!((interval_s - 0.020).abs() < 1e-9);
                assert!((period_s - 0.005).abs() < 1e-9);
            }
            ref other => panic!("{other:?}"),
        }
        // Stamps 2 s ahead of arrivals: a jump, not a gap.
        let arrival = 225 * MS;
        w.observe(1, 2225 * MS, arrival);
        assert!(matches!(kinds(&mut w)[..], [SensorEventKind::Jump { .. }]));
        // Then back: backwards, and the next regular stamp is fine.
        w.observe(1, 2225 * MS, arrival + 5 * MS);
        assert!(matches!(
            kinds(&mut w)[..],
            [SensorEventKind::Backwards { .. }]
        ));
        w.observe(1, 2230 * MS, arrival + 10 * MS);
        assert!(kinds(&mut w).is_empty());
        let diag = w.diagnostics(arrival + 10 * MS, "n");
        assert_eq!(diag.status[0].level, DiagnosticStatus::WARN);
        // WARN is held for hold_s, then OK.
        let diag = w.diagnostics(arrival + 6000 * MS, "n");
        assert_eq!(diag.status[0].level, DiagnosticStatus::OK);
    }

    #[test]
    fn silence_skew_and_resumption() {
        let mut w = watchdog();
        feed(&mut w, 1, 0, 100, 5);
        feed(&mut w, 0, 0, 10, 50);
        w.poll(1000 * MS);
        assert!(w.take_events().is_empty());
        // The IMU stops at 495 ms; the camera keeps going.
        feed(&mut w, 0, 500, 30, 50);
        w.poll(1600 * MS);
        let events = w.take_events();
        // Before the IMU counted as silent, the camera ran 0.5 s past it:
        // one skew event, however many frames.
        assert!(events
            .iter()
            .any(|e| e.stream == "imu" && matches!(e.kind, SensorEventKind::Silent { .. })));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e.kind, SensorEventKind::Skew { .. }))
                .count(),
            1
        );
        assert_eq!(
            w.diagnostics(1600 * MS, "n").status[0].level,
            DiagnosticStatus::ERROR
        );
        feed(&mut w, 0, 2000, 5, 50);
        assert!(w.take_events().is_empty());
        // IMU back, but 1 s behind the cameras: resumed, still skewed.
        feed(&mut w, 1, 1250, 4, 5);
        w.observe(0, 2250 * MS, 2250 * MS);
        let events = w.take_events();
        assert!(events
            .iter()
            .any(|e| e.stream == "imu" && e.kind == SensorEventKind::Resumed));
        assert!(events.iter().all(|e| e.stream == "imu"));
        assert_eq!(
            w.diagnostics(2250 * MS, "n").status[0].level,
            DiagnosticStatus::ERROR
        );
        // Still skewed: no new event.
        w.observe(0, 2300 * MS, 2300 * MS);
        assert!(w.take_events().is_empty());
        // The IMU catches up: cleared, once.
        w.observe(1, 2300 * MS, 2300 * MS);
        w.observe(0, 2350 * MS, 2350 * MS);
        let events: Vec<_> = w
            .take_events()
            .into_iter()
            .filter(|e| e.stream == "cam0")
            .collect();
        assert!(matches!(
            events[..],
            [SensorEvent {
                kind: SensorEventKind::SkewCleared { .. },
                ..
            }]
        ));
        assert_eq!(
            w.diagnostics(2350 * MS, "n").status[0].level,
            DiagnosticStatus::WARN
        );
        w.observe(1, 2305 * MS, 2305 * MS);
        w.observe(0, 2400 * MS, 2400 * MS);
        assert!(w.take_events().is_empty());
    }

    #[test]
    fn a_stream_never_heard_from_goes_silent() {
        let mut w = watchdog();
        feed(&mut w, 1, 5000, 300, 5);
        w.poll(5900 * MS);
        assert!(w.take_events().is_empty());
        w.poll(6500 * MS);
        let events = w.take_events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].stream, "cam0");
        assert!(events[0].to_string().contains("silent"));
    }

    #[test]
    fn off_by_default_and_checks_bounds() {
        let parse = |arguments: &[&str]| {
            let args = NodeArgs::parse(arguments.iter().copied()).expect("parses");
            SensorWatchdogParams::from_args(&args)
        };
        assert_eq!(parse(&[]).expect("ok"), None);
        assert_eq!(
            parse(&["--sensor-watchdog"]).expect("ok"),
            Some(SensorWatchdogParams::default())
        );
        assert!(parse(&[
            "--sensor-watchdog",
            "--sensor-watchdog-max-gap-periods",
            "1"
        ])
        .is_err());
        assert!(parse(&["--sensor-watchdog", "--sensor-watchdog-timeout-s", "0"]).is_err());
        let params = parse(&[
            "--ros-args",
            "-p",
            "sensor_watchdog:=true",
            "-p",
            "sensor_watchdog_max_skew_s:=0.1",
        ])
        .expect("ok")
        .expect("on");
        assert_eq!(params.max_skew_s, 0.1);
    }
}
