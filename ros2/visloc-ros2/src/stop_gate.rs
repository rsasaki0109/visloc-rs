//! `visloc_stop_gate_node`'s logic: a velocity command gated by diagnostics.
//!
//! The gate sits between the navigation stack and the base. It reads the
//! statuses `visloc_vio_node` puts on `/diagnostics`, stops the robot on an
//! ERROR of a watched one ([`crate::vio_uncertainty`]) and slows it on a WARN
//! ([`crate::vio_degeneracy`]). It fails safe: until every watched status has
//! been OK, and whenever one goes silent (the node died, or the estimator is
//! being reset), the robot stands. After a stop it drives again once all of
//! them have been OK for a while; standing still in a poor view lets the
//! uncertainty shrink, and driving on into the same view would only raise it
//! again.
//!
//! Neither status sees a pose that drifts slowly: with a few features left the
//! images still hold the velocity, while the heading wanders off. With
//! `max_metres_since_fix` the gate also reads `visloc_map_localize_node`'s
//! diagnostics and stops the robot once it has come that far on odometry
//! alone, until the map is seen again.

use std::time::{Duration, Instant};

use crate::msgs::{DiagnosticArray, DiagnosticStatus, Twist};
use crate::params::NodeArgs;

/// The gate's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct StopGateParams {
    /// Status names to watch, matched at the end of the published name
    /// (`<node>: VIO uncertainty`).
    pub watch: Vec<String>,
    /// Speed factor while a watched status warns (0 to 1).
    pub warn_speed_factor: f64,
    /// Stop once an ERROR has lasted this long (s, in the diagnostics'
    /// stamps): the statuses can cross their bound for a frame or two in
    /// healthy driving.
    pub stop_after_s: f64,
    /// After a stop, how long every watched status must have been OK (s, in
    /// the diagnostics' stamps).
    pub resume_after_s: f64,
    /// A watched status older than this is a stop (s, arrival time).
    pub timeout_s: f64,
    /// Stop once the robot has driven this far since the last map fix (m; 0:
    /// the map localization is not read).
    pub max_metres_since_fix: f64,
}

/// The end of the map localization status's name.
const MAP_LOCALIZATION: &str = "map localization";

impl StopGateParams {
    pub fn from_args(args: &NodeArgs) -> Result<Self, String> {
        let params = Self {
            watch: args
                .string_or("watch", "VIO uncertainty,VIO degeneracy")
                .split(',')
                .map(|name| name.trim().to_owned())
                .filter(|name| !name.is_empty())
                .collect(),
            warn_speed_factor: args.parsed_or("warn_speed_factor", 0.5f64)?,
            stop_after_s: args.parsed_or("stop_after_s", 0.3f64)?,
            resume_after_s: args.parsed_or("resume_after_s", 1.0f64)?,
            timeout_s: args.parsed_or("timeout_s", 0.5f64)?,
            max_metres_since_fix: args.parsed_or("max_metres_since_fix", 0.0f64)?,
        };
        if params.watch.is_empty() {
            return Err("watch needs at least one status name".into());
        }
        if !(0.0..=1.0).contains(&params.warn_speed_factor) {
            return Err("warn_speed_factor must be between 0 and 1".into());
        }
        if !(params.stop_after_s >= 0.0 && params.stop_after_s.is_finite()) {
            return Err("stop_after_s must be at least 0".into());
        }
        if !(params.resume_after_s >= 0.0
            && params.timeout_s > 0.0
            && params.resume_after_s.is_finite()
            && params.timeout_s.is_finite())
        {
            return Err("resume_after_s must be at least 0 and timeout_s above 0".into());
        }
        if params.max_metres_since_fix.is_nan() || params.max_metres_since_fix < 0.0 {
            return Err("max_metres_since_fix must be at least 0".into());
        }
        Ok(params)
    }
}

/// What the gate does with a command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateState {
    /// Passes it on.
    Drive,
    /// Passes it on, slowed: this status warns.
    Slow(String),
    /// Zero: why.
    Stop(String),
}

#[derive(Clone, Debug)]
struct Watched {
    level: u8,
    received: Instant,
    /// Stamp since which it has been an ERROR.
    error_since_ns: Option<i64>,
}

/// The gate: feed it diagnostics, ask it for the state.
#[derive(Clone, Debug)]
pub struct StopGate {
    params: StopGateParams,
    watched: Vec<Option<Watched>>,
    /// The last map localization is near enough and in time; `None` when it
    /// is not read or has not been heard.
    map: Option<(bool, Instant)>,
    /// Why the robot stands, until it may drive again.
    stopped: Option<String>,
    /// Newest stamp, and since which stamp every status has been OK.
    stamp_ns: i64,
    ok_since_ns: Option<i64>,
}

impl StopGate {
    pub fn new(params: StopGateParams) -> Self {
        Self {
            watched: vec![None; params.watch.len()],
            params,
            map: None,
            stopped: Some("no diagnostics yet".into()),
            stamp_ns: i64::MIN,
            ok_since_ns: None,
        }
    }

    pub const fn params(&self) -> &StopGateParams {
        &self.params
    }

    /// The newest watched diagnostics' stamp.
    pub fn stamp_ns(&self) -> Option<i64> {
        (self.stamp_ns != i64::MIN).then_some(self.stamp_ns)
    }

    /// The statuses it needs that have never come or have gone silent.
    pub fn deaf_to(&self, now: Instant) -> Vec<String> {
        let timeout = Duration::from_secs_f64(self.params.timeout_s);
        let silent = |received: Option<Instant>, timeout| {
            received.is_none_or(|received| now.saturating_duration_since(received) > timeout)
        };
        let mut missing: Vec<String> = self
            .params
            .watch
            .iter()
            .zip(&self.watched)
            .filter(|(_, slot)| silent(slot.as_ref().map(|w| w.received), timeout))
            .map(|(name, _)| name.clone())
            .collect();
        if self.params.max_metres_since_fix > 0.0
            && silent(self.map.map(|(_, received)| received), 4 * timeout)
        {
            missing.push(MAP_LOCALIZATION.to_owned());
        }
        missing
    }

    pub fn on_diagnostics(&mut self, msg: &DiagnosticArray, now: Instant) {
        let stamp_ns = msg.header.stamp.to_nanos();
        let mut seen = false;
        for status in &msg.status {
            if self.params.max_metres_since_fix > 0.0 && status.name.ends_with(MAP_LOCALIZATION) {
                // No distance: there is no map pose at all.
                let metres = status
                    .values
                    .iter()
                    .find(|pair| pair.key == "metres_since_fix")
                    .and_then(|pair| pair.value.parse::<f64>().ok());
                let near = metres.is_some_and(|m| m <= self.params.max_metres_since_fix);
                self.map = Some((near, now));
                if !near {
                    self.ok_since_ns = None;
                    self.stopped = Some(metres.map_or_else(
                        || "no map pose".to_owned(),
                        |m| format!("{m:.2} m since the last map fix"),
                    ));
                }
            }
            for (name, slot) in self.params.watch.iter().zip(&mut self.watched) {
                if status.name.ends_with(name.as_str()) {
                    seen = true;
                    let error_since_ns = (status.level >= DiagnosticStatus::ERROR).then(|| {
                        slot.as_ref()
                            .and_then(|w| w.error_since_ns)
                            .map_or(stamp_ns, |since| since.min(stamp_ns))
                    });
                    *slot = Some(Watched {
                        level: status.level,
                        received: now,
                        error_since_ns,
                    });
                    if error_since_ns.is_some_and(|since| {
                        (stamp_ns - since) as f64 >= self.params.stop_after_s * 1e9
                    }) {
                        self.stopped = Some(status.message.clone());
                    }
                }
            }
        }
        if !seen {
            return;
        }
        // A clock that jumped back starts the wait again.
        if stamp_ns < self.stamp_ns {
            self.ok_since_ns = None;
        }
        self.stamp_ns = stamp_ns;
        let all_ok = self.watched.iter().all(|slot| {
            slot.as_ref()
                .is_some_and(|w| w.level == DiagnosticStatus::OK)
        });
        let map_ok =
            self.params.max_metres_since_fix <= 0.0 || self.map.is_some_and(|(near, _)| near);
        if all_ok && map_ok {
            self.ok_since_ns.get_or_insert(stamp_ns);
        } else {
            self.ok_since_ns = None;
        }
    }

    pub fn state(&mut self, now: Instant) -> GateState {
        let timeout = Duration::from_secs_f64(self.params.timeout_s);
        for (name, slot) in self.params.watch.iter().zip(&self.watched) {
            if slot
                .as_ref()
                .is_some_and(|w| now.saturating_duration_since(w.received) > timeout)
            {
                self.stopped = Some(format!("{name}: silent"));
                self.ok_since_ns = None;
            }
        }
        // The map localization runs on every few images, so it gets longer.
        if self
            .map
            .is_some_and(|(_, received)| now.saturating_duration_since(received) > 4 * timeout)
        {
            self.stopped = Some(format!("{MAP_LOCALIZATION}: silent"));
            self.ok_since_ns = None;
            self.map = self.map.map(|(_, received)| (false, received));
        }
        let held_ns = self.ok_since_ns.map(|since| self.stamp_ns - since);
        if held_ns.is_some_and(|held| held as f64 >= self.params.resume_after_s * 1e9) {
            self.stopped = None;
        }
        if let Some(reason) = &self.stopped {
            return GateState::Stop(reason.clone());
        }
        self.params
            .watch
            .iter()
            .zip(&self.watched)
            .find(|(_, slot)| {
                slot.as_ref()
                    .is_some_and(|w| w.level != DiagnosticStatus::OK)
            })
            .map_or(GateState::Drive, |(name, _)| GateState::Slow(name.clone()))
    }

    /// The command the base gets in `state`.
    pub fn command(&self, state: &GateState, command: &Twist) -> Twist {
        let factor = match state {
            GateState::Drive => return *command,
            GateState::Slow(_) => self.params.warn_speed_factor,
            GateState::Stop(_) => return Twist::default(),
        };
        // Both parts alike, so the robot keeps to its path.
        let mut slowed = *command;
        for part in [&mut slowed.linear, &mut slowed.angular] {
            part.x *= factor;
            part.y *= factor;
            part.z *= factor;
        }
        slowed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msgs::{Header, Time};

    const OK: u8 = DiagnosticStatus::OK;
    const WARN: u8 = DiagnosticStatus::WARN;
    const ERROR: u8 = DiagnosticStatus::ERROR;

    struct Rig {
        gate: StopGate,
        start: Instant,
    }

    impl Rig {
        fn new() -> Self {
            let args = NodeArgs::parse(std::iter::empty::<String>()).expect("parses");
            Self {
                gate: StopGate::new(StopGateParams::from_args(&args).expect("defaults")),
                start: Instant::now(),
            }
        }

        /// Both statuses at `t` seconds, one message each as the node does.
        fn at(&mut self, t: f64, uncertainty: u8, degeneracy: u8) -> GateState {
            let now = self.start + Duration::from_secs_f64(t);
            for (name, level) in [
                ("visloc_vio: VIO degeneracy", degeneracy),
                ("visloc_vio: VIO uncertainty", uncertainty),
                ("visloc_vio: VIO health", ERROR),
            ] {
                let msg = DiagnosticArray {
                    header: Header::new(Time::from_nanos((t * 1e9) as i64), ""),
                    status: vec![DiagnosticStatus {
                        level,
                        name: name.into(),
                        message: "stop".into(),
                        ..DiagnosticStatus::default()
                    }],
                };
                self.gate.on_diagnostics(&msg, now);
            }
            self.gate.state(now)
        }
    }

    fn stopped(state: &GateState) -> bool {
        matches!(state, GateState::Stop(_))
    }

    #[test]
    fn stands_until_everything_has_been_ok_for_a_while() {
        let mut rig = Rig::new();
        assert!(stopped(&rig.gate.state(rig.start)));
        assert!(stopped(&rig.at(0.0, WARN, OK)));
        assert!(stopped(&rig.at(0.4, OK, OK)));
        assert!(stopped(&rig.at(0.8, OK, OK)));
        assert!(stopped(&rig.at(1.2, OK, OK)));
        assert_eq!(rig.at(1.5, OK, OK), GateState::Drive);
    }

    #[test]
    fn slows_on_a_warning_stops_on_an_error_and_resumes_in_the_light() {
        let mut rig = Rig::new();
        for step in 0..5 {
            rig.at(f64::from(step) * 0.4, OK, OK);
        }
        assert_eq!(
            rig.at(2.0, OK, WARN),
            GateState::Slow("VIO degeneracy".into())
        );
        // An ERROR counts once it lasts; until then the robot is slowed.
        assert!(!stopped(&rig.at(2.1, ERROR, OK)));
        assert!(!stopped(&rig.at(2.2, OK, WARN)));
        assert!(!stopped(&rig.at(2.3, ERROR, WARN)));
        assert!(!stopped(&rig.at(2.5, ERROR, WARN)));
        assert!(stopped(&rig.at(2.6, ERROR, WARN)));
        // Standing still, the uncertainty is back, the view is not.
        assert!(stopped(&rig.at(2.8, OK, WARN)));
        assert!(stopped(&rig.at(3.2, OK, WARN)));
        assert!(stopped(&rig.at(3.6, OK, WARN)));
        assert!(stopped(&rig.at(4.0, OK, WARN)));
        assert!(stopped(&rig.at(4.4, OK, OK)));
        assert!(stopped(&rig.at(4.8, OK, OK)));
        assert!(stopped(&rig.at(5.2, OK, OK)));
        assert_eq!(rig.at(5.5, OK, OK), GateState::Drive);
    }

    #[test]
    fn silence_is_a_stop() {
        let mut rig = Rig::new();
        assert_eq!(rig.gate.deaf_to(rig.start).len(), 2);
        for step in 0..5 {
            rig.at(f64::from(step) * 0.4, OK, OK);
        }
        let heard = rig.start + Duration::from_secs_f64(1.8);
        assert!(rig.gate.deaf_to(heard).is_empty());
        let later = rig.start + Duration::from_secs_f64(2.2);
        assert_eq!(rig.gate.deaf_to(later).len(), 2);
        assert!(stopped(&rig.gate.state(later)));
        assert!(stopped(&rig.at(2.3, OK, OK)));
        rig.at(2.7, OK, OK);
        rig.at(3.1, OK, OK);
        assert_eq!(rig.at(3.4, OK, OK), GateState::Drive);
    }

    #[test]
    fn driving_too_far_without_the_map_is_a_stop() {
        let mut rig = Rig::new();
        rig.gate.params.max_metres_since_fix = 1.0;
        let map = |rig: &mut Rig, t: f64, metres: &str| {
            let msg = DiagnosticArray {
                header: Header::new(Time::from_nanos((t * 1e9) as i64), ""),
                status: vec![DiagnosticStatus {
                    name: "visloc_map_localize: map localization".into(),
                    values: vec![crate::msgs::KeyValue {
                        key: "metres_since_fix".into(),
                        value: metres.into(),
                    }],
                    ..DiagnosticStatus::default()
                }],
            };
            let now = rig.start + Duration::from_secs_f64(t);
            rig.gate.on_diagnostics(&msg, now);
        };
        // Never heard from the map: never drives.
        for step in 0..5 {
            assert!(stopped(&rig.at(f64::from(step) * 0.4, OK, OK)));
        }
        map(&mut rig, 1.7, "0.1");
        for step in 0..3 {
            assert!(stopped(&rig.at(1.8 + f64::from(step) * 0.4, OK, OK)));
        }
        assert_eq!(rig.at(2.9, OK, OK), GateState::Drive);
        map(&mut rig, 3.0, "0.9");
        assert_eq!(rig.at(3.0, OK, OK), GateState::Drive);
        map(&mut rig, 3.1, "1.1");
        assert!(stopped(&rig.at(3.1, OK, OK)));
        // Standing does not help, a fix does.
        assert!(stopped(&rig.at(3.5, OK, OK)));
        assert!(stopped(&rig.at(3.9, OK, OK)));
        assert!(stopped(&rig.at(4.3, OK, OK)));
        map(&mut rig, 4.4, "0.0");
        for step in 0..3 {
            assert!(stopped(&rig.at(4.5 + f64::from(step) * 0.4, OK, OK)));
        }
        assert_eq!(rig.at(5.6, OK, OK), GateState::Drive);
    }

    #[test]
    fn commands_are_passed_slowed_or_zeroed() {
        let rig = Rig::new();
        let mut command = Twist::default();
        command.linear.x = 0.3;
        command.angular.z = -0.4;
        assert_eq!(rig.gate.command(&GateState::Drive, &command), command);
        let slow = rig.gate.command(&GateState::Slow(String::new()), &command);
        assert!((slow.linear.x - 0.15).abs() < 1e-12 && (slow.angular.z + 0.2).abs() < 1e-12);
        assert_eq!(
            rig.gate.command(&GateState::Stop(String::new()), &command),
            Twist::default()
        );
    }
}
