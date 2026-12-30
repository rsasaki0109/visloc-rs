//! `visloc_stop_gate_node`: stops the robot while the VIO's pose is not to be
//! trusted.
//!
//! Put it between the navigation stack's velocity command and the base. It
//! acts on `visloc_vio_node`'s `vio_uncertainty` (ERROR: stop) and
//! `vio_degeneracy` (WARN: slow down), and optionally on how far the robot has
//! come since `visloc_map_localize_node`'s last fix; see [`visloc_ros2::stop_gate`] and
//! `docs/navigation.md`. It is not a certified safety device: keep the
//! robot's own bumpers, scanners and emergency stop.

use std::process;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ros2_client::Publisher;
use visloc_ros2::dds::{
    latched_qos, output_qos, publish_logged, sensor_qos, spawn_receiver, RetrySchedule, RosNode,
};
use visloc_ros2::msgs::{Bool, DiagnosticArray, Twist};
use visloc_ros2::params::NodeArgs;
use visloc_ros2::stop_gate::{GateState, StopGate, StopGateParams};

const USAGE: &str = "\
visloc_stop_gate_node -- stops the robot while the VIO's pose is not to be trusted

USAGE:
  visloc_stop_gate_node [options]

PARAMETERS (--name value  or  -p name:=value):
  watch              diagnostics to watch, by the end of their name, comma-separated:
                     ERROR stops the robot, WARN slows it; each must be published
                     (visloc_vio_node's vio_uncertainty and vio_degeneracy)
                                               [VIO uncertainty,VIO degeneracy]
  warn_speed_factor  speed factor on a WARN (1: no slowing, 0: stop)             [0.5]
  stop_after_s       stop once an ERROR has lasted this long (s, in the diagnostics'
                     stamps); until then the robot is slowed                     [0.3]
  resume_after_s     after a stop, drive again once all have been OK this long
                     (s, in the diagnostics' stamps)                               [1]
  timeout_s          stop when one has been silent this long (s, arrival time)   [0.5]
  max_metres_since_fix  also stop after this far without a map fix, until the next
                     one (m; visloc_map_localize_node must run; 0: off). A robot
                     that stops facing nothing the map knows stays there           [0]
  domain_id          DDS domain (default: $ROS_DOMAIN_ID or 0)
  node_name          node name                                       [visloc_stop_gate]

TOPICS (remap with --remap from=to or -r from:=to):
  in : cmd_vel (geometry_msgs/Twist, from the navigation stack),
       /diagnostics (diagnostic_msgs/DiagnosticArray)
  out: cmd_vel_gated (geometry_msgs/Twist, to the base),
       stopped (std_msgs/Bool, transient-local, on every change)
";

fn main() {
    if let Err(error) = run() {
        eprintln!("visloc_stop_gate_node: {error}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = NodeArgs::parse(std::env::args().skip(1))?;
    if args.help {
        print!("{USAGE}");
        return Ok(());
    }
    let params = StopGateParams::from_args(&args)?;
    let domain_id = args.domain_id()?;
    let node_name = args
        .node_name
        .clone()
        .unwrap_or_else(|| args.string_or("node_name", "visloc_stop_gate"));
    let namespace = args.namespace.clone().unwrap_or_else(|| "/".into());
    let cmd_topic = args.topic("cmd_vel");
    let diagnostics_topic = args.topic("/diagnostics");
    let gated_topic = args.topic("cmd_vel_gated");
    let stopped_topic = args.topic("stopped");
    args.finish()?;

    let gate = Arc::new(Mutex::new(StopGate::new(params.clone())));
    // The latest connection's publishers and the ones before it.
    let outputs: Outputs = Arc::default();
    let connect = || -> Result<RosNode, String> {
        let mut ros = RosNode::new(domain_id, &namespace, &node_name)?;
        let diagnostics_sub =
            ros.subscription::<DiagnosticArray>(&diagnostics_topic, sensor_qos(100))?;
        let cmd_sub = ros.subscription::<Twist>(&cmd_topic, sensor_qos(10))?;
        let output = Output {
            gated: ros.publisher(&gated_topic, output_qos(1))?,
            stopped: ros.publisher(&stopped_topic, latched_qos(1))?,
        };
        {
            let gate = Arc::clone(&gate);
            spawn_receiver("diagnostics-rx", diagnostics_sub, move |msg| {
                lock(&gate).on_diagnostics(&msg, Instant::now());
            })?;
        }
        {
            let gate = Arc::clone(&gate);
            let outputs = Arc::clone(&outputs);
            spawn_receiver("cmd-rx", cmd_sub, move |command: Twist| {
                // Published under the lock: a zero sent on a stop is never
                // followed by a command judged before it.
                let mut gate = lock(&gate);
                let state = gate.state(Instant::now());
                let command = gate.command(&state, &command);
                for output in lock(&outputs).iter() {
                    publish_logged(&output.gated, command, "cmd_vel_gated");
                }
            })?;
        }
        lock(&outputs).push(output);
        Ok(ros)
    };
    // Started together with the nodes it listens to, a RustDDS participant
    // sometimes never hears one of them, and a new reader in it does not
    // either; a new participant does. So the gate connects again while it is
    // deaf. The old connections stay, since what they do hear is still good:
    // messages that come twice do no harm.
    let mut connections = vec![connect()?];
    let mut retry = RetrySchedule::new(Instant::now());
    eprintln!(
        "visloc_stop_gate_node: {cmd_topic} -> {gated_topic} on {diagnostics_topic} ({})",
        params.watch.join(", ")
    );

    // The base holds its last command, so a stop is also sent when no new
    // one comes, and repeated while it lasts.
    let mut last: Option<GateState> = None;
    loop {
        let (state, stamp_ns, deaf) = {
            let mut gate = lock(&gate);
            let state = gate.state(Instant::now());
            if matches!(state, GateState::Stop(_)) {
                for output in lock(&outputs).iter() {
                    publish_logged(&output.gated, Twist::default(), "cmd_vel_gated");
                }
            }
            (state, gate.stamp_ns(), gate.deaf_to(Instant::now()))
        };
        let mut reconnected = false;
        if deaf.is_empty() {
            retry = RetrySchedule::new(Instant::now());
        } else if retry.due(Instant::now()) {
            eprintln!(
                "visloc_stop_gate_node: not hearing {}; connecting again",
                deaf.join(", ")
            );
            connections.push(connect()?);
            reconnected = true;
        }
        if last.as_ref() != Some(&state) || reconnected {
            let is_stop = |state: &GateState| matches!(state, GateState::Stop(_));
            let stopped = is_stop(&state);
            if reconnected || last.as_ref().is_none_or(|last| is_stop(last) != stopped) {
                for output in lock(&outputs).iter() {
                    publish_logged(&output.stopped, Bool { data: stopped }, "stopped");
                }
            }
            // An ERROR's message carries its current value: not a new state.
            let same_kind = last
                .as_ref()
                .is_some_and(|last| std::mem::discriminant(last) == std::mem::discriminant(&state));
            if !same_kind {
                eprintln!(
                    "visloc_stop_gate_node: at {:.2} s: {}",
                    stamp_ns.unwrap_or(0) as f64 * 1e-9,
                    match &state {
                        GateState::Drive => "driving".to_owned(),
                        GateState::Slow(name) => format!("slowed ({name} warns)"),
                        GateState::Stop(reason) => format!("stopped ({reason})"),
                    }
                );
            }
            last = Some(state);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

struct Output {
    gated: Publisher<Twist>,
    stopped: Publisher<Bool>,
}

type Outputs = Arc<Mutex<Vec<Output>>>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}
