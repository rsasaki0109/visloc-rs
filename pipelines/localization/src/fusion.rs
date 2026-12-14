//! Fusing several odometries with map fixes in a sliding-window pose graph.
//!
//! [`OdomCorrection`](crate::OdomCorrection) keeps one rigid transform from
//! one odometry's frame to the map, the mean over the last few seconds of
//! fixes. [`MapFusion`] instead estimates the body's map pose at a chain of
//! nodes (one at each fix, and one every [`MapFusionConfig::node_interval_s`]
//! between fixes), constrained by
//!
//! - the relative motion of each odometry source between consecutive nodes
//!   (a VIO, a robot's wheel odometry, a legged robot's kinematic odometry,
//!   ...), each with its own drift model, and
//! - the map fixes, with a Huber loss.
//!
//! Like `OdomCorrection`, the graph is four degrees of freedom: position and
//! yaw. Every source is assumed gravity-aligned (z up), and roll and pitch of
//! the output are taken from the first source that has a pose. Positions are
//! three-dimensional, so a source that climbs (stairs, ramps) is handled; a
//! wheel odometry, which stays in its plane, can be given a loose vertical
//! sigma instead ([`OdometryNoise::sigma_z_per_m`]).
//!
//! Where one source is missing (a VIO that lost tracking, a wheel odometry
//! message gap), the others carry the chain. Where all are, the pose has
//! nothing to follow: the fusion forgets its chain and starts again at the
//! next fix (only a fix's own node can be joined to the chain by the loose
//! "standing still" gap edge).
//!
//! Nodes older than [`MapFusionConfig::window_s`] are marginalized: the chain
//! is block-tridiagonal, so dropping the oldest node is one Schur complement
//! into a linear prior on the next one.
//!
//! With [`MapFusionConfig::source_check_window_s`] set, each source is also
//! checked against the fixes: at every fix, the motion a source reports since
//! the oldest fix of that window is compared with the motion between the two
//! fixes. A source that disagrees (a VIO dragged off by people walking in
//! front of its camera, while the wheels and the fixes agree) has its edges
//! over that stretch left out of the graph, and the pose is carried by the
//! sources that agree; it comes back where it agrees again. Off by default.
//!
//! A caller can also hold a source out ([`MapFusion::hold_out`]): its poses
//! are still kept, but its edges are left out and it does not carry the
//! pose, until [`MapFusion::release`] ends the hold. Meanwhile the window
//! grows (up to [`MAX_HOLD_S`] longer). Releasing with `restore` puts the
//! held edges still in the window back, as if it had never been held: for a hold on a guess (a VIO left out while no fix comes, people
//! filling the view) that a long gap turns out wrong (the map's end).
//!
//! The fusion does not gate fixes. Callers feed it the fixes that an
//! `OdomCorrection` running beside it accepted (or initialized), so the two
//! see the same fixes and differ only in how they combine them.

use std::collections::VecDeque;

use nalgebra::{Matrix4, UnitQuaternion, Vector3, Vector4};
use visloc_core::geometry::SE3;

use crate::odom_correction::{wrap_angle, yaw_of};

/// Drift model of one odometry source, per edge between two nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdometryNoise {
    /// Position sigma (m) of every edge, however short.
    pub sigma_m: f64,
    /// Horizontal position sigma per metre travelled along the edge.
    pub sigma_per_m: f64,
    /// Vertical position sigma per metre travelled along the edge.
    pub sigma_z_per_m: f64,
    /// Yaw sigma (deg) of every edge.
    pub sigma_yaw_deg: f64,
    /// Yaw sigma per radian turned along the edge (as a fraction).
    pub sigma_yaw_per_rad: f64,
    /// Yaw sigma (deg) per metre travelled along the edge.
    pub sigma_yaw_deg_per_m: f64,
}

impl OdometryNoise {
    /// A visual-inertial odometry: about 1-2% of distance travelled.
    pub const VIO: Self = Self {
        sigma_m: 0.002,
        sigma_per_m: 0.02,
        sigma_z_per_m: 0.02,
        sigma_yaw_deg: 0.05,
        sigma_yaw_per_rad: 0.01,
        sigma_yaw_deg_per_m: 0.3,
    };

    /// A calibrated wheel odometry: good distance, a heading that slips in
    /// turns, nothing to say about height.
    pub const WHEEL: Self = Self {
        sigma_m: 0.002,
        sigma_per_m: 0.02,
        sigma_z_per_m: 0.2,
        sigma_yaw_deg: 0.05,
        sigma_yaw_per_rad: 0.05,
        sigma_yaw_deg_per_m: 0.5,
    };

    /// A legged robot's kinematic odometry (leg kinematics + contact +
    /// IMU attitude): a few percent of distance, including height.
    pub const LEGGED: Self = Self {
        sigma_m: 0.005,
        sigma_per_m: 0.05,
        sigma_z_per_m: 0.05,
        sigma_yaw_deg: 0.1,
        sigma_yaw_per_rad: 0.02,
        sigma_yaw_deg_per_m: 0.5,
    };

    fn information(&self, delta: &Vector3<f64>, delta_yaw: f64) -> Vector4<f64> {
        let distance = delta.xy().norm().max(delta.z.abs());
        let horizontal = self.sigma_m.hypot(self.sigma_per_m * distance);
        let vertical = self.sigma_m.hypot(self.sigma_z_per_m * distance);
        let yaw = (self.sigma_yaw_deg.to_radians())
            .hypot(self.sigma_yaw_per_rad * delta_yaw.abs())
            .hypot(self.sigma_yaw_deg_per_m.to_radians() * distance);
        Vector4::new(
            horizontal.powi(-2),
            horizontal.powi(-2),
            vertical.powi(-2),
            yaw.powi(-2),
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MapFusionConfig {
    /// One drift model per odometry source, in the order of the poses passed
    /// to [`MapFusion::observe`].
    pub sources: Vec<OdometryNoise>,
    /// A node is added at least this often (s) between fixes.
    pub node_interval_s: f64,
    /// Nodes older than this (s) relative to the newest are marginalized.
    pub window_s: f64,
    /// Position sigma (m) of a fix.
    pub fix_sigma_m: f64,
    /// Yaw sigma (deg) of a fix.
    pub fix_sigma_yaw_deg: f64,
    /// Huber threshold on a fix's whitened residual norm.
    pub fix_huber: f64,
    /// Sigma of the edge added where no source spans two nodes: position
    /// (m) and yaw (deg).
    pub gap_sigma_m: f64,
    pub gap_sigma_yaw_deg: f64,
    /// Gauss-Newton iterations per update.
    pub iterations: usize,
    /// When positive, the source check described in the module
    /// documentation looks back this far (s) at every fix. 0 turns it off.
    pub source_check_window_s: f64,
    /// A source disagrees with the fixes past this position error (m) ...
    pub source_check_tolerance_m: f64,
    /// ... plus this share of the distance between the two fixes ...
    pub source_check_tolerance_per_m: f64,
    /// ... or past this yaw error (deg).
    pub source_check_tolerance_yaw_deg: f64,
    /// When positive, a source whose motion between two nodes is faster than
    /// this (m/s) is left out as by the source check, while another source
    /// moves slower: a runaway VIO is caught before any second fix can show
    /// it. 0 turns it off.
    pub max_speed_m_s: f64,
    /// When positive, each source's drift is measured against the fixes at
    /// every fix, from the oldest fix within this window (s) when the path
    /// along the fixes since is at least `adaptive_noise_min_m`: the error per
    /// metre in position and yaw, averaged. A source that drifts more than
    /// its model says is weighed by what was measured (never less than its
    /// model), so wheels that slip or bias their heading do not pull the
    /// pose where no fix checks them (past the map's end). 0 turns it off.
    pub adaptive_noise_window_s: f64,
    /// ... over at least this distance (m) between the two fixes.
    pub adaptive_noise_min_m: f64,
}

impl Default for MapFusionConfig {
    fn default() -> Self {
        Self {
            sources: vec![OdometryNoise::VIO],
            node_interval_s: 0.25,
            window_s: 10.0,
            fix_sigma_m: 0.03,
            fix_sigma_yaw_deg: 1.0,
            fix_huber: 2.0,
            gap_sigma_m: 1.0,
            gap_sigma_yaw_deg: 30.0,
            iterations: 3,
            source_check_window_s: 0.0,
            source_check_tolerance_m: 0.05,
            source_check_tolerance_per_m: 0.1,
            source_check_tolerance_yaw_deg: 3.0,
            max_speed_m_s: 0.0,
            adaptive_noise_window_s: 0.0,
            adaptive_noise_min_m: 3.0,
        }
    }
}

/// `max_speed_m_s` measures speeds over at least this span (s), so the
/// odometry's noise over a few milliseconds does not read as a runaway.
const MIN_SPEED_SPAN_S: f64 = 0.1;

/// Position and yaw of the body in the map.
type State = Vector4<f64>;

#[derive(Debug, Clone)]
struct Node {
    timestamp_ns: i64,
    state: State,
    /// Each source's pose of the body at this node, where it had one.
    odometry: Vec<Option<SE3>>,
    /// The fix at this node: map position and yaw.
    fix: Option<State>,
    /// Per source: its edge from the previous node to this one is left out
    /// (the source disagreed with the fixes over it, or at the last check
    /// before this node was added).
    excluded: Vec<bool>,
    /// Per source: its edge into this node was held out by the caller.
    held: Vec<bool>,
}

/// Linear prior left on the oldest node by marginalization:
/// `0.5 * dx^T h dx + g^T dx`, `dx = x - linearization`.
#[derive(Debug, Clone)]
struct Prior {
    linearization: State,
    h: Matrix4<f64>,
    g: State,
}

fn state_difference(a: &State, b: &State) -> State {
    let mut d = a - b;
    d[3] = wrap_angle(d[3]);
    d
}

fn rz(yaw: f64) -> nalgebra::Matrix3<f64> {
    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw)
        .to_rotation_matrix()
        .into_inner()
}

/// A relative-motion edge between consecutive nodes `i` and `i + 1`:
/// the motion in node `i`'s yaw frame and the yaw change, with diagonal
/// information.
#[derive(Debug, Clone, Copy)]
struct Edge {
    delta: Vector3<f64>,
    delta_yaw: f64,
    information: Vector4<f64>,
}

/// How much longer than `window_s` the window may grow while a source is
/// held out ([`MapFusion::hold_out`]).
pub const MAX_HOLD_S: f64 = 60.0;

/// Odometry fused with map fixes; see the module documentation.
#[derive(Debug, Clone)]
pub struct MapFusion {
    config: MapFusionConfig,
    nodes: VecDeque<Node>,
    prior: Option<Prior>,
    /// Per source: whether the newest check found it disagreeing.
    suspect: Vec<bool>,
    /// Stamp of the newest odometry poses passed in (`observe`, `add_fix`).
    newest_odometry_ns: Option<i64>,
    /// Per source: edges left out so far.
    excluded_edges: Vec<u64>,
    /// Per source: held out by the caller ([`MapFusion::hold_out`]).
    held: Vec<bool>,
    /// Per source, with `adaptive_noise_window_s`: the running mean of the
    /// squared position error per metre and squared yaw error (rad) per
    /// metre, against the fixes.
    measured: Vec<Option<(f64, f64)>>,
}

impl MapFusion {
    pub fn new(config: MapFusionConfig) -> Self {
        let sources = config.sources.len();
        Self {
            config,
            nodes: VecDeque::new(),
            prior: None,
            suspect: vec![false; sources],
            newest_odometry_ns: None,
            excluded_edges: vec![0; sources],
            held: vec![false; sources],
            measured: vec![None; sources],
        }
    }

    /// Per source, with `adaptive_noise_window_s`: the drift measured
    /// against the fixes, as (position error per metre, yaw error in deg per
    /// metre), RMS; `None` until measured.
    pub fn measured_drift(&self) -> Vec<Option<(f64, f64)>> {
        self.measured
            .iter()
            .map(|m| m.map(|(t, y)| (t.sqrt(), y.sqrt().to_degrees())))
            .collect()
    }

    /// The drift model `source`'s edges are weighed with: its configured
    /// one, raised to what was measured against the fixes.
    pub fn effective_noise(&self, source: usize) -> OdometryNoise {
        let mut noise = self.config.sources[source];
        if let Some(Some((t, y))) = self.measured.get(source) {
            // Yaw is measured cleanly over a few metres. Position is not:
            // fixes noisier than `fix_sigma_m`, and a VIO pulled toward them
            // by map priors, bias it by a few percent per metre either way,
            // so it is raised only past three times the model (a scale
            // error, slips).
            if t.sqrt() > 3.0 * noise.sigma_per_m {
                noise.sigma_per_m = t.sqrt();
            }
            noise.sigma_yaw_deg_per_m = noise.sigma_yaw_deg_per_m.max(y.sqrt().to_degrees());
        }
        noise
    }

    /// With `adaptive_noise_window_s`: at the newest node, which holds a
    /// fix, measures each source's drift since the oldest fix in the window,
    /// per metre of path along the fixes, once that path is at least
    /// `adaptive_noise_min_m`.
    fn measure_noise(&mut self) {
        const ALPHA: f64 = 0.05;
        // Per-sample caps, so one wrong fix cannot flood the mean.
        const MAX_PER_M: f64 = 0.5;
        const MAX_YAW_PER_M: f64 = 0.35; // 20 deg per metre
        if self.config.adaptive_noise_window_s <= 0.0 || self.nodes.len() < 2 {
            return;
        }
        let newest = self.nodes.len() - 1;
        let Some(fix_b) = self.nodes[newest].fix else {
            return;
        };
        let start_ns =
            self.nodes[newest].timestamp_ns - (self.config.adaptive_noise_window_s * 1e9) as i64;
        for source in 0..self.config.sources.len() {
            let Some(pose_b) = self.nodes[newest].odometry[source].clone() else {
                continue;
            };
            // The oldest fix in the window with this source's pose, and the
            // path along the fixes from it (not the straight line: on a
            // curve, heading drift grows with the path).
            let Some(a) = (0..newest).find(|&i| {
                self.nodes[i].timestamp_ns >= start_ns
                    && self.nodes[i].odometry[source].is_some()
                    && self.nodes[i].fix.is_some()
            }) else {
                continue;
            };
            let mut distance = 0.0;
            let mut last = self.nodes[a].fix.expect("checked");
            for node in self.nodes.range(a + 1..) {
                if let Some(fix) = node.fix {
                    distance += (fix.xyz() - last.xyz()).xy().norm();
                    last = fix;
                }
            }
            if distance < self.config.adaptive_noise_min_m {
                continue;
            }
            let fix_a = self.nodes[a].fix.expect("checked");
            let pose_a = self.nodes[a].odometry[source].as_ref().expect("checked");
            let fix_delta = rz(fix_a[3]).transpose() * (fix_b.xyz() - fix_a.xyz());
            let fix_turn = wrap_angle(fix_b[3] - fix_a[3]);
            let yaw_a = yaw_of(&pose_a.rotation);
            let source_delta = rz(yaw_a).transpose() * (pose_b.translation - pose_a.translation);
            let source_turn = wrap_angle(yaw_of(&pose_b.rotation) - yaw_a);
            // Less what the two fixes' own noise accounts for, so a source
            // that is right is not measured as drifting by the fixes' noise.
            let fix_position_var = 2.0 * self.config.fix_sigma_m.powi(2);
            let fix_yaw_var = 2.0 * self.config.fix_sigma_yaw_deg.to_radians().powi(2);
            let position_var =
                ((source_delta - fix_delta).xy().norm_squared() - fix_position_var).max(0.0);
            let yaw_var = (wrap_angle(source_turn - fix_turn).powi(2) - fix_yaw_var).max(0.0);
            let per_m = (position_var.sqrt() / distance).min(MAX_PER_M);
            let yaw_per_m = (yaw_var.sqrt() / distance).min(MAX_YAW_PER_M);
            let sample = (per_m.powi(2), yaw_per_m.powi(2));
            self.measured[source] = Some(match self.measured[source] {
                None => sample,
                Some((t, y)) => (t + ALPHA * (sample.0 - t), y + ALPHA * (sample.1 - y)),
            });
        }
    }

    /// Holds `source` out from now on: its poses are kept, but its edges
    /// into new nodes are left out and it does not carry the pose while
    /// another source can. See [`MapFusion::release`].
    pub fn hold_out(&mut self, source: usize) {
        if let Some(held) = self.held.get_mut(source) {
            *held = true;
        }
    }

    /// Ends the hold on `source`. With `restore`, its held edges still in
    /// the window are put back and the window is optimized again; without,
    /// they stay out.
    pub fn release(&mut self, source: usize, restore: bool) {
        if let Some(held) = self.held.get_mut(source) {
            *held = false;
        }
        if !restore {
            return;
        }
        let mut restored = false;
        for node in &mut self.nodes {
            if let Some(held) = node.held.get_mut(source) {
                restored |= *held;
                *held = false;
            }
        }
        if restored {
            self.optimize();
        }
    }

    /// Per source: whether it is held out ([`MapFusion::hold_out`]).
    pub fn held_out(&self) -> &[bool] {
        &self.held
    }

    /// Per source: the number of edges the source check has left out.
    pub fn excluded_edges(&self) -> &[u64] {
        &self.excluded_edges
    }

    /// Per source: whether the newest check found it disagreeing with the
    /// fixes (its motion is then not used for the current pose).
    pub fn suspect_sources(&self) -> &[bool] {
        &self.suspect
    }

    pub const fn config(&self) -> &MapFusionConfig {
        &self.config
    }

    /// Whether the fusion has a map pose, i.e. has seen a fix.
    pub fn is_set(&self) -> bool {
        !self.nodes.is_empty()
    }

    /// Number of nodes in the window.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// One frame's poses, one per source (`None` where a source has no pose
    /// at this stamp). Adds a node once `node_interval_s` has passed since
    /// the newest.
    pub fn observe(&mut self, timestamp_ns: i64, odometry: &[Option<SE3>]) {
        self.newest_odometry_ns = Some(timestamp_ns);
        let Some(last) = self.nodes.back() else {
            return;
        };
        if (timestamp_ns - last.timestamp_ns) as f64 * 1e-9 >= self.config.node_interval_s {
            self.push(timestamp_ns, odometry, None);
        }
    }

    /// A map fix of the body at `timestamp_ns`, with each source's pose at
    /// the same instant.
    pub fn add_fix(&mut self, timestamp_ns: i64, map_from_body: &SE3, odometry: &[Option<SE3>]) {
        self.newest_odometry_ns = Some(
            self.newest_odometry_ns
                .map_or(timestamp_ns, |t| t.max(timestamp_ns)),
        );
        let fix = Vector4::new(
            map_from_body.translation.x,
            map_from_body.translation.y,
            map_from_body.translation.z,
            yaw_of(&map_from_body.rotation),
        );
        if self
            .nodes
            .back()
            .is_some_and(|node| node.timestamp_ns == timestamp_ns)
        {
            let node = self.nodes.back_mut().expect("checked");
            node.fix = Some(fix);
            for (stored, pose) in node.odometry.iter_mut().zip(odometry) {
                if stored.is_none() {
                    stored.clone_from(pose);
                }
            }
            self.check_sources();
            self.measure_noise();
            self.optimize();
            return;
        }
        self.push(timestamp_ns, odometry, Some(fix));
    }

    /// The source check (see the module documentation), at the newest node,
    /// which holds a fix.
    fn check_sources(&mut self) {
        if self.config.source_check_window_s <= 0.0 || self.nodes.len() < 2 {
            return;
        }
        let newest = self.nodes.len() - 1;
        let Some(fix_b) = self.nodes[newest].fix else {
            return;
        };
        let window_ns = (self.config.source_check_window_s * 1e9) as i64;
        let start_ns = self.nodes[newest].timestamp_ns - window_ns;
        let sources = self.config.sources.len();
        // Per source: None when it cannot be checked (no pose, or no earlier
        // fix in the window), Some(None) when it agrees, Some(Some(a)) when
        // it disagrees since node a.
        let mut disagree = vec![None::<Option<usize>>; sources];
        for (source, verdict) in disagree.iter_mut().enumerate() {
            let Some(pose_b) = self.nodes[newest].odometry[source].clone() else {
                continue;
            };
            // The oldest node of the window with a fix and this source's pose.
            let Some(a) = (0..newest).find(|&i| {
                self.nodes[i].timestamp_ns >= start_ns
                    && self.nodes[i].fix.is_some()
                    && self.nodes[i].odometry[source].is_some()
            }) else {
                continue;
            };
            let fix_a = self.nodes[a].fix.expect("checked");
            let pose_a = self.nodes[a].odometry[source].as_ref().expect("checked");
            let fix_delta = rz(fix_a[3]).transpose() * (fix_b.xyz() - fix_a.xyz());
            let fix_turn = wrap_angle(fix_b[3] - fix_a[3]);
            let yaw_a = yaw_of(&pose_a.rotation);
            let source_delta = rz(yaw_a).transpose() * (pose_b.translation - pose_a.translation);
            let source_turn = wrap_angle(yaw_of(&pose_b.rotation) - yaw_a);
            let tolerance = self.config.source_check_tolerance_m
                + self.config.source_check_tolerance_per_m * fix_delta.norm();
            let off = (source_delta - fix_delta).norm() > tolerance
                || wrap_angle(source_turn - fix_turn).abs().to_degrees()
                    > self.config.source_check_tolerance_yaw_deg;
            *verdict = Some(off.then_some(a));
        }
        // Every source disagreeing says more about the fixes than about the
        // sources: leave them all in.
        let checked = disagree.iter().filter(|d| d.is_some()).count();
        let disagreeing = disagree
            .iter()
            .filter(|d| matches!(d, Some(Some(_))))
            .count();
        let drop = disagreeing > 0 && disagreeing < checked;
        if disagreeing > 0 && !drop {
            // All disagree: the fix is the odd one out, which says nothing
            // new about the sources; keep their verdicts (a runaway source
            // cleared here would get the prediction until the next check).
            return;
        }
        for (source, verdict) in disagree.iter().enumerate() {
            // A source that could not be checked (the first fix after a gap
            // longer than the window) keeps its verdict: clearing it would
            // hand the prediction back to a runaway source until the next
            // check.
            let Some(from) = verdict else {
                continue;
            };
            self.suspect[source] = drop && from.is_some();
            if !drop {
                continue;
            }
            if let Some(a) = *from {
                for i in a + 1..=newest {
                    if !self.nodes[i].excluded[source] {
                        self.nodes[i].excluded[source] = true;
                        self.excluded_edges[source] += 1;
                    }
                }
            }
        }
    }

    /// Forgets everything (e.g. after the caller's fix gate reset).
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.prior = None;
        self.suspect.iter_mut().for_each(|s| *s = false);
    }

    /// The body's map pose now, from the newest node and the motion of the
    /// first source that has a pose both there and in `odometry`, skipping
    /// sources the source check found disagreeing unless none other has one.
    pub fn map_from_body(&self, odometry: &[Option<SE3>]) -> Option<SE3> {
        let node = self.nodes.back()?;
        let pairs =
            || {
                node.odometry.iter().zip(odometry).enumerate().filter_map(
                    |(source, (then, now))| Some((source, then.as_ref()?, now.as_ref()?)),
                )
            };
        // With max_speed_m_s, a source moving faster than that since the
        // node is passed over now, before the next node marks it.
        let dt = self
            .newest_odometry_ns
            .map_or(0.0, |now_ns| (now_ns - node.timestamp_ns) as f64 * 1e-9)
            .max(0.0);
        let capped = self.config.max_speed_m_s > 0.0;
        let too_fast = |then: &SE3, now: &SE3| {
            capped
                && (now.translation - then.translation).norm() / dt.max(MIN_SPEED_SPAN_S)
                    > self.config.max_speed_m_s
        };
        let sound = |source: usize| {
            !self.suspect.get(source).copied().unwrap_or(false)
                && !self.held.get(source).copied().unwrap_or(false)
        };
        let (_, then, now) = pairs()
            .find(|(source, then, now)| sound(*source) && !too_fast(then, now))
            .or_else(|| pairs().find(|(_, then, now)| !too_fast(then, now)))
            // With the cap on, no pose beats one from a source moving faster
            // than the robot can (e.g. the other's newest pose not in yet).
            .or_else(|| {
                (!capped)
                    .then(|| pairs().find(|(source, _, _)| sound(*source)))
                    .flatten()
            })
            .or_else(|| (!capped).then(|| pairs().next()).flatten())?;
        // map <- odom of this source, as the node's state puts it.
        let yaw = node.state[3] - yaw_of(&then.rotation);
        let rotation = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw);
        let translation = node.state.xyz() - rotation * then.translation;
        Some(SE3::new(rotation, translation).compose(now))
    }

    fn push(&mut self, timestamp_ns: i64, odometry: &[Option<SE3>], fix: Option<State>) {
        let mut odometry = odometry.to_vec();
        odometry.resize(self.config.sources.len(), None);
        self.check_speeds(timestamp_ns, &odometry);
        let state = match (self.nodes.back(), fix) {
            (None, Some(fix)) => fix,
            (None, None) => return,
            (Some(_), _) => {
                // Predict from the chain so Gauss-Newton starts close.
                let predicted = self.map_from_body(&odometry);
                match (predicted, fix) {
                    (Some(pose), _) => Vector4::new(
                        pose.translation.x,
                        pose.translation.y,
                        pose.translation.z,
                        yaw_of(&pose.rotation),
                    ),
                    (None, Some(fix)) => fix,
                    // No source spans the newest node and now: nothing ties
                    // the pose to the chain any more. Start over at the
                    // next fix rather than guess.
                    (None, None) => {
                        self.reset();
                        return;
                    }
                }
            }
        };
        // A source found disagreeing at the last check stays out until a
        // check finds it agreeing again.
        let excluded = if self.nodes.is_empty() {
            vec![false; self.config.sources.len()]
        } else {
            self.suspect.clone()
        };
        for (count, &out) in self.excluded_edges.iter_mut().zip(&excluded) {
            *count += u64::from(out);
        }
        self.nodes.push_back(Node {
            timestamp_ns,
            state,
            odometry,
            fix,
            excluded,
            held: self.held.clone(),
        });
        if fix.is_some() {
            self.check_sources();
            self.measure_noise();
        }
        // While a source is held out, the window stretches (up to
        // MAX_HOLD_S more) so a release can still put its edges back.
        let window_s = self.config.window_s
            + if self.held.contains(&true) {
                MAX_HOLD_S
            } else {
                0.0
            };
        while self.nodes.len() > 2
            && (timestamp_ns - self.nodes[0].timestamp_ns) as f64 * 1e-9 > window_s
        {
            self.marginalize_oldest();
        }
        self.optimize();
    }

    /// With `max_speed_m_s`: leaves out a source that moved faster than that
    /// since the newest node, while another moved slower. It stays out until
    /// a source check finds it agreeing with the fixes again.
    fn check_speeds(&mut self, timestamp_ns: i64, odometry: &[Option<SE3>]) {
        let Some(last) = self.nodes.back() else {
            return;
        };
        let dt = (timestamp_ns - last.timestamp_ns) as f64 * 1e-9;
        if self.config.max_speed_m_s <= 0.0 || dt < 0.0 {
            return;
        }
        let fast: Vec<Option<bool>> = last
            .odometry
            .iter()
            .zip(odometry)
            .map(|(then, now)| {
                let (Some(then), Some(now)) = (then, now) else {
                    return None;
                };
                Some(
                    (now.translation - then.translation).norm() / dt.max(MIN_SPEED_SPAN_S)
                        > self.config.max_speed_m_s,
                )
            })
            .collect();
        if !fast.contains(&Some(false)) {
            return; // every source too fast (or none to compare): say nothing
        }
        for (source, too_fast) in fast.iter().enumerate() {
            if *too_fast == Some(true) {
                self.suspect[source] = true;
            }
        }
    }

    /// The edges between consecutive nodes `i` and `i + 1`: one per source
    /// with a pose at both, or the loose gap edge where none has.
    fn edges(&self, i: usize) -> Vec<Edge> {
        let (a, b) = (&self.nodes[i], &self.nodes[i + 1]);
        let mut edges = Vec::new();
        for source in 0..self.config.sources.len() {
            let noise = self.effective_noise(source);
            let (Some(pa), Some(pb)) = (&a.odometry[source], &b.odometry[source]) else {
                continue;
            };
            if b.excluded[source] || b.held[source] {
                continue;
            }
            let yaw_a = yaw_of(&pa.rotation);
            let delta = rz(yaw_a).transpose() * (pb.translation - pa.translation);
            let delta_yaw = wrap_angle(yaw_of(&pb.rotation) - yaw_a);
            edges.push(Edge {
                delta,
                delta_yaw,
                information: noise.information(&delta, delta_yaw),
            });
        }
        if edges.is_empty() {
            let p = self.config.gap_sigma_m.powi(-2);
            edges.push(Edge {
                delta: Vector3::zeros(),
                delta_yaw: 0.0,
                information: Vector4::new(
                    p,
                    p,
                    p,
                    self.config.gap_sigma_yaw_deg.to_radians().powi(-2),
                ),
            });
        }
        edges
    }

    /// Residual of `edge` and its Jacobians with respect to nodes `i` and
    /// `i + 1`.
    fn edge_linearization(
        xa: &State,
        xb: &State,
        edge: &Edge,
    ) -> (State, Matrix4<f64>, Matrix4<f64>) {
        let rt = rz(xa[3]).transpose();
        let dp = xb.xyz() - xa.xyz();
        let u = rt * dp;
        let r_p = u - edge.delta;
        let r_yaw = wrap_angle(xb[3] - xa[3] - edge.delta_yaw);
        let residual = Vector4::new(r_p.x, r_p.y, r_p.z, r_yaw);
        let mut ja = Matrix4::zeros();
        let mut jb = Matrix4::zeros();
        ja.fixed_view_mut::<3, 3>(0, 0).copy_from(&(-rt));
        jb.fixed_view_mut::<3, 3>(0, 0).copy_from(&rt);
        // d(Rz(yaw)^T dp)/d yaw = (u.y, -u.x, 0).
        ja[(0, 3)] = u.y;
        ja[(1, 3)] = -u.x;
        ja[(3, 3)] = -1.0;
        jb[(3, 3)] = 1.0;
        (residual, ja, jb)
    }

    fn fix_information(&self, node: &Node) -> Option<(State, State)> {
        let fix = node.fix?;
        let residual = state_difference(&node.state, &fix);
        let information = Vector4::new(
            self.config.fix_sigma_m.powi(-2),
            self.config.fix_sigma_m.powi(-2),
            self.config.fix_sigma_m.powi(-2),
            self.config.fix_sigma_yaw_deg.to_radians().powi(-2),
        );
        let whitened = residual.component_mul(&information.map(f64::sqrt)).norm();
        let weight = if whitened > self.config.fix_huber {
            self.config.fix_huber / whitened
        } else {
            1.0
        };
        Some((residual, information * weight))
    }

    /// Normal equations of the chain: diagonal blocks, the blocks between
    /// `i` and `i + 1`, and the gradient.
    fn normal_equations(&self) -> (Vec<Matrix4<f64>>, Vec<Matrix4<f64>>, Vec<State>) {
        let n = self.nodes.len();
        let mut diagonal = vec![Matrix4::zeros(); n];
        let mut off = vec![Matrix4::zeros(); n.saturating_sub(1)];
        let mut gradient = vec![State::zeros(); n];
        if let Some(prior) = &self.prior {
            let dx = state_difference(&self.nodes[0].state, &prior.linearization);
            diagonal[0] += prior.h;
            gradient[0] += prior.h * dx + prior.g;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some((residual, information)) = self.fix_information(node) {
                diagonal[i] += Matrix4::from_diagonal(&information);
                gradient[i] += residual.component_mul(&information);
            }
        }
        for i in 0..n.saturating_sub(1) {
            let (xa, xb) = (&self.nodes[i].state, &self.nodes[i + 1].state);
            for edge in self.edges(i) {
                let (residual, ja, jb) = Self::edge_linearization(xa, xb, &edge);
                let w = Matrix4::from_diagonal(&edge.information);
                diagonal[i] += ja.transpose() * w * ja;
                diagonal[i + 1] += jb.transpose() * w * jb;
                off[i] += ja.transpose() * w * jb;
                gradient[i] += ja.transpose() * w * residual;
                gradient[i + 1] += jb.transpose() * w * residual;
            }
        }
        (diagonal, off, gradient)
    }

    fn optimize(&mut self) {
        for _ in 0..self.config.iterations {
            let (diagonal, off, gradient) = self.normal_equations();
            let Some(step) = solve_block_tridiagonal(&diagonal, &off, &gradient) else {
                return;
            };
            let mut largest: f64 = 0.0;
            for (node, step) in self.nodes.iter_mut().zip(&step) {
                node.state -= step;
                node.state[3] = wrap_angle(node.state[3]);
                largest = largest.max(step.amax());
            }
            if largest < 1e-6 {
                break;
            }
        }
    }

    /// Schur-complements the oldest node into a prior on the next one, at
    /// the current estimate.
    fn marginalize_oldest(&mut self) {
        let (diagonal, off, gradient) = self.normal_equations();
        let Some(inverse) = diagonal[0].try_inverse() else {
            self.nodes.pop_front();
            self.prior = None;
            return;
        };
        // Only the terms that involve node 0 move to the prior: node 1's own
        // blocks from its other factors stay where they are. Rebuild node 1's
        // share of the blocks from node 0's factors only.
        let mut h01 = off[0];
        let mut d1 = Matrix4::zeros();
        let mut g1 = State::zeros();
        let (xa, xb) = (&self.nodes[0].state, &self.nodes[1].state);
        h01.fill(0.0);
        for edge in self.edges(0) {
            let (residual, ja, jb) = Self::edge_linearization(xa, xb, &edge);
            let w = Matrix4::from_diagonal(&edge.information);
            d1 += jb.transpose() * w * jb;
            h01 += ja.transpose() * w * jb;
            g1 += jb.transpose() * w * residual;
        }
        let h = d1 - h01.transpose() * inverse * h01;
        let g = g1 - h01.transpose() * inverse * gradient[0];
        let linearization = self.nodes[1].state;
        self.nodes.pop_front();
        self.prior = Some(Prior {
            linearization,
            h: 0.5 * (h + h.transpose()),
            g,
        });
    }
}

/// Solves `H x = g` for block-tridiagonal symmetric `H` (diagonal blocks
/// `diagonal`, blocks `off[i]` between `i` and `i + 1`).
fn solve_block_tridiagonal(
    diagonal: &[Matrix4<f64>],
    off: &[Matrix4<f64>],
    gradient: &[State],
) -> Option<Vec<State>> {
    let n = diagonal.len();
    if n == 0 {
        return Some(Vec::new());
    }
    // Forward elimination: D'_i = D_i - B_{i-1}^T D'_{i-1}^{-1} B_{i-1}.
    let mut d = diagonal.to_vec();
    let mut g = gradient.to_vec();
    let mut inverses = Vec::with_capacity(n);
    for i in 0..n {
        if i > 0 {
            let inv_prev: &Matrix4<f64> = &inverses[i - 1];
            let b = off[i - 1];
            d[i] -= b.transpose() * inv_prev * b;
            let correction = b.transpose() * inv_prev * g[i - 1];
            g[i] -= correction;
        }
        inverses.push(d[i].try_inverse()?);
    }
    let mut x = vec![State::zeros(); n];
    x[n - 1] = inverses[n - 1] * g[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = inverses[i] * (g[i] - off[i] * x[i + 1]);
    }
    Some(x)
}

/// Whether fix `b` lies where fix `a` and one odometry's motion between
/// them put it, within `tolerance_m` plus `tolerance_per_m` of that motion's
/// length, and `tolerance_deg`. `a_sources` and `b_sources` are the
/// odometries' poses of the body at the two fixes, as [`MapFusion`] takes
/// them; a source missing at either is skipped.
pub fn fixes_agree_under_a_source(
    a: &SE3,
    a_sources: &[Option<SE3>],
    b: &SE3,
    b_sources: &[Option<SE3>],
    tolerance_m: f64,
    tolerance_per_m: f64,
    tolerance_deg: f64,
) -> bool {
    a_sources.iter().zip(b_sources).any(|(odom_a, odom_b)| {
        let (Some(odom_a), Some(odom_b)) = (odom_a, odom_b) else {
            return false;
        };
        let motion = odom_a.inverse().compose(odom_b);
        let predicted = a.compose(&motion);
        (predicted.translation - b.translation).norm()
            <= tolerance_m + tolerance_per_m * motion.translation.norm()
            && predicted.rotation.angle_to(&b.rotation) <= tolerance_deg.to_radians()
    })
}

/// Whether consecutive `fixes` (stamp, map pose, the odometries' poses)
/// all moved as one and the same odometry did between them: within
/// `tolerance_m` and `tolerance_deg` per pair. A caller that gates fixes on
/// a fusion's prediction restarts it from such a run of rejected fixes, so
/// a fusion carried off by a runaway odometry takes fixes again.
pub fn fixes_move_as_one_source<S: AsRef<[Option<SE3>]>>(
    fixes: &[(i64, SE3, S)],
    tolerance_m: f64,
    tolerance_deg: f64,
) -> bool {
    let sources = fixes
        .iter()
        .map(|(_, _, s)| s.as_ref().len())
        .max()
        .unwrap_or(0);
    (0..sources).any(|source| {
        fixes.windows(2).all(|pair| {
            let (_, fix_a, sources_a) = &pair[0];
            let (_, fix_b, sources_b) = &pair[1];
            let (Some(Some(odom_a)), Some(Some(odom_b))) = (
                sources_a.as_ref().get(source),
                sources_b.as_ref().get(source),
            ) else {
                return false;
            };
            let fix_motion = fix_a.inverse().compose(fix_b);
            let odom_motion = odom_a.inverse().compose(odom_b);
            (fix_motion.translation - odom_motion.translation).norm() <= tolerance_m
                && fix_motion.rotation.angle_to(&odom_motion.rotation) <= tolerance_deg.to_radians()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(x: f64, y: f64, z: f64, yaw: f64) -> SE3 {
        SE3::new(
            UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw),
            Vector3::new(x, y, z),
        )
    }

    fn map_from_odom() -> SE3 {
        pose(1.0, -2.0, 0.5, 0.7)
    }

    /// A body driving a circle of radius 2 m at 1 rad/s, sampled at 20 Hz.
    fn truth(index: usize) -> SE3 {
        let t = index as f64 * 0.05;
        pose(
            2.0 * t.cos(),
            2.0 * t.sin(),
            0.1 * t,
            t + std::f64::consts::FRAC_PI_2,
        )
    }

    fn assert_close(a: &SE3, b: &SE3, tolerance: f64) {
        assert!(
            (a.translation - b.translation).norm() < tolerance,
            "{a:?} vs {b:?}"
        );
        assert!(
            a.rotation.angle_to(&b.rotation) < tolerance,
            "{a:?} vs {b:?}"
        );
    }

    #[test]
    fn exact_odometry_and_fixes_follow_the_truth() {
        let mut fusion = MapFusion::new(MapFusionConfig::default());
        let odom = map_from_odom().inverse();
        for index in 0..400 {
            let poses = [Some(odom.compose(&truth(index)))];
            fusion.observe(index as i64 * 50_000_000, &poses);
            if index % 10 == 0 {
                fusion.add_fix(index as i64 * 50_000_000, &truth(index), &poses);
            }
            if fusion.is_set() {
                let estimate = fusion.map_from_body(&poses).expect("set");
                assert_close(&estimate, &truth(index), 1e-6);
            }
        }
        // Marginalization keeps the window bounded.
        assert!(fusion.node_count() < 120, "{}", fusion.node_count());
    }

    #[test]
    fn a_second_source_carries_the_chain_where_the_first_is_missing() {
        let mut fusion = MapFusion::new(MapFusionConfig {
            sources: vec![OdometryNoise::VIO, OdometryNoise::WHEEL],
            ..MapFusionConfig::default()
        });
        let vio_frame = map_from_odom().inverse();
        let wheel_frame = pose(-3.0, 4.0, 0.0, -1.2);
        for index in 0..200 {
            let vio = (!(60..120).contains(&index)).then(|| vio_frame.compose(&truth(index)));
            // The VIO restarts in a new frame after its gap.
            let vio = vio.map(|pose| {
                if index >= 120 {
                    self::pose(0.3, 0.2, 0.0, 0.4).compose(&pose)
                } else {
                    pose
                }
            });
            let poses = [vio, Some(wheel_frame.compose(&truth(index)))];
            fusion.observe(index as i64 * 50_000_000, &poses);
            if index < 20 && index % 10 == 0 {
                fusion.add_fix(index as i64 * 50_000_000, &truth(index), &poses);
            }
            if fusion.is_set() {
                let estimate = fusion.map_from_body(&poses).expect("set");
                assert_close(&estimate, &truth(index), 1e-3);
            }
        }
    }

    #[test]
    fn fixes_pull_a_drifting_odometry_back() {
        let mut fusion = MapFusion::new(MapFusionConfig::default());
        // 2% scale error and a yaw drift of 0.6 deg/s.
        let mut odom = SE3::identity();
        let mut previous = truth(0);
        let mut worst: f64 = 0.0;
        for index in 0..400 {
            let current = truth(index);
            let mut step = previous.inverse().compose(&current);
            step.translation *= 1.02;
            step.rotation =
                UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.0005) * step.rotation;
            odom = odom.compose(&step);
            previous = current.clone();
            let poses = [Some(odom.clone())];
            fusion.observe(index as i64 * 50_000_000, &poses);
            if index % 10 == 0 {
                fusion.add_fix(index as i64 * 50_000_000, &current, &poses);
            }
            if index > 20 {
                let estimate = fusion.map_from_body(&poses).expect("set");
                worst = worst.max((estimate.translation - current.translation).norm());
            }
        }
        // Between fixes 0.5 s apart the odometry drifts about 2 cm.
        assert!(worst < 0.05, "worst {worst}");
    }

    /// A VIO that runs off (from 5 s on it reports three times the true
    /// motion, as when people walking along in front of its camera drag it),
    /// fused with exact wheels and exact fixes every 0.5 s. Returns the worst
    /// map pose error from the first fix after the VIO runs off (the check
    /// runs at fixes, so until then nothing tells the two sources apart),
    /// and the fusion. No fixes come at the indices in `gap`; the fix at
    /// `outlier` is 1 m off.
    fn runaway_vio(
        check_window_s: f64,
        gap: std::ops::Range<usize>,
        outlier: Option<usize>,
    ) -> (f64, MapFusion) {
        let mut fusion = MapFusion::new(MapFusionConfig {
            sources: vec![OdometryNoise::VIO, OdometryNoise::WHEEL],
            source_check_window_s: check_window_s,
            ..MapFusionConfig::default()
        });
        let wheel_frame = pose(-3.0, 4.0, 0.0, -1.2);
        let mut vio = map_from_odom().inverse().compose(&truth(0));
        let mut worst: f64 = 0.0;
        for index in 0..300 {
            if index > 0 {
                let mut step = truth(index - 1).inverse().compose(&truth(index));
                if index >= 100 {
                    step.translation *= 3.0;
                }
                vio = vio.compose(&step);
            }
            let poses = [Some(vio.clone()), Some(wheel_frame.compose(&truth(index)))];
            fusion.observe(index as i64 * 50_000_000, &poses);
            if index % 10 == 0 && !gap.contains(&index) {
                let mut fix = truth(index);
                if outlier == Some(index) {
                    fix.translation.x += 1.0;
                }
                fusion.add_fix(index as i64 * 50_000_000, &fix, &poses);
            }
            if index >= 110 && outlier.is_none_or(|o| !(o..o + 10).contains(&index)) {
                let estimate = fusion.map_from_body(&poses).expect("set");
                worst = worst.max((estimate.translation - truth(index).translation).norm());
            }
        }
        (worst, fusion)
    }

    #[test]
    fn a_held_source_is_left_out_and_a_restoring_release_puts_it_back() {
        // The VIO runs off from index 100, with fixes only until then; the
        // wheels are right. Held out from 100, the wheels carry the pose; a
        // release without restore keeps the held edges out, one with
        // restore lands where never holding it would.
        let run = |hold: bool, restore: Option<bool>| {
            let mut fusion = MapFusion::new(MapFusionConfig {
                sources: vec![OdometryNoise::VIO, OdometryNoise::WHEEL],
                ..MapFusionConfig::default()
            });
            let wheel_frame = pose(-3.0, 4.0, 0.0, -1.2);
            let mut vio = map_from_odom().inverse().compose(&truth(0));
            let mut error = 0.0;
            for index in 0..160 {
                if index > 0 {
                    let mut step = truth(index - 1).inverse().compose(&truth(index));
                    if index >= 100 {
                        step.translation *= 3.0;
                    }
                    vio = vio.compose(&step);
                }
                if hold && index == 100 {
                    fusion.hold_out(0);
                }
                if let (Some(restore), 140) = (restore, index) {
                    fusion.release(0, restore);
                }
                let poses = [Some(vio.clone()), Some(wheel_frame.compose(&truth(index)))];
                fusion.observe(index as i64 * 50_000_000, &poses);
                if index % 10 == 0 && index < 100 {
                    fusion.add_fix(index as i64 * 50_000_000, &truth(index), &poses);
                }
                if index == 139 {
                    error = (fusion.map_from_body(&poses).expect("set").translation
                        - truth(index).translation)
                        .norm();
                }
            }
            (error, fusion)
        };
        let (fused, _) = run(false, None);
        let (held, fusion) = run(true, None);
        assert!(held < 0.02 && fused > 0.2, "held {held}, fused {fused}");
        assert_eq!(fusion.held_out(), &[true, false]);
        // Released at 140: restored, the newest node's state is where never
        // holding puts it; kept out, it stays on the wheels' path.
        let (_, kept) = run(true, Some(false));
        let (_, restored) = run(true, Some(true));
        let (_, never) = run(false, None);
        let now = |fusion: &MapFusion| fusion.nodes.back().expect("set").state;
        let (k, r, n) = (now(&kept), now(&restored), now(&never));
        assert!((r - n).norm() < 1e-6, "restored {r:?} vs never held {n:?}");
        assert!((k - n).norm() > 0.2, "kept out {k:?} vs never held {n:?}");
        assert_eq!(restored.held_out(), &[false, false]);
    }

    /// Exact VIO and wheels whose heading drifts 5 deg per metre, fused
    /// with exact fixes every 0.5 s until 10 s, then none for 3 s (past the
    /// map's end). Returns the pose error at the end and the fusion.
    fn biased_wheels(adaptive_window_s: f64) -> (f64, MapFusion) {
        let mut fusion = MapFusion::new(MapFusionConfig {
            sources: vec![OdometryNoise::VIO, OdometryNoise::WHEEL],
            adaptive_noise_window_s: adaptive_window_s,
            ..MapFusionConfig::default()
        });
        let vio_frame = map_from_odom().inverse();
        let mut wheels = pose(-3.0, 4.0, 0.0, -1.2).compose(&truth(0));
        let mut error = 0.0;
        for index in 0..260 {
            if index > 0 {
                let mut step = truth(index - 1).inverse().compose(&truth(index));
                let turn = (5.0f64).to_radians() * step.translation.norm();
                step.rotation =
                    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), turn) * step.rotation;
                wheels = wheels.compose(&step);
            }
            let poses = [Some(vio_frame.compose(&truth(index))), Some(wheels.clone())];
            fusion.observe(index as i64 * 50_000_000, &poses);
            if index % 10 == 0 && index <= 200 {
                fusion.add_fix(index as i64 * 50_000_000, &truth(index), &poses);
            }
            error = (fusion.map_from_body(&poses).expect("set").translation
                - truth(index).translation)
                .norm();
        }
        (error, fusion)
    }

    #[test]
    fn measured_drift_weighs_down_wheels_that_drift_more_than_their_model() {
        let (fixed, plain) = biased_wheels(0.0);
        let (adaptive, fusion) = biased_wheels(10.0);
        assert!(plain.measured_drift().iter().all(Option::is_none));
        let drift = fusion.measured_drift();
        let (vio, wheels) = (drift[0].expect("measured"), drift[1].expect("measured"));
        assert!(vio.1 < 0.1, "vio {vio:?}");
        assert!((3.5..6.0).contains(&wheels.1), "wheels {wheels:?}");
        // The VIO keeps its model; the wheels are weighed by what was measured.
        assert_eq!(fusion.effective_noise(0), OdometryNoise::VIO);
        assert!(fusion.effective_noise(1).sigma_yaw_deg_per_m > 3.5);
        assert!(
            adaptive < 0.5 * fixed,
            "adaptive {adaptive}, fixed model {fixed}"
        );
    }

    #[test]
    fn the_source_check_drops_a_runaway_vio_that_the_wheels_and_fixes_contradict() {
        let (without, plain) = runaway_vio(0.0, 0..0, None);
        let (with, checked) = runaway_vio(1.0, 0..0, None);
        assert!(without > 0.1, "without the check: {without}");
        assert!(with < 0.05, "with the check: {with}");
        assert_eq!(plain.excluded_edges(), &[0, 0]);
        assert!(checked.excluded_edges()[0] > 0);
        assert_eq!(checked.excluded_edges()[1], 0);
        assert_eq!(checked.suspect_sources(), &[true, false]);
    }

    #[test]
    fn a_runaway_source_stays_out_after_a_gap_longer_than_the_check_window() {
        // No fixes for 2 s (people in front of the camera): the first fix
        // after the gap has no earlier one within the 1 s window, so the
        // VIO cannot be checked there; it must stay out, not be handed the
        // prediction back until the next fix.
        let (worst, fusion) = runaway_vio(1.0, 160..200, None);
        assert!(worst < 0.05, "after the gap: {worst}");
        assert_eq!(fusion.suspect_sources(), &[true, false]);
    }

    #[test]
    fn a_runaway_source_stays_out_past_a_fix_that_every_source_disagrees_with() {
        // One fix 1 m off (a wrong match): the wheels disagree with it too,
        // so it says nothing about the sources and the VIO must stay out
        // (the poses until the next fix, pulled by the bad one, are not
        // scored).
        let (worst, fusion) = runaway_vio(1.0, 0..0, Some(200));
        assert!(worst < 0.05, "after the outlier: {worst}");
        assert_eq!(fusion.suspect_sources(), &[true, false]);
    }

    #[test]
    fn fixes_move_as_one_source_needs_one_source_for_every_pair() {
        // The fixes walk 0.1 m per step; source 0 runs off (0.3 m per step),
        // source 1 follows them; a source with no pose cannot vouch.
        let fix = |i: usize| pose(0.1 * i as f64, 0.0, 0.0, 0.0);
        let odom = |i: usize, step: f64| pose(step * i as f64, 1.0, 0.0, 0.0);
        let fixes: Vec<(i64, SE3, Vec<Option<SE3>>)> = (0..3)
            .map(|i| {
                (
                    i as i64,
                    fix(i),
                    vec![Some(odom(i, 0.3)), Some(odom(i, 0.1))],
                )
            })
            .collect();
        assert!(fixes_move_as_one_source(&fixes, 0.05, 3.0));
        let mut runaway_only = fixes.clone();
        for (_, _, sources) in &mut runaway_only {
            sources[1] = None;
        }
        assert!(!fixes_move_as_one_source(&runaway_only, 0.05, 3.0));
        // One fix 1 m off breaks the run for every source.
        let mut outlier = fixes;
        outlier[1].1.translation.y += 1.0;
        assert!(!fixes_move_as_one_source(&outlier, 0.05, 3.0));
    }

    #[test]
    fn a_speed_cap_leaves_out_a_runaway_source_before_a_second_fix() {
        // One fix at the start; the body drives at 0.5 m/s; from 5 s the VIO
        // reports 10 m/s. No second fix can show it, but the cap can.
        let worst = |max_speed_m_s: f64| {
            let mut fusion = MapFusion::new(MapFusionConfig {
                sources: vec![OdometryNoise::VIO, OdometryNoise::WHEEL],
                source_check_window_s: 1.0,
                max_speed_m_s,
                ..MapFusionConfig::default()
            });
            let truth = |t: f64| pose(0.5 * t, 0.0, 0.0, 0.0);
            let wheel_frame = pose(-3.0, 4.0, 0.0, -1.2);
            let vio_x = |t: f64| 0.5 * t.min(5.0) + 10.0 * (t - 5.0).max(0.0);
            let mut worst: f64 = 0.0;
            for index in 0..200 {
                let t = index as f64 * 0.05;
                let poses = [
                    Some(pose(vio_x(t), 0.0, 0.0, 0.0)),
                    Some(wheel_frame.compose(&truth(t))),
                ];
                let stamp = index as i64 * 50_000_000;
                if index == 0 {
                    fusion.add_fix(stamp, &truth(t), &poses);
                } else {
                    fusion.observe(stamp, &poses);
                }
                let estimate = fusion.map_from_body(&poses).expect("set");
                worst = worst.max((estimate.translation - truth(t).translation).norm());
            }
            (worst, fusion.suspect_sources().to_vec())
        };
        let (without, _) = worst(0.0);
        let (with, suspect) = worst(2.0);
        assert!(without > 1.0, "without the cap: {without}");
        assert!(with < 0.05, "with the cap: {with}");
        assert_eq!(suspect, vec![true, false]);
    }

    #[test]
    fn the_source_check_keeps_sound_sources_and_a_lone_one() {
        // Exact sources: nothing is left out.
        let mut fusion = MapFusion::new(MapFusionConfig {
            sources: vec![OdometryNoise::VIO, OdometryNoise::WHEEL],
            source_check_window_s: 1.0,
            ..MapFusionConfig::default()
        });
        let wheel_frame = pose(-3.0, 4.0, 0.0, -1.2);
        let odom = map_from_odom().inverse();
        for index in 0..200 {
            let poses = [
                Some(odom.compose(&truth(index))),
                Some(wheel_frame.compose(&truth(index))),
            ];
            fusion.observe(index as i64 * 50_000_000, &poses);
            if index % 10 == 0 {
                fusion.add_fix(index as i64 * 50_000_000, &truth(index), &poses);
            }
        }
        assert_eq!(fusion.excluded_edges(), &[0, 0]);
        // One source that disagrees is still the only one: kept.
        let mut lone = MapFusion::new(MapFusionConfig {
            source_check_window_s: 1.0,
            ..MapFusionConfig::default()
        });
        for index in 0..60 {
            let mut odom_pose = odom.compose(&truth(index));
            odom_pose.translation *= 3.0;
            let poses = [Some(odom_pose)];
            lone.observe(index as i64 * 50_000_000, &poses);
            if index % 10 == 0 {
                lone.add_fix(index as i64 * 50_000_000, &truth(index), &poses);
            }
        }
        assert_eq!(lone.excluded_edges(), &[0]);
    }

    #[test]
    fn block_tridiagonal_solve_matches_dense() {
        let n = 5;
        let mut diagonal = Vec::new();
        let mut off = Vec::new();
        let mut gradient = Vec::new();
        for i in 0..n {
            let mut d = Matrix4::identity() * (4.0 + i as f64);
            d[(0, 1)] = 0.3;
            d[(1, 0)] = 0.3;
            diagonal.push(d);
            gradient.push(Vector4::new(i as f64, 1.0, -2.0, 0.5));
            if i + 1 < n {
                off.push(Matrix4::from_fn(|r, c| 0.1 * (r as f64 - c as f64 + 1.0)));
            }
        }
        let x = solve_block_tridiagonal(&diagonal, &off, &gradient).expect("solves");
        let mut dense = nalgebra::DMatrix::zeros(4 * n, 4 * n);
        let mut rhs = nalgebra::DVector::zeros(4 * n);
        for i in 0..n {
            dense
                .view_mut((4 * i, 4 * i), (4, 4))
                .copy_from(&diagonal[i]);
            rhs.rows_mut(4 * i, 4).copy_from(&gradient[i]);
            if i + 1 < n {
                dense
                    .view_mut((4 * i, 4 * i + 4), (4, 4))
                    .copy_from(&off[i]);
                dense
                    .view_mut((4 * i + 4, 4 * i), (4, 4))
                    .copy_from(&off[i].transpose());
            }
        }
        let expected = dense.lu().solve(&rhs).expect("solves");
        for (i, xi) in x.iter().enumerate() {
            assert!((xi - expected.rows(4 * i, 4)).norm() < 1e-9);
        }
    }

    #[test]
    fn fixes_agree_when_one_source_moved_as_they_did() {
        let a = SE3::new(
            UnitQuaternion::from_euler_angles(0.0, 0.0, 0.4),
            Vector3::new(1.0, 2.0, 0.0),
        );
        let step = SE3::new(
            UnitQuaternion::from_euler_angles(0.0, 0.0, 0.1),
            Vector3::new(0.5, 0.0, 0.0),
        );
        let b = a.compose(&step);
        let good = SE3::new(
            UnitQuaternion::from_euler_angles(0.0, 0.0, -1.0),
            Vector3::new(5.0, 0.0, 0.0),
        );
        let runaway = good.compose(&SE3::new(step.rotation, step.translation * 3.0));
        let a_sources = [Some(good.clone()), Some(good.clone())];
        // The second source moved as the fixes did; the first ran off.
        let b_sources = [Some(runaway.clone()), Some(good.compose(&step))];
        assert!(fixes_agree_under_a_source(
            &a, &a_sources, &b, &b_sources, 0.05, 0.1, 3.0
        ));
        let b_sources = [Some(runaway), None];
        assert!(!fixes_agree_under_a_source(
            &a, &a_sources, &b, &b_sources, 0.05, 0.1, 3.0
        ));
    }
}
