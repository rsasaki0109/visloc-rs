//! A 4-DoF pose graph over the keyframes (position and yaw; roll and pitch
//! stay the VIO's, since gravity makes them observable), as VINS-Mono
//! closes loops. It is cheap enough to solve on every accepted loop, so a
//! loop corrects the live pose at once rather than when the next global BA
//! merges.
//!
//! The nodes are the keyframes' VIO poses `T_w_i` (z up). Consecutive
//! keyframes are joined by their VIO relative motion, loops by a measured
//! relative pose `T_il_ir`. The solve is linear in two stages: the yaws
//! (each edge says `yaw_j - yaw_i = d`), then, with the yaws fixed, the
//! positions (each edge says `p_j - p_i = Rz(yaw_i) d`). Both are weighted
//! least squares on the same graph Laplacian, solved by conjugate gradients
//! with the first keyframe held fixed. The chain of consecutive keyframes
//! alone, which has a closed-form solution, preconditions them, so they take
//! about as many iterations as there are loops, however long the chain.
//! Loops that disagree with the solved graph are dropped and the graph solved again.
//!
//! A keyframe can also carry an absolute pose measurement in the VIO world
//! ([`PosePrior`]: where another robot's map puts it, say). With the first
//! keyframe fixed, that is an edge from the first keyframe with the
//! prior's own noise, so the same solve takes it, and drops it the same way
//! when it disagrees by more than three of its sigmas. Its weight can be
//! raised past that noise ([`PoseGraphConfig::prior_sigma_scale`]) without
//! tightening the gate, and the loops' lowered without widening theirs
//! ([`PoseGraphConfig::loop_sigma_scale`]).

use std::collections::BTreeMap;

use nalgebra::{UnitQuaternion, Vector3};
use visloc_core::geometry::SE3;

/// A measured relative pose between two keyframes, `T_il_ir`.
#[derive(Debug, Clone)]
pub struct LoopEdge {
    pub left: u64,
    pub right: u64,
    pub relative: SE3,
}

/// An absolute pose measurement `T_w_i` of one keyframe in the VIO world,
/// with its own position (m) and yaw (rad) noise.
#[derive(Debug, Clone)]
pub struct PosePrior {
    pub keyframe: u64,
    pub pose: SE3,
    pub position_sigma: f64,
    pub yaw_sigma: f64,
}

/// Standard deviations of the edges, and the loop outlier gates.
#[derive(Debug, Clone, Copy)]
pub struct PoseGraphConfig {
    /// Yaw noise of one VIO edge between consecutive keyframes (rad).
    pub odometry_yaw_sigma: f64,
    /// Position noise of one VIO edge (m).
    pub odometry_position_sigma: f64,
    /// Yaw noise of a loop measurement (rad).
    pub loop_yaw_sigma: f64,
    /// Position noise of a loop measurement (m).
    pub loop_position_sigma: f64,
    /// A loop whose yaw residual after the solve exceeds this is dropped (rad).
    pub max_loop_yaw_residual: f64,
    /// A loop whose position residual after the solve exceeds this is dropped (m).
    pub max_loop_position_residual: f64,
    /// A loop whose measured rotation is off the VIO's by more than this in
    /// roll and pitch is left out (rad). Gravity keeps the VIO's roll and
    /// pitch from drifting, so what they differ by is the loop's own error,
    /// and a loop that is off in tilt is off in yaw and position as well.
    /// Infinite by default; set it to a few times the VIO's own tilt error.
    pub max_loop_tilt: f64,
    /// A loop whose measured yaw change is off the VIO's by more than this is
    /// left out (rad). Unlike roll and pitch the VIO's yaw drifts, so this
    /// suits a VIO that drifts less over the whole run than a loop's own yaw
    /// error, about a degree where it matches points tens of metres away.
    /// Infinite by default; set it well above the VIO's drift in yaw.
    pub max_loop_yaw: f64,
    /// A loop is weighted as if its sigmas were this times
    /// [`Self::loop_yaw_sigma`] and [`Self::loop_position_sigma`], with the
    /// gates left as they are. Loops of one keyframe share their errors, so
    /// several of them pull harder than they should; above 1 they pull less.
    pub loop_sigma_scale: f64,
    /// A prior is weighted as if its sigmas were this times its own, and
    /// still dropped past three of its own. The VIO edges' noise is kept
    /// tight so false loops are dropped, which leaves a prior at its own
    /// noise correcting a metre of drift over hundreds of keyframes only
    /// partly; below 1 it corrects more of it.
    pub prior_sigma_scale: f64,
    /// Solve and drop rounds.
    pub rounds: usize,
}

impl Default for PoseGraphConfig {
    fn default() -> Self {
        Self {
            odometry_yaw_sigma: 0.2_f64.to_radians(),
            odometry_position_sigma: 0.01,
            // A loop's relative pose is a rigid fit of two keyframes' stereo
            // points: on RNE example 165's 6 cm stereo pair its error against
            // the truth had a median of 2.4 degrees and 0.27 m.
            loop_yaw_sigma: 1.0_f64.to_radians(),
            loop_position_sigma: 0.2,
            max_loop_yaw_residual: 3.0_f64.to_radians(),
            max_loop_position_residual: 0.6,
            max_loop_tilt: f64::INFINITY,
            max_loop_yaw: f64::INFINITY,
            loop_sigma_scale: 1.0,
            prior_sigma_scale: 1.0,
            rounds: 8,
        }
    }
}

/// The solved graph: corrected keyframe poses and which loops were kept.
#[derive(Debug, Clone)]
pub struct PoseGraphSolution {
    pub poses: BTreeMap<u64, SE3>,
    pub loops_used: usize,
    pub loops_dropped: usize,
    pub priors_used: usize,
    pub priors_dropped: usize,
}

fn yaw_of(rotation: &UnitQuaternion<f64>) -> f64 {
    rotation.euler_angles().2
}

fn wrap(angle: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    angle - two_pi * ((angle + std::f64::consts::PI) / two_pi).floor()
}

fn rz(yaw: f64) -> UnitQuaternion<f64> {
    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw)
}

/// One edge of the linear problems: nodes `i -> j`, the measured yaw change,
/// the measured position change in node `i`'s yaw frame, and weights.
struct Edge {
    i: usize,
    j: usize,
    yaw: f64,
    position: Vector3<f64>,
    yaw_weight: f64,
    position_weight: f64,
    /// The residuals past which the edge is dropped (loops and priors).
    max_yaw_residual: f64,
    max_position_residual: f64,
}

/// Below this squared distance from the solution (in sigmas of the whole
/// graph, `(x - x*)^T L (x - x*)` as the chain weighs it) the solve is done.
const SOLVED: f64 = 1e-12;

/// Solves `L x = b` for the graph Laplacian `L` of `edges` (node 0 fixed at
/// `x0`), by conjugate gradients. `values` gives each edge's measured
/// difference `x_j - x_i`. The first `nodes - 1` edges must be the chain
/// `k -> k + 1` in order.
///
/// The preconditioner is the Laplacian of that chain. Each other edge adds
/// one direction to it, so the iterations are bounded by their number plus
/// one but for rounding. (A diagonal preconditioner takes about as many as
/// there are nodes, and its residual looks small long before the solution is
/// near: errors along a chain are smooth.)
fn solve_laplacian(
    nodes: usize,
    edges: &[Edge],
    weight: impl Fn(&Edge) -> f64,
    values: &[f64],
    x0: f64,
    start: &[f64],
) -> Vec<f64> {
    // Unknowns are nodes 1..n; node 0 is fixed.
    let n = nodes;
    debug_assert!(edges[..n - 1]
        .iter()
        .enumerate()
        .all(|(k, e)| (e.i, e.j) == (k, k + 1)));
    let mut x = start.to_vec();
    x[0] = x0;
    let apply = |x: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0; n];
        for edge in edges {
            let flow = weight(edge) * (x[edge.j] - x[edge.i]);
            y[edge.j] += flow;
            y[edge.i] -= flow;
        }
        y[0] = 0.0;
        y
    };
    // The residual b - L x, edge by edge: w (d - (x_j - x_i)) to j, minus it
    // to i.
    let mut r = vec![0.0; n];
    for (edge, &d) in edges.iter().zip(values) {
        let flow = weight(edge) * (d - (x[edge.j] - x[edge.i]));
        r[edge.j] += flow;
        r[edge.i] -= flow;
    }
    r[0] = 0.0;
    // Solves the chain alone for z: the edge into node k carries all of the
    // residual from k on, and z steps by that over the edge's weight.
    let precondition = |r: &[f64]| -> Vec<f64> {
        let mut z = vec![0.0; n];
        let mut flow = 0.0;
        for k in (1..n).rev() {
            flow += r[k];
            z[k] = flow / weight(&edges[k - 1]);
        }
        for k in 1..n {
            z[k] += z[k - 1];
        }
        z
    };
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz_old: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    for _ in 0..(4 * n).max(50) {
        if rz_old <= SOLVED {
            break;
        }
        let ap = apply(&p);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap <= 0.0 {
            break;
        }
        let alpha = rz_old / pap;
        for k in 1..n {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        z = precondition(&r);
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz_old;
        for k in 1..n {
            p[k] = z[k] + beta * p[k];
        }
        rz_old = rz_new;
    }
    x
}

/// Solves the graph over `vio` (keyframe id -> VIO pose `T_w_i`, in id
/// order) with `loops`. Loops naming a keyframe not in `vio` are ignored.
/// The first keyframe keeps its VIO pose.
pub fn solve(
    vio: &BTreeMap<u64, SE3>,
    loops: &[LoopEdge],
    config: &PoseGraphConfig,
) -> PoseGraphSolution {
    solve_with_priors(vio, loops, &[], config)
}

/// [`solve`] with absolute pose measurements of keyframes as well. Priors
/// naming the first keyframe or one not in `vio` are ignored.
pub fn solve_with_priors(
    vio: &BTreeMap<u64, SE3>,
    loops: &[LoopEdge],
    priors: &[PosePrior],
    config: &PoseGraphConfig,
) -> PoseGraphSolution {
    let ids: Vec<u64> = vio.keys().copied().collect();
    let poses: Vec<&SE3> = vio.values().collect();
    let n = ids.len();
    if n < 2 {
        return PoseGraphSolution {
            poses: vio.clone(),
            loops_used: 0,
            loops_dropped: 0,
            priors_used: 0,
            priors_dropped: 0,
        };
    }
    let index: BTreeMap<u64, usize> = ids.iter().enumerate().map(|(k, &id)| (id, k)).collect();
    let yaws: Vec<f64> = poses.iter().map(|p| yaw_of(&p.rotation)).collect();
    // Each pose's rotation without its yaw (the VIO's tilt), kept as is.
    let tilts: Vec<UnitQuaternion<f64>> = poses
        .iter()
        .zip(&yaws)
        .map(|(p, &yaw)| rz(-yaw) * p.rotation)
        .collect();

    let odometry_yaw_weight = config.odometry_yaw_sigma.powi(-2);
    let odometry_position_weight = config.odometry_position_sigma.powi(-2);
    let loop_yaw_weight = (config.loop_sigma_scale * config.loop_yaw_sigma).powi(-2);
    let loop_position_weight = (config.loop_sigma_scale * config.loop_position_sigma).powi(-2);

    let mut edges = Vec::with_capacity(n + loops.len());
    for k in 0..n - 1 {
        let (a, b) = (poses[k], poses[k + 1]);
        edges.push(Edge {
            i: k,
            j: k + 1,
            yaw: wrap(yaws[k + 1] - yaws[k]),
            position: rz(-yaws[k]) * (b.translation - a.translation),
            yaw_weight: odometry_yaw_weight,
            position_weight: odometry_position_weight,
            max_yaw_residual: f64::INFINITY,
            max_position_residual: f64::INFINITY,
        });
    }
    let odometry_edges = edges.len();
    // Unwrapped VIO yaws: the odometry chain's, and the starting point.
    let mut start_yaw = vec![yaws[0]; n];
    for k in 1..n {
        start_yaw[k] = start_yaw[k - 1] + edges[k - 1].yaw;
    }
    let mut left_out = 0;
    for edge in loops {
        let (Some(&i), Some(&j)) = (index.get(&edge.left), index.get(&edge.right)) else {
            continue;
        };
        if i == j {
            continue;
        }
        // The right pose the loop implies with the left one's VIO tilt:
        // R_r = R_l * R_lr, p_r = p_l + R_l * t_lr.
        let left = poses[i];
        let implied_rotation = left.rotation * edge.relative.rotation;
        let error = (implied_rotation * poses[j].rotation.inverse()).scaled_axis();
        if error.xy().norm() > config.max_loop_tilt {
            left_out += 1;
            continue;
        }
        // Measured yaw change, unwrapped against the VIO's (which may have
        // turned more than once between the two).
        let vio_change = start_yaw[j] - start_yaw[i];
        let yaw_off = wrap(yaw_of(&implied_rotation) - yaws[i] - vio_change);
        if yaw_off.abs() > config.max_loop_yaw {
            left_out += 1;
            continue;
        }
        let measured = vio_change + yaw_off;
        edges.push(Edge {
            i,
            j,
            yaw: measured,
            // In node i's yaw frame: Rz(yaw_i)^T R_l t_lr = tilt_i t_lr.
            position: tilts[i] * edge.relative.translation,
            yaw_weight: loop_yaw_weight,
            position_weight: loop_position_weight,
            max_yaw_residual: config.max_loop_yaw_residual,
            max_position_residual: config.max_loop_position_residual,
        });
    }
    let loop_edges = edges.len();
    for prior in priors {
        let Some(&j) = index.get(&prior.keyframe) else {
            continue;
        };
        if j == 0 {
            continue;
        }
        // An edge from the first keyframe, which is held at its VIO pose:
        // its yaw change and its position change in that keyframe's yaw.
        let vio_change = start_yaw[j] - start_yaw[0];
        let measured = vio_change + wrap(yaw_of(&prior.pose.rotation) - yaws[0] - vio_change);
        edges.push(Edge {
            i: 0,
            j,
            yaw: measured,
            position: rz(-yaws[0]) * (prior.pose.translation - poses[0].translation),
            yaw_weight: (config.prior_sigma_scale * prior.yaw_sigma).powi(-2),
            position_weight: (config.prior_sigma_scale * prior.position_sigma).powi(-2),
            max_yaw_residual: 3.0 * prior.yaw_sigma,
            max_position_residual: 3.0 * prior.position_sigma,
        });
    }

    let mut active = vec![true; edges.len()];
    let mut solved_yaw = start_yaw.clone();
    let mut solved_position: Vec<Vector3<f64>> = poses.iter().map(|p| p.translation).collect();
    for round in 0..config.rounds.max(1) {
        let current: Vec<Edge> = edges
            .iter()
            .zip(&active)
            .filter(|(_, &on)| on)
            .map(|(e, _)| Edge {
                i: e.i,
                j: e.j,
                yaw: e.yaw,
                position: e.position,
                yaw_weight: e.yaw_weight,
                position_weight: e.position_weight,
                max_yaw_residual: e.max_yaw_residual,
                max_position_residual: e.max_position_residual,
            })
            .collect();
        let yaw_values: Vec<f64> = current.iter().map(|e| e.yaw).collect();
        solved_yaw = solve_laplacian(
            n,
            &current,
            |e| e.yaw_weight,
            &yaw_values,
            start_yaw[0],
            &start_yaw,
        );
        let mut axes = [Vec::new(), Vec::new(), Vec::new()];
        for e in &current {
            let delta = rz(solved_yaw[e.i]) * e.position;
            for (axis, values) in axes.iter_mut().enumerate() {
                values.push(delta[axis]);
            }
        }
        let mut coordinates = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for (axis, values) in axes.iter().enumerate() {
            let start: Vec<f64> = solved_position.iter().map(|p| p[axis]).collect();
            coordinates[axis] = solve_laplacian(
                n,
                &current,
                |e| e.position_weight,
                values,
                poses[0].translation[axis],
                &start,
            );
        }
        solved_position = (0..n)
            .map(|k| Vector3::new(coordinates[0][k], coordinates[1][k], coordinates[2][k]))
            .collect();
        if round + 1 == config.rounds.max(1) {
            break;
        }
        // Drop the loops that disagree with the solution most. A false loop
        // drags the solution, so true loops near it can cross the gates
        // too: only the worst third of those over the gates go this round.
        let excess: Vec<(usize, f64)> = edges
            .iter()
            .enumerate()
            .skip(odometry_edges)
            .filter(|(k, _)| active[*k])
            .map(|(k, edge)| {
                let yaw_residual = wrap(solved_yaw[edge.j] - solved_yaw[edge.i] - edge.yaw).abs();
                let position_residual = (solved_position[edge.j]
                    - solved_position[edge.i]
                    - rz(solved_yaw[edge.i]) * edge.position)
                    .norm();
                let ratio = (yaw_residual / edge.max_yaw_residual)
                    .max(position_residual / edge.max_position_residual);
                (k, ratio)
            })
            .filter(|(_, ratio)| *ratio > 1.0)
            .collect();
        if excess.is_empty() {
            break;
        }
        let mut excess = excess;
        excess.sort_by(|a, b| b.1.total_cmp(&a.1));
        let drop = excess.len().div_ceil(3);
        for &(k, _) in &excess[..drop] {
            active[k] = false;
        }
    }
    let loops_total = loop_edges - odometry_edges;
    let loops_used = active[odometry_edges..loop_edges]
        .iter()
        .filter(|&&on| on)
        .count();
    let priors_total = edges.len() - loop_edges;
    let priors_used = active[loop_edges..].iter().filter(|&&on| on).count();
    let solved = (0..n)
        .map(|k| {
            (
                ids[k],
                SE3 {
                    rotation: rz(solved_yaw[k]) * tilts[k],
                    translation: solved_position[k],
                },
            )
        })
        .collect();
    PoseGraphSolution {
        poses: solved,
        loops_used,
        loops_dropped: loops_total - loops_used + left_out,
        priors_used,
        priors_dropped: priors_total - priors_used,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(x: f64, y: f64, yaw: f64) -> SE3 {
        SE3 {
            rotation: rz(yaw),
            translation: Vector3::new(x, y, 0.0),
        }
    }

    /// A square loop driven with a yaw drift: the loop back to the start
    /// pulls the end onto the start again.
    #[test]
    fn a_loop_removes_yaw_drift() {
        // Truth: 40 keyframes round a 4 m square, back to the start.
        let mut truth = Vec::new();
        for k in 0..=40 {
            let s = k as f64 * 0.4;
            let (x, y, yaw) = match (s / 4.0).floor() as i32 {
                0 => (s, 0.0, 0.0),
                1 => (4.0, s - 4.0, std::f64::consts::FRAC_PI_2),
                2 => (12.0 - s, 4.0, std::f64::consts::PI),
                _ => (0.0, 16.0 - s, -std::f64::consts::FRAC_PI_2),
            };
            truth.push(pose(x, y, yaw));
        }
        // VIO: each step's heading drifts by 0.1 degrees more.
        let drift = 0.3_f64.to_radians();
        let mut vio = BTreeMap::new();
        let mut current = truth[0].clone();
        vio.insert(0, current.clone());
        for k in 1..truth.len() {
            let step = truth[k - 1].inverse().compose(&truth[k]);
            let step = SE3 {
                rotation: rz(drift) * step.rotation,
                translation: step.translation,
            };
            current = current.compose(&step);
            vio.insert(k as u64, current.clone());
        }
        let end = truth.len() as u64 - 1;
        let before = (vio[&end].translation - truth[end as usize].translation).norm();
        assert!(before > 0.2, "the drift should be visible: {before}");
        // The loop: the last keyframe is at the first one.
        let loops = [LoopEdge {
            left: 0,
            right: end,
            relative: truth[0].inverse().compose(&truth[end as usize]),
        }];
        // The loop here is exact: weigh it as an accurate one.
        let config = PoseGraphConfig {
            loop_yaw_sigma: 0.2_f64.to_radians(),
            loop_position_sigma: 0.01,
            ..PoseGraphConfig::default()
        };
        let solution = solve(&vio, &loops, &config);
        assert_eq!(solution.loops_used, 1);
        let after = (solution.poses[&end].translation - truth[end as usize].translation).norm();
        assert!(after < 0.05, "end error {after} (was {before})");
        // One loop against 40 odometry edges: weighted least squares leaves
        // part of the yaw drift, as it should, but most goes.
        let yaw_error =
            |p: &SE3| wrap(yaw_of(&p.rotation) - yaw_of(&truth[end as usize].rotation)).abs();
        let (yaw_before, yaw_after) = (yaw_error(&vio[&end]), yaw_error(&solution.poses[&end]));
        assert!(
            yaw_after < 0.2 * yaw_before,
            "yaw error {yaw_after} (was {yaw_before})"
        );
        // The first keyframe is held.
        assert!((solution.poses[&0].translation - vio[&0].translation).norm() < 1e-9);
    }

    /// A loop that contradicts the rest by a metre is dropped.
    #[test]
    fn a_false_loop_is_dropped() {
        let mut vio = BTreeMap::new();
        for k in 0..30 {
            vio.insert(k, pose(k as f64 * 0.2, 0.0, 0.0));
        }
        let truth_loop = LoopEdge {
            left: 0,
            right: 29,
            relative: vio[&0].inverse().compose(&vio[&29]),
        };
        let false_loop = LoopEdge {
            left: 5,
            right: 25,
            relative: pose(4.0 - 1.0, 1.0, 0.3),
        };
        let solution = solve(&vio, &[truth_loop, false_loop], &PoseGraphConfig::default());
        assert_eq!(solution.loops_used, 1);
        assert_eq!(solution.loops_dropped, 1);
        for (id, p) in &solution.poses {
            assert!(
                (p.translation - vio[id].translation).norm() < 0.02,
                "keyframe {id} moved"
            );
        }
    }

    /// A prior on a drifted keyframe pulls it, and those around it, back;
    /// one that disagrees by metres is dropped.
    #[test]
    fn a_prior_corrects_drift_and_a_false_one_is_dropped() {
        // Truth: a straight line along x; the VIO drifts 1 cm sideways a
        // keyframe.
        let mut vio = BTreeMap::new();
        for k in 0..50 {
            vio.insert(k, pose(k as f64 * 0.5, k as f64 * 0.01, 0.0));
        }
        let truth = |k: u64| pose(k as f64 * 0.5, 0.0, 0.0);
        let prior = |k: u64, p: SE3| PosePrior {
            keyframe: k,
            pose: p,
            position_sigma: 0.05,
            yaw_sigma: 1.0_f64.to_radians(),
        };
        // Odometry noise to match the drift (the default, 1 cm a keyframe,
        // is for keyframes a few centimetres apart).
        let config = PoseGraphConfig {
            odometry_position_sigma: 0.02,
            ..PoseGraphConfig::default()
        };
        let solution = solve_with_priors(&vio, &[], &[prior(40, truth(40))], &config);
        assert_eq!((solution.priors_used, solution.priors_dropped), (1, 0));
        let error = |k: u64| (solution.poses[&k].translation - truth(k).translation).norm();
        assert!(error(40) < 0.08, "prior keyframe error {}", error(40));
        // The keyframes after it keep their VIO motion from it.
        assert!(error(49) < 0.15, "last keyframe error {}", error(49));
        assert!(
            (solution.poses[&0].translation - vio[&0].translation).norm() < 1e-9,
            "the first keyframe is held"
        );

        let wrong = pose(20.0, 5.0, 0.0);
        let solution = solve_with_priors(
            &vio,
            &[],
            &[prior(40, truth(40)), prior(30, truth(30)), prior(35, wrong)],
            &config,
        );
        assert_eq!((solution.priors_used, solution.priors_dropped), (2, 1));
        assert!((solution.poses[&35].translation - truth(35).translation).norm() < 0.1);
    }

    /// With the VIO edges at their tight default, a prior at its own noise
    /// takes back part of the drift; weighted at a quarter of it, most of it,
    /// and a false one is still dropped.
    #[test]
    fn a_scaled_prior_corrects_more_of_the_drift() {
        // 400 keyframes drifting 3 mm sideways each: 1.2 m at the end.
        let mut vio = BTreeMap::new();
        for k in 0..400 {
            vio.insert(k, pose(k as f64 * 0.5, k as f64 * 0.003, 0.0));
        }
        let truth = |k: u64| pose(k as f64 * 0.5, 0.0, 0.0);
        let prior = |k: u64, p: SE3| PosePrior {
            keyframe: k,
            pose: p,
            position_sigma: 0.25,
            yaw_sigma: 2.0_f64.to_radians(),
        };
        let error = |config: &PoseGraphConfig| {
            let solution = solve_with_priors(&vio, &[], &[prior(399, truth(399))], config);
            assert_eq!((solution.priors_used, solution.priors_dropped), (1, 0));
            (solution.poses[&399].translation - truth(399).translation).norm()
        };
        let own = error(&PoseGraphConfig::default());
        let scaled = PoseGraphConfig {
            prior_sigma_scale: 0.25,
            ..PoseGraphConfig::default()
        };
        assert!(own > 0.4, "at its own noise the error is {own}");
        assert!(error(&scaled) < 0.15, "scaled error {}", error(&scaled));

        let wrong = pose(150.0, 5.0, 0.0);
        let solution = solve_with_priors(
            &vio,
            &[],
            &[prior(399, truth(399)), prior(300, wrong)],
            &scaled,
        );
        assert_eq!((solution.priors_used, solution.priors_dropped), (1, 1));
    }

    /// A flight of 1000 keyframes that curves, drifts and comes back twice:
    /// the solve goes all the way to the least squares solution. (With a
    /// diagonal preconditioner it stopped short, up to 0.8 m on the graphs
    /// of a flight with 500 keyframes and more.)
    #[test]
    fn a_long_graph_is_solved_fully() {
        let n = 1000;
        let node = |k: usize| {
            let a = k as f64 * std::f64::consts::TAU / 450.0;
            Vector3::new(40.0 * a.cos(), 25.0 * a.sin(), 0.01 * k as f64)
        };
        let mut edges: Vec<Edge> = (0..n - 1)
            .map(|k| (k, k + 1, 0.01, 0.002))
            .chain([
                (20, 470, 0.2, 0.9),
                (35, 480, 0.2, -0.4),
                (300, 750, 0.2, 1.1),
            ])
            .chain([(0, 600, 0.05, -1.3), (0, 990, 0.05, 0.7)])
            .map(|(i, j, sigma, error)| Edge {
                i,
                j,
                yaw: 0.0,
                position: node(j) - node(i) + Vector3::new(error, 0.0, 0.0),
                yaw_weight: 0.0,
                position_weight: f64::powi(sigma, -2),
                max_yaw_residual: f64::INFINITY,
                max_position_residual: f64::INFINITY,
            })
            .collect();
        // Chain edges of different weights, as a gap in the keyframes would be.
        edges[500].position_weight *= 0.01;
        let values: Vec<f64> = edges.iter().map(|e| e.position.x).collect();
        let solved = |start: Vec<f64>| {
            solve_laplacian(n, &edges, |e| e.position_weight, &values, 0.0, &start)
        };
        // The dense normal equations over nodes 1.. .
        let mut a = nalgebra::DMatrix::<f64>::zeros(n - 1, n - 1);
        let mut b = nalgebra::DVector::<f64>::zeros(n - 1);
        for (e, d) in edges.iter().zip(&values) {
            let w = e.position_weight;
            a[(e.j - 1, e.j - 1)] += w;
            b[e.j - 1] += w * d;
            if e.i > 0 {
                a[(e.i - 1, e.i - 1)] += w;
                a[(e.i - 1, e.j - 1)] -= w;
                a[(e.j - 1, e.i - 1)] -= w;
                b[e.i - 1] -= w * d;
            }
        }
        let exact = a.cholesky().expect("positive definite").solve(&b);
        for start in [vec![0.0; n], (0..n).map(|k| 0.05 * k as f64).collect()] {
            let x = solved(start);
            let worst = (1..n)
                .map(|k| (x[k] - exact[k - 1]).abs())
                .fold(0.0, f64::max);
            assert!(worst < 1e-6, "{worst} m from the solution");
        }
    }

    /// Loops weighted at twice their noise pull half as hard or so, and the
    /// gate stays: a loop just inside it is still used, one past it dropped.
    #[test]
    fn a_scaled_loop_pulls_less_through_the_same_gate() {
        let mut vio = BTreeMap::new();
        for k in 0..400 {
            vio.insert(k, pose(k as f64 * 0.5, 0.0, 0.0));
        }
        let off = |k: u64, y: f64| LoopEdge {
            left: 0,
            right: k,
            relative: pose(k as f64 * 0.5, y, 0.0),
        };
        let scaled = PoseGraphConfig {
            loop_sigma_scale: 2.0,
            ..PoseGraphConfig::default()
        };
        let moved = |config: &PoseGraphConfig| {
            let solution = solve(&vio, &[off(399, 0.5)], config);
            assert_eq!(solution.loops_used, 1);
            solution.poses[&399].translation.y
        };
        let (full, less) = (moved(&PoseGraphConfig::default()), moved(&scaled));
        // Chain variance 399 * 0.01^2, loop variance 0.2^2 and 0.4^2.
        assert!((full - 0.5 * 0.0399 / 0.0799).abs() < 1e-3, "{full}");
        assert!((less - 0.5 * 0.0399 / 0.1999).abs() < 1e-3, "{less}");
        assert_eq!(solve(&vio, &[off(399, 0.9)], &scaled).loops_used, 0);
    }

    /// A loop is left out for its roll or pitch, not for its yaw, which the
    /// VIO may well have wrong.
    #[test]
    fn a_loop_off_in_tilt_is_left_out() {
        let vio: BTreeMap<u64, SE3> = (0..50)
            .map(|k| (k, pose(k as f64 * 0.5, 0.0, 0.0)))
            .collect();
        let used = |roll: f64, yaw: f64, max_loop_tilt: f64| {
            let edge = LoopEdge {
                left: 0,
                right: 49,
                relative: SE3::new(
                    UnitQuaternion::from_euler_angles(roll, 0.0, yaw),
                    Vector3::new(24.5, 0.0, 0.0),
                ),
            };
            let config = PoseGraphConfig {
                max_loop_tilt,
                ..PoseGraphConfig::default()
            };
            let solution = solve(&vio, &[edge], &config);
            assert_eq!(solution.loops_used + solution.loops_dropped, 1);
            solution.loops_used
        };
        let gate = 0.2_f64.to_radians();
        assert_eq!(used(0.3_f64.to_radians(), 0.0, gate), 0);
        assert_eq!(used(0.3_f64.to_radians(), 0.0, f64::INFINITY), 1);
        assert_eq!(used(0.1_f64.to_radians(), 1.0_f64.to_radians(), gate), 1);
    }

    /// A loop is left out for the yaw it is off the VIO, either way round and
    /// past a whole turn of the VIO's.
    #[test]
    fn a_loop_off_in_yaw_is_left_out() {
        let turn = 2.5 * std::f64::consts::TAU;
        let vio: BTreeMap<u64, SE3> = (0..50)
            .map(|k| (k, pose(k as f64 * 0.5, 0.0, turn * k as f64 / 49.0)))
            .collect();
        let used = |off_deg: f64, max_loop_yaw: f64| {
            let edge = LoopEdge {
                left: 0,
                right: 49,
                relative: SE3::new(
                    UnitQuaternion::from_euler_angles(0.0, 0.0, turn + off_deg.to_radians()),
                    Vector3::new(24.5, 0.0, 0.0),
                ),
            };
            let config = PoseGraphConfig {
                max_loop_yaw,
                ..PoseGraphConfig::default()
            };
            let solution = solve(&vio, &[edge], &config);
            assert_eq!(solution.loops_used + solution.loops_dropped, 1);
            solution.loops_used
        };
        let gate = 0.3_f64.to_radians();
        assert_eq!(used(0.2, gate), 1);
        assert_eq!(used(-0.2, gate), 1);
        assert_eq!(used(0.4, gate), 0);
        assert_eq!(used(-0.4, gate), 0);
        assert_eq!(used(0.4, f64::INFINITY), 1);
    }
}
