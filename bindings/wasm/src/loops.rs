//! Loop closure for the session's map, as VINS-Mono closes loops on a
//! phone: keyframes remember what they saw, a new keyframe that looks like
//! an old one is placed against it, and a 4-DoF pose graph (position and
//! yaw; gravity keeps roll and pitch) pulls the path back together.
//!
//! - **Keyframes.** Every `min_interval_s` of tracking, a VIO keyframe is
//!   kept: its VIO pose, a hashed bag of words of its ORB corners (the
//!   Basalt mapper's frontend, `visloc_basalt::mapper::features`), and an
//!   ORB descriptor at each tracked point the VIO has a landmark for, with
//!   that landmark in the keyframe's camera frame. Pixels are not kept.
//! - **Candidates.** The new keyframe's bag of words is scored against the
//!   keyframes older than `min_age_s` (an inverted index on the hashes),
//!   among those the drifted map still puts within `search_radius_m` (plus
//!   `search_radius_per_m` of the path walked since).
//! - **Verification.** The new keyframe's corners are matched to a
//!   candidate's landmarks by descriptor (ratio test), and P3P RANSAC
//!   (Lambda Twist) places the new keyframe against them, refined by
//!   Gauss-Newton on the inliers. The loop needs `min_inliers`, and the
//!   gravity it implies must agree with the VIO's within `max_tilt_deg`.
//! - **Correction.** The loops and the VIO's keyframe chain go to
//!   `visloc_basalt::mapper_pose_graph::solve`, which drops loops that
//!   disagree with the rest. Each keyframe's correction `M_k V_k^-1` then
//!   moves what was seen from it.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};

use nalgebra::{Point2, Point3, Vector3};
use visloc_basalt::mapper::features::{
    compute_angles, compute_descriptors, compute_hash_bow, detect_keypoints_mapping_with, BowEntry,
};
use visloc_basalt::mapper_pose_graph::{self, LoopEdge, PoseGraphConfig};
use visloc_basalt::RawU16Image;
use visloc_core::geometry::{Pose, SE3};
use visloc_core::types::Camera;
use visloc_vision::pnp::{Correspondence2D3D, GaussNewtonPoseRefiner, P3PSolver, PoseRefiner};

/// ORB descriptors need this many pixels around a corner.
const BORDER: f32 = 20.0;

#[derive(Debug, Clone, Copy)]
pub struct LoopConfig {
    /// Seconds between kept keyframes.
    pub min_interval_s: f64,
    /// ORB corners per keyframe (for the bag of words and as the 2D side).
    pub features: usize,
    /// Hash bits of the bag of words (the Basalt mapper's default).
    pub bow_bits: u8,
    /// A candidate is at least this much older than the query.
    pub min_age_s: f64,
    /// Candidates verified per query, best bag-of-words scores first.
    pub candidates: usize,
    /// Candidates must lie within this of the query in the current map
    /// (metres, plus `search_radius_per_m` of the path between them).
    pub search_radius_m: f64,
    pub search_radius_per_m: f64,
    /// Descriptor matching: largest Hamming distance, and the ratio to the
    /// second best.
    pub max_hamming: u32,
    pub ratio: f64,
    /// P3P RANSAC iterations and inlier threshold (px).
    pub ransac_iterations: usize,
    pub inlier_px: f64,
    /// Inliers a loop needs.
    pub min_inliers: usize,
    /// Largest disagreement between the loop's gravity and the VIO's.
    pub max_tilt_deg: f64,
    /// Confirmation: a loop is taken once the next kept keyframe also
    /// closes one, on an old keyframe at most this many keyframes from the
    /// first's, placing the new keyframe within this many metres and
    /// degrees of where the first did.
    pub confirm_keyframes: u64,
    pub confirm_m: f64,
    pub confirm_deg: f64,
    pub graph: PoseGraphConfig,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            min_interval_s: 0.5,
            features: 1000,
            bow_bits: 16,
            min_age_s: 20.0,
            candidates: 3,
            search_radius_m: 8.0,
            search_radius_per_m: 0.1,
            max_hamming: 80,
            ratio: 0.9,
            ransac_iterations: 300,
            inlier_px: 3.0,
            min_inliers: 12,
            max_tilt_deg: 5.0,
            confirm_keyframes: 6,
            confirm_m: 0.3,
            confirm_deg: 3.0,
            // A walk drifts more than the default's 1 cm and 0.2 degrees per
            // edge (on advio-13 the start and the end, 0.3 m apart, were
            // 1.6 m apart), and a loop placed by P3P is good to a few
            // centimetres: 0.03 m and 0.5 degrees per edge, 0.05 m and 0.5
            // degrees per loop, let the loops pull the path most of the way.
            graph: PoseGraphConfig {
                odometry_position_sigma: 0.03,
                odometry_yaw_sigma: 0.5_f64.to_radians(),
                loop_position_sigma: 0.05,
                loop_yaw_sigma: 0.5_f64.to_radians(),
                ..PoseGraphConfig::default()
            },
        }
    }
}

/// A pinhole camera, the frames' (undistorted) one.
#[derive(Debug, Clone, Copy)]
pub struct Pinhole {
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

struct Keyframe {
    id: u64,
    t_ns: i64,
    /// Path length walked when it was kept (VIO).
    path_m: f64,
    descriptors: Vec<[u8; 32]>,
    /// The landmarks of `descriptors`, in the keyframe's camera frame.
    points: Vec<Point3<f64>>,
}

/// A verified loop, and the correction it implies (`T`: the VIO world
/// now into the old keyframe's).
struct Pending {
    edge: LoopEdge,
    times: (i64, i64),
    correction: SE3,
    accepted: bool,
}

/// What [`LoopCloser::add_keyframe`] did.
#[derive(Debug, Clone, Default)]
pub struct KeyframeOutcome {
    /// The kept keyframe's id (0, 1, 2, ...), which anchors what it saw.
    pub kept: Option<u64>,
    /// Loops verified against it, and whether the graph took them.
    pub verified: usize,
    pub closed: bool,
    pub detail: String,
}

pub struct LoopCloser {
    pub config: LoopConfig,
    pub camera: Pinhole,
    keyframes: Vec<Keyframe>,
    /// Hash -> (keyframe index, weight).
    index: HashMap<u32, Vec<(usize, f64)>>,
    /// The kept keyframes' VIO camera poses `T_w_c`.
    vio: BTreeMap<u64, SE3>,
    loops: Vec<LoopEdge>,
    /// The graph's last solution (empty before the first loop).
    solved: BTreeMap<u64, SE3>,
    last_kept_ns: Option<i64>,
    path_m: f64,
    last_position: Option<Vector3<f64>>,
    rng: Cell<u64>,
    /// The previous kept keyframe's verified loops, awaiting confirmation.
    pending: Vec<Pending>,
    /// The times of the two keyframes of each confirmed loop.
    pub loop_times: Vec<(i64, i64)>,
    /// Loops verified, and those the graph kept, so far.
    pub verified: usize,
    pub accepted: usize,
}

impl LoopCloser {
    pub fn new(camera: Pinhole, config: LoopConfig) -> Self {
        Self {
            config,
            camera,
            keyframes: Vec::new(),
            index: HashMap::new(),
            vio: BTreeMap::new(),
            loops: Vec::new(),
            solved: BTreeMap::new(),
            last_kept_ns: None,
            path_m: 0.0,
            last_position: None,
            rng: Cell::new(0x2545_f491_4f6c_dd1d),
            pending: Vec::new(),
            loop_times: Vec::new(),
            verified: 0,
            accepted: 0,
        }
    }

    pub fn keyframes(&self) -> usize {
        self.keyframes.len()
    }

    /// Offers a VIO keyframe: its time and camera pose `T_w_c`, its image (undistorted, as the VIO saw it) and its tracked
    /// points that have a landmark (pixel and world position).
    pub fn add_keyframe(
        &mut self,
        t_ns: i64,
        camera_to_world: &SE3,
        image: &RawU16Image,
        landmarks: &[(f32, f32, Vector3<f64>)],
    ) -> KeyframeOutcome {
        let position = camera_to_world.translation;
        if let Some(last) = self.last_position {
            self.path_m += (position - last).norm();
        }
        self.last_position = Some(position);
        if self
            .last_kept_ns
            .is_some_and(|last| (t_ns - last) as f64 * 1e-9 < self.config.min_interval_s)
        {
            return KeyframeOutcome::default();
        }
        self.last_kept_ns = Some(t_ns);
        let id = self.keyframes.len() as u64;

        // The 2D side: ORB corners, and the bag of words.
        let (w, h) = (image.width() as f32, image.height() as f32);
        let inside =
            |x: f32, y: f32| x >= BORDER && y >= BORDER && x < w - BORDER && y < h - BORDER;
        let mut corners = detect_keypoints_mapping_with(image, self.config.features, 0.005);
        corners.retain(|c| inside(c.x as f32, c.y as f32));
        let angles = compute_angles(image, &corners, true);
        let descriptors = compute_descriptors(image, &corners, &angles).unwrap_or_default();
        let (_, bow) = compute_hash_bow(&descriptors, self.config.bow_bits);

        // The 3D side: a descriptor at each tracked landmark.
        let world_to_camera = camera_to_world.inverse();
        let (mut lm_corners, mut lm_points) = (Vec::new(), Vec::new());
        for &(x, y, p) in landmarks {
            if !inside(x, y) {
                continue;
            }
            let pc = world_to_camera.transform_point(&Point3::from(p));
            if pc.z < 0.1 || pc.z > 40.0 {
                continue;
            }
            lm_corners.push(Point2::new(f64::from(x).round(), f64::from(y).round()));
            lm_points.push(pc);
        }
        let lm_angles = compute_angles(image, &lm_corners, true);
        let lm_descriptors =
            compute_descriptors(image, &lm_corners, &lm_angles).unwrap_or_default();

        let mut outcome = KeyframeOutcome {
            kept: Some(id),
            ..Default::default()
        };
        let candidates = self.candidates(t_ns, &position, &bow);
        let mut new_loops: Vec<Pending> = Vec::new();
        for (k, score) in candidates {
            let old = &self.keyframes[k];
            match self.verify(old, &corners, &descriptors, camera_to_world) {
                Ok((relative, inliers)) => {
                    outcome.detail += &format!(
                        "loop {} -> {} ({:.0} s apart, score {score:.3}, {inliers} inliers); ",
                        old.id,
                        id,
                        (t_ns - old.t_ns) as f64 * 1e-9
                    );
                    // Where the loop puts this keyframe in the old one's
                    // VIO world.
                    let placed = self.vio[&old.id].compose(&relative);
                    new_loops.push(Pending {
                        edge: LoopEdge {
                            left: old.id,
                            right: id,
                            relative,
                        },
                        times: (old.t_ns, t_ns),
                        correction: placed.compose(&camera_to_world.inverse()),
                        accepted: false,
                    });
                }
                Err(why) => {
                    outcome.detail += &format!("candidate {} rejected: {why}; ", old.id);
                }
            }
        }

        let index = self.keyframes.len();
        for entry in &bow {
            self.index
                .entry(entry.hash)
                .or_default()
                .push((index, entry.weight));
        }
        self.keyframes.push(Keyframe {
            id,
            t_ns,
            path_m: self.path_m,
            descriptors: lm_descriptors,
            points: lm_points,
        });
        self.vio.insert(id, camera_to_world.clone());

        // A loop counts once the keyframe kept before this one saw the same
        // place (an old keyframe at most `confirm_keyframes` from this
        // one's) and both loops move this keyframe alike.
        outcome.verified = new_loops.len();
        self.verified += new_loops.len();
        let mut confirmed = Vec::new();
        let mut pending = std::mem::take(&mut self.pending);
        for new in &mut new_loops {
            let here = new.correction.compose(camera_to_world);
            for old in &mut pending {
                if old.edge.left.abs_diff(new.edge.left) > self.config.confirm_keyframes {
                    continue;
                }
                let there = old.correction.compose(camera_to_world);
                let moved = (here.translation - there.translation).norm();
                let turned = here.rotation.angle_to(&there.rotation).to_degrees();
                if moved <= self.config.confirm_m && turned <= self.config.confirm_deg {
                    if !old.accepted {
                        old.accepted = true;
                        confirmed.push((old.edge.clone(), old.times));
                    }
                    new.accepted = true;
                }
            }
            if new.accepted {
                confirmed.push((new.edge.clone(), new.times));
            }
        }
        self.pending = new_loops;
        if !confirmed.is_empty() {
            for (edge, times) in confirmed {
                self.loops.push(edge);
                self.loop_times.push(times);
            }
            let solution = mapper_pose_graph::solve(&self.vio, &self.loops, &self.config.graph);
            outcome.closed = solution.loops_used > self.accepted;
            self.accepted = solution.loops_used;
            if solution.loops_used > 0 {
                self.solved = solution.poses;
            }
        }
        outcome
    }

    /// Keyframe indices worth verifying against, with their scores.
    fn candidates(
        &self,
        t_ns: i64,
        position: &Vector3<f64>,
        bow: &[BowEntry],
    ) -> Vec<(usize, f64)> {
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for entry in bow {
            if let Some(list) = self.index.get(&entry.hash) {
                for &(k, weight) in list {
                    // The L1 score's shared part: |a| + |b| - |a - b|.
                    *scores.entry(k).or_default() +=
                        entry.weight.abs() + weight.abs() - (entry.weight - weight).abs();
                }
            }
        }
        let min_age_ns = (self.config.min_age_s * 1e9) as i64;
        let mut ranked: Vec<(usize, f64)> = scores
            .into_iter()
            .filter(|&(k, _)| {
                let old = &self.keyframes[k];
                if t_ns - old.t_ns < min_age_ns {
                    return false;
                }
                // Where the corrected map puts the old keyframe against the
                // VIO's latest, the latter moved by the newest correction.
                let old_position = self.corrected(old.id).translation;
                let here = self
                    .correction_latest()
                    .transform_point(&Point3::from(*position));
                let radius = self.config.search_radius_m
                    + self.config.search_radius_per_m * (self.path_m - old.path_m);
                (old_position - here.coords).norm() <= radius
            })
            .map(|(k, s)| (k, 0.5 * s))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(self.config.candidates);
        ranked
    }

    /// Places the new keyframe against `old`'s landmarks: `T_old_new`, and
    /// the inliers.
    fn verify(
        &self,
        old: &Keyframe,
        corners: &[Point2<f64>],
        descriptors: &[[u8; 32]],
        camera_to_world: &SE3,
    ) -> Result<(SE3, usize), String> {
        let c = self.camera;
        // Each landmark's best corner, by the ratio test, one landmark per
        // corner.
        let mut best_for_corner: HashMap<usize, (u32, usize)> = HashMap::new();
        for (l, d) in old.descriptors.iter().enumerate() {
            let (mut best, mut second, mut at) = (u32::MAX, u32::MAX, 0);
            for (k, e) in descriptors.iter().enumerate() {
                let dist = hamming(d, e);
                if dist < best {
                    second = best;
                    best = dist;
                    at = k;
                } else if dist < second {
                    second = dist;
                }
            }
            if best > self.config.max_hamming
                || f64::from(best) > self.config.ratio * f64::from(second)
            {
                continue;
            }
            let slot = best_for_corner.entry(at).or_insert((u32::MAX, 0));
            if best < slot.0 {
                *slot = (best, l);
            }
        }
        let matches: Vec<Correspondence2D3D> = best_for_corner
            .iter()
            .map(|(&k, &(_, l))| Correspondence2D3D {
                point2d: corners[k],
                point3d: old.points[l],
                confidence: None,
            })
            .collect();
        if matches.len() < self.config.min_inliers {
            return Err(format!("{} matches", matches.len()));
        }
        let bearing = |p: &Point2<f64>| {
            Vector3::new((p.x - c.cx) / c.fx, (p.y - c.cy) / c.fy, 1.0).normalize()
        };
        let reprojection = |pose: &SE3, m: &Correspondence2D3D| -> f64 {
            let q = pose.transform_point(&m.point3d);
            if q.z <= 1e-3 {
                return f64::INFINITY;
            }
            let u = c.fx * q.x / q.z + c.cx;
            let v = c.fy * q.y / q.z + c.cy;
            (u - m.point2d.x).hypot(v - m.point2d.y)
        };
        let count = |pose: &SE3| {
            matches
                .iter()
                .filter(|m| reprojection(pose, m) < self.config.inlier_px)
                .count()
        };
        let mut best: Option<(SE3, usize)> = None;
        let n = matches.len();
        for _ in 0..self.config.ransac_iterations {
            let (a, b, d) = (self.next(n), self.next(n), self.next(n));
            if a == b || b == d || a == d {
                continue;
            }
            let points = [matches[a].point3d, matches[b].point3d, matches[d].point3d];
            let rays = [
                bearing(&matches[a].point2d),
                bearing(&matches[b].point2d),
                bearing(&matches[d].point2d),
            ];
            for pose in P3PSolver::LambdaTwist
                .solve(&points, &rays)
                .unwrap_or_default()
            {
                let inliers = count(&pose.world_to_camera);
                if best.as_ref().is_none_or(|(_, k)| inliers > *k) {
                    best = Some((pose.world_to_camera, inliers));
                }
            }
        }
        let Some((pose, inliers)) = best else {
            return Err("no P3P solution".into());
        };
        if inliers < self.config.min_inliers {
            return Err(format!("{inliers} of {n} inliers"));
        }
        // Refine on the inliers, then count again.
        let kept: Vec<Correspondence2D3D> = matches
            .iter()
            .filter(|m| reprojection(&pose, m) < self.config.inlier_px)
            .cloned()
            .collect();
        let camera = Camera::pinhole(0, c.width, c.height, c.fx, c.fy, c.cx, c.cy);
        let refined = GaussNewtonPoseRefiner::default()
            .refine_pose(
                &Pose {
                    world_to_camera: pose.clone(),
                },
                &kept,
                &camera,
            )
            .map(|p| p.world_to_camera)
            .unwrap_or(pose);
        let inliers = count(&refined);
        if inliers < self.config.min_inliers {
            return Err(format!("{inliers} of {n} inliers after refining"));
        }
        // T_new_old -> T_old_new.
        let relative = refined.inverse();
        // Gravity: the old keyframe's VIO rotation carried through the loop
        // must tilt the new one as its own VIO rotation does.
        let old_pose = &self.vio[&old.id];
        let implied = old_pose.rotation * relative.rotation;
        let up = Vector3::z();
        let a = implied.inverse() * up;
        let b = camera_to_world.rotation.inverse() * up;
        let tilt = a.angle(&b).to_degrees();
        if tilt > self.config.max_tilt_deg {
            return Err(format!("tilt off by {tilt:.1} deg ({inliers} inliers)"));
        }
        Ok((relative, inliers))
    }

    fn next(&self, n: usize) -> usize {
        // xorshift64*
        let mut x = self.rng.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng.set(x);
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as usize % n
    }

    /// The graph's pose of keyframe `id` (its VIO pose before any loop).
    fn corrected(&self, id: u64) -> SE3 {
        self.solved
            .get(&id)
            .or_else(|| self.vio.get(&id))
            .cloned()
            .unwrap_or_else(SE3::identity)
    }

    /// The correction of keyframe `id`, `M_k V_k^-1`: the VIO world into the
    /// corrected one, for what was seen from it.
    pub fn correction(&self, id: u64) -> SE3 {
        match (self.solved.get(&id), self.vio.get(&id)) {
            (Some(m), Some(v)) => m.compose(&v.inverse()),
            _ => self.correction_latest(),
        }
    }

    /// The newest solved keyframe's correction, for everything after it.
    pub fn correction_latest(&self) -> SE3 {
        match self.solved.iter().next_back() {
            Some((id, m)) => m.compose(&self.vio[id].inverse()),
            None => SE3::identity(),
        }
    }

    /// Every kept keyframe's correction, in id order.
    pub fn corrections(&self) -> Vec<(u64, SE3)> {
        self.vio
            .keys()
            .map(|&id| (id, self.correction(id)))
            .collect()
    }
}

fn hamming(a: &[u8; 32], b: &[u8; 32]) -> u32 {
    let mut d = 0;
    for k in 0..4 {
        let x = u64::from_le_bytes(a[8 * k..8 * k + 8].try_into().unwrap());
        let y = u64::from_le_bytes(b[8 * k..8 * k + 8].try_into().unwrap());
        d += (x ^ y).count_ones();
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    /// A blocky random texture, with corners everywhere.
    fn texture(width: usize, height: usize, mut seed: u64) -> RawU16Image {
        let cells: Vec<u16> = (0..(width / 8 + 1) * (height / 8 + 1))
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 40) as u16) & 0xff00
            })
            .collect();
        let pixels = (0..width * height)
            .map(|k| cells[(k / width / 8) * (width / 8 + 1) + (k % width) / 8])
            .collect();
        RawU16Image::new(width, height, pixels).unwrap()
    }

    #[test]
    fn a_place_seen_again_pulls_the_drifted_path_back() {
        let camera = Pinhole {
            width: 320,
            height: 240,
            fx: 300.0,
            fy: 300.0,
            cx: 160.0,
            cy: 120.0,
        };
        let place = texture(320, 240, 7);
        // Landmarks at the place's corners, 2 to 5 m away, in the world
        // where the VIO puts a camera at `pose`.
        let corners = detect_keypoints_mapping_with(&place, 300, 0.005);
        let landmarks_from = |pose: &SE3| -> Vec<(f32, f32, Vector3<f64>)> {
            corners
                .iter()
                .enumerate()
                .map(|(k, c)| {
                    let depth = 2.0 + (k % 7) as f64 * 0.5;
                    let pc = Point3::new(
                        (c.x - camera.cx) / camera.fx * depth,
                        (c.y - camera.cy) / camera.fy * depth,
                        depth,
                    );
                    (c.x as f32, c.y as f32, pose.transform_point(&pc).coords)
                })
                .collect()
        };
        // A walk round a 2 m circle, one keyframe a second, that starts and
        // ends with two keyframes at the place. The VIO world is z up; the
        // camera looks along its walk.
        let n = 34;
        let look =
            UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -std::f64::consts::FRAC_PI_2);
        let truth = |k: usize| -> SE3 {
            let k = k.clamp(1, n - 2) - 1;
            let a = std::f64::consts::TAU * k as f64 / (n - 3) as f64;
            let turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), a);
            SE3::new(turn * look, 2.0 * Vector3::new(a.sin(), 1.0 - a.cos(), 0.0))
        };
        // The VIO drifts steadily, to 1 m and 5 degrees at the end.
        let vio = |k: usize| -> SE3 {
            let f = k as f64 / (n - 1) as f64;
            let drift = SE3::new(
                UnitQuaternion::from_axis_angle(&Vector3::z_axis(), f * 5_f64.to_radians()),
                Vector3::new(f, 0.0, 0.0),
            );
            drift.compose(&truth(k))
        };
        let mut closer = LoopCloser::new(camera, LoopConfig::default());
        let mut closed = false;
        for k in 0..n {
            let at_place = k < 2 || k >= n - 2;
            let image = if at_place {
                place.clone()
            } else {
                texture(320, 240, 100 + k as u64)
            };
            let pose = vio(k);
            let landmarks = if at_place {
                landmarks_from(&pose)
            } else {
                Vec::new()
            };
            let outcome = closer.add_keyframe(k as i64 * 1_000_000_000, &pose, &image, &landmarks);
            assert_eq!(outcome.kept, Some(k as u64));
            closed |= outcome.closed;
        }
        assert!(closed, "no loop closed");
        assert_eq!(
            closer.loop_times.len(),
            4,
            "only the place's keyframes loop"
        );
        // The last keyframe is moved back to the place, and the middle of
        // the walk by about half the drift.
        let last = closer.correction(n as u64 - 1).compose(&vio(n - 1));
        let error = (last.translation - truth(n - 1).translation).norm();
        assert!(error < 0.05, "end {error:.3} m off");
        assert!(last.rotation.angle_to(&truth(n - 1).rotation) < 0.5_f64.to_radians());
        let middle = n / 2;
        let moved = closer.correction(middle as u64).compose(&vio(middle));
        let error = (moved.translation - truth(middle).translation).norm();
        assert!(error < 0.3, "middle {error:.3} m off");
    }
}
