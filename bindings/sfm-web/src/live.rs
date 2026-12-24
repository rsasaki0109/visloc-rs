//! A tracked camera path made good enough for a splat, without SfM.
//!
//! The browser VIO (`bindings/wasm`) poses a phone's frames as it films, but
//! its path drifts by centimetres on the way round a room and assumes a focal
//! length; trained on it as it comes, a splat doubles its edges
//! (docs/web-wasm-sfm_plan.md §9). [`Path`] takes the keyframes it posed and
//! refines them:
//!
//! - **Pairs.** The VIO's map says which keyframes look at the same place;
//!   only those are matched, a few per keyframe, spread over the path.
//! - **Matches.** ORB corners (the Basalt mapper's), mutual nearest
//!   neighbours with a ratio test, and a two-view geometry. The VIO's own
//!   tracks join them.
//! - **Bundle adjustment.** All keyframe poses, one focal-length factor and
//!   the points, with a weak pull to the VIO's poses, which also fixes the
//!   frame and the metric scale: Levenberg-Marquardt on the dense Schur
//!   complement, Huber loss, three rounds of a tightening outlier gate.
//!
//! Pixels are in COLMAP's convention (the first pixel's centre at 0.5).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use nalgebra::{
    DMatrix, DVector, Matrix2x3, Matrix3, Matrix6, Matrix6x3, Point2, SMatrix, UnitQuaternion,
    Vector2, Vector3, Vector6,
};
use visloc_basalt::mapper::features::{
    compute_angles, compute_descriptors, detect_keypoints_mapping_with,
};
use visloc_basalt::RawU16Image;
use visloc_core::types::Camera;
use visloc_slam::colmap_incremental::MemoryPair;
use visloc_vision::features::FeatureSet;
use visloc_vision::matching::DescriptorMatch;

/// ORB descriptors need this many pixels around a corner.
const BORDER: f64 = 20.0;

#[derive(Debug, Clone)]
pub struct PathOptions {
    /// ORB corners per keyframe.
    pub corners: usize,
    /// Every keyframe is matched to this many before it ...
    pub neighbours: usize,
    /// ... and to this many others that see the same place.
    pub revisits: usize,
    /// Largest Hamming distance of a match, and its ratio to the second best.
    pub max_hamming: u32,
    pub ratio: f64,
    /// Fewest matches of a pair that its two-view geometry explains.
    pub min_matches: usize,
    /// The pull to the tracker's poses: standard deviations in metres and
    /// degrees.
    pub prior_m: f64,
    pub prior_deg: f64,
}

impl Default for PathOptions {
    fn default() -> Self {
        Self {
            corners: 1000,
            neighbours: 2,
            revisits: 8,
            max_hamming: 70,
            ratio: 0.8,
            min_matches: 12,
            prior_m: 0.3,
            prior_deg: 5.0,
        }
    }
}

/// A world-to-camera pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldToCamera {
    pub rotation: UnitQuaternion<f64>,
    pub translation: Vector3<f64>,
}

impl WorldToCamera {
    pub fn centre(&self) -> Vector3<f64> {
        -(self.rotation.inverse() * self.translation)
    }

    pub fn apply(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * p + self.translation
    }

    pub fn inverse_apply(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.inverse() * (p - self.translation)
    }

    pub fn inverse(&self) -> Self {
        let rotation = self.rotation.inverse();
        Self {
            rotation,
            translation: -(rotation * self.translation),
        }
    }

    /// `self` applied after `first`.
    pub fn after(&self, first: &Self) -> Self {
        Self {
            rotation: self.rotation * first.rotation,
            translation: self.apply(&first.translation),
        }
    }
}

struct Keyframe {
    pose: WorldToCamera,
    /// The tracker's points: track id and pixel.
    tracks: Vec<(u64, Vector2<f64>)>,
    corners: FeatureSet,
    descriptors: Vec<[u8; 32]>,
    /// Which corners [`Path::sprout`] has made a point of.
    mapped: Vec<bool>,
}

/// The keyframes of a tracked path, and the matches found between them.
pub struct Path {
    /// The camera the tracker assumed.
    pub camera: Camera,
    options: PathOptions,
    keyframes: Vec<Keyframe>,
    matches: Vec<MemoryPair>,
}

/// A refined point: its position, and one keyframe's pixel that shows it.
#[derive(Debug, Clone, Copy)]
pub struct PathPoint {
    pub position: Vector3<f64>,
    pub keyframe: usize,
    pub pixel: Vector2<f64>,
}

/// What [`Path::refine`] found.
pub struct RefinedPath {
    /// One per keyframe, in the tracker's world.
    pub poses: Vec<WorldToCamera>,
    /// The focal length over the one the tracker assumed.
    pub focal_factor: f64,
    pub points: Vec<PathPoint>,
    pub observations: usize,
    /// Root mean square reprojection error of the kept observations, px.
    pub rms_px: f64,
}

fn hamming(a: &[u8; 32], b: &[u8; 32]) -> u32 {
    let word = |d: &[u8; 32], k: usize| u64::from_le_bytes(d[8 * k..8 * k + 8].try_into().unwrap());
    (0..4).map(|k| (word(a, k) ^ word(b, k)).count_ones()).sum()
}

impl Path {
    pub fn new(camera: Camera, options: PathOptions) -> Self {
        Self {
            camera,
            options,
            keyframes: Vec::new(),
            matches: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.keyframes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keyframes.is_empty()
    }

    /// Adds a keyframe: the tracker's pose, its undistorted grey image at the
    /// camera's size, and the points it tracks there.
    pub fn add(
        &mut self,
        pose: WorldToCamera,
        gray: &[u8],
        tracks: Vec<(u64, Vector2<f64>)>,
    ) -> Result<usize, String> {
        let (w, h) = (self.camera.width as usize, self.camera.height as usize);
        if gray.len() != w * h {
            return Err(format!("{} grey pixels for {w}x{h}", gray.len()));
        }
        let pixels = gray.iter().map(|&v| u16::from(v) << 8).collect();
        let image = RawU16Image::new(w, h, pixels).map_err(|e| e.to_string())?;
        let mut corners = detect_keypoints_mapping_with(&image, self.options.corners, 0.005);
        corners.retain(|c| {
            c.x >= BORDER && c.y >= BORDER && c.x < w as f64 - BORDER && c.y < h as f64 - BORDER
        });
        let angles = compute_angles(&image, &corners, true);
        let descriptors =
            compute_descriptors(&image, &corners, &angles).map_err(|e| e.to_string())?;
        let keypoints: Vec<_> = corners
            .iter()
            .map(|c| Point2::new(c.x + 0.5, c.y + 0.5))
            .collect();
        self.keyframes.push(Keyframe {
            pose,
            tracks,
            mapped: vec![false; keypoints.len()],
            corners: FeatureSet {
                descriptors: vec![Vec::new(); keypoints.len()],
                keypoints,
            },
            descriptors,
        });
        Ok(self.keyframes.len() - 1)
    }

    /// The tracker's pose of keyframe `i`.
    pub fn tracked(&self, i: usize) -> &WorldToCamera {
        &self.keyframes[i].pose
    }

    fn intrinsics(&self) -> (f64, f64, f64, f64) {
        self.camera.intrinsics().unwrap_or_default()
    }

    /// Which of `landmarks` each keyframe sees, as bits.
    fn seen(&self, landmarks: &[Vector3<f64>]) -> Vec<Vec<u64>> {
        let (fx, fy, cx, cy) = self.intrinsics();
        let (w, h) = (f64::from(self.camera.width), f64::from(self.camera.height));
        let words = landmarks.len().div_ceil(64);
        self.keyframes
            .iter()
            .map(|k| {
                let mut bits = vec![0u64; words];
                for (l, x) in landmarks.iter().enumerate() {
                    let p = k.pose.apply(x);
                    let (u, v) = (fx * p.x / p.z + cx, fy * p.y / p.z + cy);
                    if p.z > 0.2 && p.z < 8.0 && u >= 0.0 && v >= 0.0 && u < w && v < h {
                        bits[l / 64] |= 1 << (l % 64);
                    }
                }
                bits
            })
            .collect()
    }

    /// Adds the pairs of keyframe `i` with those among the first `n` that see
    /// the same as it, best first, none next to a pair already there.
    fn plan_revisits(
        &self,
        i: usize,
        n: usize,
        seen: &[Vec<u64>],
        pairs: &mut BTreeSet<(usize, usize)>,
    ) {
        let count = |a: &[u64], b: &[u64]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(a, b)| f64::from((a & b).count_ones()))
                .sum()
        };
        let own = count(&seen[i], &seen[i]);
        let mut others: Vec<(f64, usize)> = (0..n)
            .filter(|&j| i.abs_diff(j) > self.options.neighbours)
            .map(|j| {
                let shared = count(&seen[i], &seen[j]);
                let its = count(&seen[j], &seen[j]);
                (shared / ((own * its).sqrt() + 1.0), j)
            })
            .filter(|&(s, _)| s >= 0.25)
            .collect();
        others.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut chosen = 0;
        for (_, j) in others {
            if chosen == self.options.revisits {
                break;
            }
            let near = (j.saturating_sub(2)..=(j + 2).min(n - 1))
                .any(|k| pairs.contains(&(i.min(k), i.max(k))));
            if !near {
                pairs.insert((i.min(j), i.max(j)));
                chosen += 1;
            }
        }
    }

    /// The pairs `(i, j)`, `i < j`, worth matching: neighbours along the
    /// path, and keyframes that see the same of `landmarks` (the tracker's
    /// map, in its world).
    pub fn plan(&self, landmarks: &[Vector3<f64>]) -> Vec<(usize, usize)> {
        let n = self.keyframes.len();
        let seen = self.seen(landmarks);
        let mut pairs = BTreeSet::new();
        for i in 0..n {
            for j in i.saturating_sub(self.options.neighbours)..i {
                pairs.insert((j, i));
            }
        }
        for i in 0..n {
            self.plan_revisits(i, n, &seen, &mut pairs);
        }
        pairs.into_iter().collect()
    }

    /// The pairs worth matching of keyframe `i` with those before it, as it
    /// arrives.
    pub fn plan_for(&self, i: usize, landmarks: &[Vector3<f64>]) -> Vec<(usize, usize)> {
        let mut pairs: BTreeSet<_> = (i.saturating_sub(self.options.neighbours)..i)
            .map(|j| (j, i))
            .collect();
        if i > 0 {
            self.plan_revisits(i, i, &self.seen(landmarks), &mut pairs);
        }
        pairs.into_iter().collect()
    }

    /// Matches one planned pair; how many matches it kept (0: none).
    pub fn match_pair(&mut self, i: usize, j: usize) -> usize {
        let (a, b) = (&self.keyframes[i], &self.keyframes[j]);
        let (na, nb) = (a.descriptors.len(), b.descriptors.len());
        // (best, second, index) of each side.
        let mut best_a = vec![(u32::MAX, u32::MAX, 0usize); na];
        let mut best_b = vec![(u32::MAX, 0usize); nb];
        for (p, d) in a.descriptors.iter().enumerate() {
            for (q, e) in b.descriptors.iter().enumerate() {
                let dist = hamming(d, e);
                let s = &mut best_a[p];
                if dist < s.0 {
                    *s = (dist, s.0, q);
                } else if dist < s.1 {
                    s.1 = dist;
                }
                if dist < best_b[q].0 {
                    best_b[q] = (dist, p);
                }
            }
        }
        let candidates: Vec<DescriptorMatch> = best_a
            .iter()
            .enumerate()
            .filter(|&(p, &(best, second, q))| {
                best <= self.options.max_hamming
                    && f64::from(best) < self.options.ratio * f64::from(second)
                    && best_b[q].1 == p
            })
            .map(|(p, &(best, second, q))| DescriptorMatch {
                query_index: p,
                train_index: q,
                distance: best as _,
                second_best_distance: None,
                ratio: Some((f64::from(best) / f64::from(second.max(1))) as _),
                confidence: None,
            })
            .collect();
        let kept = crate::verify_matches(
            &self.camera,
            &a.corners,
            &b.corners,
            &candidates,
            self.options.min_matches,
        );
        let n = kept.as_ref().map_or(0, Vec::len);
        if let Some(kept) = kept {
            self.matches.push((i, j, kept));
        }
        n
    }

    /// Points on the newest keyframe's corners that match earlier keyframes
    /// and are not mapped yet, from the two views each at `poses` (one per
    /// keyframe) and the focal length `focal_factor` times the tracker's:
    /// rough, but there while filming. Those seen under less than 1.5 degrees
    /// or missing either corner by more than 1% of the image width wait for a
    /// better match.
    pub fn sprout(&mut self, poses: &[WorldToCamera], focal_factor: f64) -> Vec<PathPoint> {
        let Some(newest) = self.keyframes.len().checked_sub(1) else {
            return Vec::new();
        };
        let (fx, fy, cx, cy) = self.intrinsics();
        let (fx, fy) = (fx * focal_factor, fy * focal_factor);
        let ray = |pose: &WorldToCamera, p: &Vector2<f64>| {
            let d = Vector3::new((p.x - cx) / fx, (p.y - cy) / fy, 1.0);
            (pose.rotation.inverse() * d).normalize()
        };
        let miss = |pose: &WorldToCamera, x: &Vector3<f64>, p: &Vector2<f64>| {
            let c = pose.apply(x);
            if c.z < 0.1 {
                return f64::INFINITY;
            }
            (Vector2::new(fx * c.x / c.z + cx, fy * c.y / c.z + cy) - p).norm()
        };
        let gate = 0.01 * f64::from(self.camera.width.min(self.camera.height));
        let mut out = Vec::new();
        for (j, i, matches) in self.matches.iter().rev() {
            if *i != newest {
                break;
            }
            for &(a, b) in matches {
                let (a, b) = (a as usize, b as usize);
                if self.keyframes[*j].mapped[a] || self.keyframes[*i].mapped[b] {
                    self.keyframes[*j].mapped[a] = true;
                    self.keyframes[*i].mapped[b] = true;
                    continue;
                }
                let (pa, pb) = (
                    self.keyframes[*j].corners.keypoints[a].coords,
                    self.keyframes[*i].corners.keypoints[b].coords,
                );
                let (da, db) = (ray(&poses[*j], &pa), ray(&poses[*i], &pb));
                let cos = da.dot(&db);
                if cos > 1.5_f64.to_radians().cos() {
                    continue;
                }
                // The middle of the rays' closest approach.
                let (ca, cb) = (poses[*j].centre(), poses[*i].centre());
                let w = cb - ca;
                let den = 1.0 - cos * cos;
                let ta = (w.dot(&da) - cos * w.dot(&db)) / den;
                let tb = (cos * w.dot(&da) - w.dot(&db)) / den;
                let x = (ca + da * ta + cb + db * tb) / 2.0;
                if miss(&poses[*j], &x, &pa).max(miss(&poses[*i], &x, &pb)) > gate {
                    continue;
                }
                self.keyframes[*j].mapped[a] = true;
                self.keyframes[*i].mapped[b] = true;
                out.push(PathPoint {
                    position: x,
                    keyframe: *i,
                    pixel: pb,
                });
            }
        }
        out
    }

    /// The observations `(keyframe, point, pixel)` of the tracker's tracks
    /// and of the matches joined into tracks, and the number of points.
    fn observations(&self) -> (Vec<Observation>, usize) {
        let mut observations = Vec::new();
        let mut points = 0usize;
        let mut lengths: HashMap<u64, usize> = HashMap::new();
        for k in &self.keyframes {
            for (id, _) in &k.tracks {
                *lengths.entry(*id).or_default() += 1;
            }
        }
        let mut index: HashMap<u64, usize> = HashMap::new();
        for (i, k) in self.keyframes.iter().enumerate() {
            for (id, pixel) in &k.tracks {
                if lengths[id] >= 3 {
                    let point = *index.entry(*id).or_insert_with(|| {
                        points += 1;
                        points - 1
                    });
                    observations.push(Observation::new(i, point, *pixel));
                }
            }
        }
        // Union the matched corners.
        let mut start = vec![0usize];
        for k in &self.keyframes {
            start.push(start[start.len() - 1] + k.descriptors.len());
        }
        let mut parent: Vec<usize> = (0..start[self.keyframes.len()]).collect();
        fn find(parent: &mut [usize], mut a: usize) -> usize {
            while parent[a] != a {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            a
        }
        for (i, j, matches) in &self.matches {
            for &(p, q) in matches {
                let a = find(&mut parent, start[*i] + p as usize);
                let b = find(&mut parent, start[*j] + q as usize);
                parent[a.max(b)] = a.min(b);
            }
        }
        let mut tracks: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (i, k) in self.keyframes.iter().enumerate() {
            for c in 0..k.descriptors.len() {
                let root = find(&mut parent, start[i] + c);
                tracks.entry(root).or_default().push((i, c));
            }
        }
        for track in tracks.values() {
            // Two corners of one keyframe: some match in it is wrong.
            if track.len() < 2 || track.windows(2).any(|w| w[0].0 == w[1].0) {
                continue;
            }
            for &(i, c) in track {
                let p = self.keyframes[i].corners.keypoints[c];
                observations.push(Observation::new(i, points, p.coords));
            }
            points += 1;
        }
        // By point, for the solver.
        observations.sort_by_key(|o| (o.point, o.keyframe));
        (observations, points)
    }

    /// Refines the path on the tracks and the matches so far.
    pub fn refine(&self) -> Result<RefinedPath, String> {
        if self.keyframes.len() < 3 {
            return Err("fewer than 3 keyframes".into());
        }
        let (observations, points) = self.observations();
        let tracker: Vec<WorldToCamera> = self.keyframes.iter().map(|k| k.pose).collect();
        let mut problem = Problem {
            intrinsics: self.intrinsics(),
            prior: (self.options.prior_m, self.options.prior_deg.to_radians()),
            used: vec![false; observations.len()],
            state: State {
                poses: tracker.clone(),
                log_focal: 0.0,
                points: Vec::new(),
            },
            tracker,
            observations,
            points,
        };
        // Gates in px at the size the tracker works at (360 px wide).
        let scale = f64::from(self.camera.width.min(self.camera.height)) / 360.0;
        for gate in [53.0, 10.0, 3.3] {
            problem.triangulate();
            problem.gate(gate * scale);
            problem.solve(scale * 1.33)?;
        }
        Ok(problem.finish())
    }
}

#[derive(Debug, Clone, Copy)]
struct Observation {
    keyframe: usize,
    point: usize,
    pixel: Vector2<f64>,
}

impl Observation {
    fn new(keyframe: usize, point: usize, pixel: Vector2<f64>) -> Self {
        Self {
            keyframe,
            point,
            pixel,
        }
    }
}

#[derive(Clone)]
struct State {
    poses: Vec<WorldToCamera>,
    log_focal: f64,
    points: Vec<Vector3<f64>>,
}

struct Problem {
    intrinsics: (f64, f64, f64, f64),
    /// Standard deviations of the pull to `tracker` (m, rad).
    prior: (f64, f64),
    tracker: Vec<WorldToCamera>,
    /// Sorted by point.
    observations: Vec<Observation>,
    used: Vec<bool>,
    points: usize,
    state: State,
}

/// Points nearer than this to the image plane (m) are not projected.
const MIN_DEPTH: f64 = 0.05;

impl Problem {
    /// The camera-space point and the residual (px); `None` behind the camera.
    fn residual(&self, state: &State, o: &Observation) -> Option<(Vector3<f64>, Vector2<f64>)> {
        let (fx, fy, cx, cy) = self.intrinsics;
        let f = state.log_focal.exp();
        let p = state.poses[o.keyframe].apply(&state.points[o.point]);
        (p.z > MIN_DEPTH).then(|| {
            let uv = Vector2::new(f * fx * p.x / p.z + cx, f * fy * p.y / p.z + cy);
            (p, uv - o.pixel)
        })
    }

    /// The ranges of `observations` of each point.
    fn ranges(&self) -> Vec<std::ops::Range<usize>> {
        let mut ranges = vec![0..0; self.points];
        let mut start = 0;
        for k in 1..=self.observations.len() {
            if k == self.observations.len()
                || self.observations[k].point != self.observations[start].point
            {
                ranges[self.observations[start].point] = start..k;
                start = k;
            }
        }
        ranges
    }

    /// Every point where its rays come closest.
    fn triangulate(&mut self) {
        let (fx, fy, cx, cy) = self.intrinsics;
        let f = self.state.log_focal.exp();
        let centres: Vec<_> = self.state.poses.iter().map(WorldToCamera::centre).collect();
        self.state.points = self
            .ranges()
            .into_iter()
            .map(|range| {
                let (mut a, mut b) = (Matrix3::identity() * 1e-6, Vector3::zeros());
                for o in &self.observations[range] {
                    let ray = Vector3::new(
                        (o.pixel.x - cx) / (f * fx),
                        (o.pixel.y - cy) / (f * fy),
                        1.0,
                    );
                    let d = self.state.poses[o.keyframe].rotation.inverse() * ray.normalize();
                    let across = Matrix3::identity() - d * d.transpose();
                    a += across;
                    b += across * centres[o.keyframe];
                }
                a.try_inverse().map_or(centres[0], |inv| inv * b)
            })
            .collect();
    }

    /// Uses the observations within `px`, of points with two or more.
    fn gate(&mut self, px: f64) {
        for k in 0..self.observations.len() {
            self.used[k] = self
                .residual(&self.state, &self.observations[k])
                .is_some_and(|(_, r)| r.norm() < px);
        }
        for range in self.ranges() {
            if self.used[range.clone()].iter().filter(|&&u| u).count() < 2 {
                self.used[range].fill(false);
            }
        }
    }

    fn cost(&self, state: &State, huber: f64) -> f64 {
        let mut cost = 0.0;
        for (o, _) in self.observations.iter().zip(&self.used).filter(|o| *o.1) {
            let e = self
                .residual(state, o)
                .map_or(1e3 * huber, |(_, r)| r.norm());
            cost += if e < huber {
                e * e
            } else {
                huber * (2.0 * e - huber)
            };
        }
        for (pose, tracker) in state.poses.iter().zip(&self.tracker) {
            cost += (pose.centre() - tracker.centre()).norm_squared() / self.prior.0.powi(2);
            let turned = pose.rotation * tracker.rotation.inverse();
            cost += turned.angle().powi(2) / self.prior.1.powi(2);
        }
        cost
    }

    /// Levenberg-Marquardt from the current state, on the used observations.
    /// Poses move by `(phi, rho)` on the left: `p' = Exp(phi) p + rho`.
    fn solve(&mut self, huber: f64) -> Result<(), String> {
        let n = self.state.poses.len();
        let size = 6 * n + 1;
        let ranges = self.ranges();
        let (fx, fy, _, _) = self.intrinsics;
        let mut lambda = 1e-3;
        let mut cost = self.cost(&self.state, huber);
        for _ in 0..15 {
            // The normal equations: cameras (with the focal length last),
            // points, and the blocks between them per observation.
            let mut h_pose = vec![Matrix6::<f64>::zeros(); n];
            let mut h_pose_focal = vec![Vector6::<f64>::zeros(); n];
            let mut g_pose = vec![Vector6::<f64>::zeros(); n];
            let (mut h_focal, mut g_focal) = (0.0, 0.0);
            let mut h_point = vec![Matrix3::<f64>::zeros(); self.points];
            let mut g_point = vec![Vector3::<f64>::zeros(); self.points];
            let mut focal_point = vec![Vector3::<f64>::zeros(); self.points];
            let mut cross = vec![Matrix6x3::<f64>::zeros(); self.observations.len()];
            let f = self.state.log_focal.exp();
            for (k, o) in self.observations.iter().enumerate() {
                if !self.used[k] {
                    continue;
                }
                let Some((p, r)) = self.residual(&self.state, o) else {
                    continue;
                };
                let e = r.norm();
                let w = if e > huber { huber / e } else { 1.0 };
                let (a, b) = (f * fx / p.z, f * fy / p.z);
                let j_p = Matrix2x3::new(a, 0.0, -a * p.x / p.z, 0.0, b, -b * p.y / p.z);
                let mut j_pose = SMatrix::<f64, 2, 6>::zeros();
                j_pose
                    .fixed_view_mut::<2, 3>(0, 0)
                    .copy_from(&(-j_p * p.cross_matrix()));
                j_pose.fixed_view_mut::<2, 3>(0, 3).copy_from(&j_p);
                let j_point = j_p * self.state.poses[o.keyframe].rotation.to_rotation_matrix();
                let j_focal = Vector2::new(a * p.x, b * p.y);
                h_pose[o.keyframe] += j_pose.transpose() * j_pose * w;
                h_pose_focal[o.keyframe] += j_pose.transpose() * j_focal * w;
                g_pose[o.keyframe] += j_pose.transpose() * r * w;
                h_focal += j_focal.norm_squared() * w;
                g_focal += j_focal.dot(&r) * w;
                h_point[o.point] += j_point.transpose() * j_point * w;
                g_point[o.point] += j_point.transpose() * r * w;
                focal_point[o.point] += j_point.transpose() * j_focal * w;
                cross[k] = j_pose.transpose() * j_point * w;
            }
            for (i, (pose, tracker)) in self.state.poses.iter().zip(&self.tracker).enumerate() {
                // Centre: d/drho = -R^T; rotation: d/dphi = I (small angles).
                let j_c = -pose.rotation.inverse().to_rotation_matrix().into_inner();
                let wc = 1.0 / self.prior.0.powi(2);
                let wr = 1.0 / self.prior.1.powi(2);
                let dc = pose.centre() - tracker.centre();
                let dr = (pose.rotation * tracker.rotation.inverse()).scaled_axis();
                for d in 0..3 {
                    h_pose[i][(d, d)] += wr;
                    h_pose[i][(d + 3, d + 3)] += wc;
                    g_pose[i][d] += wr * dr[d];
                }
                let g = j_c.transpose() * dc * wc;
                for d in 0..3 {
                    g_pose[i][d + 3] += g[d];
                }
            }
            let accepted = loop {
                if lambda > 1e6 {
                    break None;
                }
                let mut s = DMatrix::<f64>::zeros(size, size);
                let mut b = DVector::<f64>::zeros(size);
                for i in 0..n {
                    let mut h = h_pose[i];
                    for d in 0..6 {
                        h[(d, d)] *= 1.0 + lambda;
                    }
                    s.fixed_view_mut::<6, 6>(6 * i, 6 * i).copy_from(&h);
                    s.fixed_view_mut::<1, 6>(6 * n, 6 * i)
                        .copy_from(&h_pose_focal[i].transpose());
                    b.fixed_rows_mut::<6>(6 * i).copy_from(&-g_pose[i]);
                }
                s[(6 * n, 6 * n)] = h_focal * (1.0 + lambda) + 1e-9;
                b[6 * n] = -g_focal;
                // Eliminate the points into the lower triangle.
                let mut inverse = vec![Matrix3::zeros(); self.points];
                for (l, range) in ranges.iter().enumerate() {
                    let mut v = h_point[l];
                    for d in 0..3 {
                        v[(d, d)] = v[(d, d)] * (1.0 + lambda) + 1e-3;
                    }
                    let Some(inv) = v.try_inverse() else {
                        continue;
                    };
                    inverse[l] = inv;
                    let used = || range.clone().filter(|&k| self.used[k]);
                    let vf = inv * focal_point[l];
                    let vg = inv * g_point[l];
                    s[(6 * n, 6 * n)] -= focal_point[l].dot(&vf);
                    b[6 * n] += focal_point[l].dot(&vg);
                    for p in used() {
                        let i = self.observations[p].keyframe;
                        let y = cross[p] * inv;
                        let mut row = s.fixed_view_mut::<1, 6>(6 * n, 6 * i);
                        row -= (cross[p] * vf).transpose();
                        let mut part = b.fixed_rows_mut::<6>(6 * i);
                        part += cross[p] * vg;
                        for q in used().take_while(|&q| q <= p) {
                            let j = self.observations[q].keyframe;
                            let mut block = s.fixed_view_mut::<6, 6>(6 * i, 6 * j);
                            block -= y * cross[q].transpose();
                        }
                    }
                }
                let Some(cholesky) = s.cholesky() else {
                    lambda *= 5.0;
                    continue;
                };
                let step = cholesky.solve(&b);
                let mut next = self.state.clone();
                next.log_focal += step[6 * n];
                for (i, pose) in next.poses.iter_mut().enumerate() {
                    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(
                        step[6 * i],
                        step[6 * i + 1],
                        step[6 * i + 2],
                    ));
                    pose.rotation = turn * pose.rotation;
                    pose.translation =
                        turn * pose.translation + step.fixed_rows::<3>(6 * i + 3).into_owned();
                }
                for (l, range) in ranges.iter().enumerate() {
                    let mut g = g_point[l] + focal_point[l] * step[6 * n];
                    for k in range.clone().filter(|&k| self.used[k]) {
                        let i = self.observations[k].keyframe;
                        g += cross[k].transpose() * step.fixed_rows::<6>(6 * i);
                    }
                    next.points[l] -= inverse[l] * g;
                }
                let new_cost = self.cost(&next, huber);
                if new_cost < cost {
                    lambda = (lambda / 5.0).max(1e-7);
                    break Some((next, new_cost));
                }
                lambda *= 5.0;
            };
            let Some((next, new_cost)) = accepted else {
                break;
            };
            let gain = cost - new_cost;
            self.state = next;
            cost = new_cost;
            if gain < 1e-4 * cost {
                break;
            }
        }
        if cost.is_finite() {
            Ok(())
        } else {
            Err("the path's bundle adjustment diverged".into())
        }
    }

    fn finish(self) -> RefinedPath {
        let mut points = Vec::new();
        let (mut observations, mut squares) = (0, 0.0);
        for (l, range) in self.ranges().into_iter().enumerate() {
            let mut first = None;
            for k in range.filter(|&k| self.used[k]) {
                let o = &self.observations[k];
                if let Some((p, r)) = self.residual(&self.state, o) {
                    observations += 1;
                    squares += r.norm_squared();
                    if p.norm() < 15.0 {
                        first.get_or_insert(*o);
                    }
                }
            }
            if let Some(o) = first {
                points.push(PathPoint {
                    position: self.state.points[l],
                    keyframe: o.keyframe,
                    pixel: o.pixel,
                });
            }
        }
        RefinedPath {
            poses: self.state.poses,
            focal_factor: self.state.log_focal.exp(),
            points,
            observations,
            rms_px: (squares / observations.max(1) as f64).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A room's walls seen from a loop inside it, tracked with a drift and a
    /// focal length 5 % short: the refinement finds the path and the focal
    /// length again. The matches are given, not computed.
    #[test]
    fn closes_a_drifted_loop_and_finds_the_focal_length() {
        let (true_f, assumed_f) = (315.0, 300.0);
        let camera = Camera::pinhole(1, 360, 640, assumed_f, assumed_f, 180.0, 320.0);
        let options = PathOptions {
            prior_m: 0.3,
            ..Default::default()
        };
        let mut path = Path::new(camera, options);
        // Points on a ring of radius 3 m, at several heights and depths.
        let points: Vec<Vector3<f64>> = (0..900)
            .map(|k| {
                let a = k as f64 * 0.618 * std::f64::consts::TAU;
                let r = 2.5 + (k % 7) as f64 * 0.2;
                Vector3::new(
                    r * a.cos(),
                    ((k * 37) % 100) as f64 * 0.04 - 2.0,
                    r * a.sin(),
                )
            })
            .collect();
        let n = 40;
        let truth: Vec<WorldToCamera> = (0..n)
            .map(|i| {
                // One and a quarter turns, looking outwards.
                let a = i as f64 / n as f64 * 1.25 * std::f64::consts::TAU;
                let centre = Vector3::new(0.8 * a.cos(), 0.1 * (3.0 * a).sin(), 0.8 * a.sin());
                let forward = Vector3::new(a.cos(), 0.0, a.sin());
                let down = Vector3::y();
                let right = down.cross(&forward);
                let r =
                    Matrix3::from_rows(&[right.transpose(), down.transpose(), forward.transpose()]);
                let rotation = UnitQuaternion::from_matrix(&r);
                WorldToCamera {
                    rotation,
                    translation: -(rotation * centre),
                }
            })
            .collect();
        for (i, pose) in truth.iter().enumerate() {
            let drift = i as f64 / n as f64;
            let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.05 * drift, 0.0));
            let rotation = pose.rotation * turn;
            let centre = pose.centre() + Vector3::new(0.15, -0.05, 0.1) * drift;
            let tracks = points
                .iter()
                .enumerate()
                .filter_map(|(l, x)| {
                    let p = pose.apply(x);
                    let uv = Vector2::new(true_f * p.x / p.z + 180.0, true_f * p.y / p.z + 320.0);
                    (p.z > 0.2 && uv.x > 0.0 && uv.x < 360.0 && uv.y > 0.0 && uv.y < 640.0)
                        .then_some((l as u64, uv))
                })
                .collect();
            path.keyframes.push(Keyframe {
                mapped: Vec::new(),
                pose: WorldToCamera {
                    rotation,
                    translation: -(rotation * centre),
                },
                tracks,
                corners: FeatureSet {
                    keypoints: Vec::new(),
                    descriptors: Vec::new(),
                },
                descriptors: Vec::new(),
            });
        }
        let refined = path.refine().unwrap();
        assert!(
            (refined.focal_factor - true_f / assumed_f).abs() < 2e-3,
            "focal x{}",
            refined.focal_factor
        );
        assert!(refined.rms_px < 0.1, "rms {}", refined.rms_px);
        // The shape: distances between keyframes, whatever the frame.
        let distance =
            |p: &[WorldToCamera], a: usize, b: usize| (p[a].centre() - p[b].centre()).norm();
        for (a, b) in [(0, 16), (0, 32), (8, 39), (5, 20)] {
            let (got, want) = (distance(&refined.poses, a, b), distance(&truth, a, b));
            assert!((got - want).abs() < 0.03, "{a}-{b}: {got} vs {want}");
        }
        // The revisit is planned for matching.
        let pairs = path.plan(&points);
        assert!(pairs.iter().any(|&(i, j)| j - i > 25), "{pairs:?}");
        assert!(pairs.len() < n * (n - 1) / 2);
    }
}
