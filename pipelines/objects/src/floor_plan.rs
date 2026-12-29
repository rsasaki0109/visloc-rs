//! A home's floor plan from a phone's walk through it, while it walks.
//!
//! A tracker (VIO) gives poses and feature tracks, in metres and with z up; a
//! single-image depth network gives, for some frames, a disparity map that is
//! right only up to a scale and an offset. [`FloorPlanner`] joins them:
//!
//! 1. Each disparity map is fitted, `1 / depth = a * disparity + b`, to the
//!    tracks' triangulated points, to the floor and the ceiling (two level
//!    planes that all frames share) and to the walls found so far.
//! 2. Just below the ceiling, above most furniture, windows and door openings,
//!    what is upright is a wall. Its points vote on a grid, turned to
//!    the walls' main direction; the space the rays cross votes against.
//! 3. Lines with enough votes cut the grid into cells; a minimum cut labels
//!    them inside or outside. Lines that a wall fills part the inside into
//!    rooms. Where the phone walked through such a wall there is a door.
//!
//! Walls are taken to stand at right angles. The part of a room that the
//! phone never saw is guessed, and rooms it never entered are left out. Windows are not found.

use std::collections::{HashMap, VecDeque};

use nalgebra::{Isometry3, Matrix2, Point2, Vector2, Vector3};

use crate::metric::{triangulate, BearingObservation, TriangulationParams};

/// Frames a disparity map may lag behind, and that an unseen track is kept.
const RECENT_FRAMES: usize = 150;
const MAX_OBSERVATIONS: usize = 64;
/// Metres per grid cell.
const CELL: f64 = 0.05;
/// Wall points lie this far below the ceiling.
const BAND: (f64, f64) = (0.33, 0.03);
/// Rise per depth of the rays that measure the ceiling. A depth network sees
/// a ceiling at a flatter angle too near: by 2 to 4 % at 0.3 to 0.45, by 5 to
/// 14 % below (docs/floor_plan.md).
const STEEP: f64 = 0.45;
/// Other settings for [`FloorPlanner::trial`]: [`STEEP`], [`BAND`]'s first.
const OTHERS: [(f64, f64); 4] = [(0.0, 0.33), (0.3, 0.45), (0.45, 0.24), (0.6, 0.33)];
/// Votes (one a frame, less from afar) for a place that was looked at.
const LOOKED_AT: f64 = 0.6;
/// Metres; shorter stretches that nobody looked at do not matter.
const SHORTEST_UNSEEN: f64 = 0.3;
/// Between two rooms.
const THICKEST_WALL: f64 = 0.3;
/// Bins of heights around the phone's usual height, 2 cm each.
const HEIGHTS: (f64, f64, usize) = (-2.2, 0.02, 220);
/// Earlier frames fitted again with every new one.
const REFITS: usize = 5;
/// Disparity maps kept, which bounds the time an update takes.
const MAX_MAPS: usize = 160;
/// Directions a wall faces: +x, -x, +y, -y of the plan.
const FACING: [Vector2<f64>; 4] = [
    Vector2::new(1.0, 0.0),
    Vector2::new(-1.0, 0.0),
    Vector2::new(0.0, 1.0),
    Vector2::new(0.0, -1.0),
];

/// A room; its outline is counter-clockwise, with right angles.
#[derive(Debug, Clone, PartialEq)]
pub struct Room {
    pub outline: Vec<Point2<f64>>,
    pub area: f64,
    /// Stretches of the outline that no camera has looked at near the ceiling
    /// yet: guesses. Where rays went through (an opening) is looked at.
    pub unseen: Vec<(Point2<f64>, Point2<f64>)>,
}

impl Room {
    fn contains(&self, p: Vector2<f64>) -> bool {
        let mut inside = false;
        for (i, a) in self.outline.iter().enumerate() {
            let b = self.outline[(i + 1) % self.outline.len()];
            // Right angles: only the sides along y count.
            inside ^= (a.y > p.y) != (b.y > p.y) && p.x < a.x;
        }
        inside
    }

    /// How much of the outline was looked at, 0 to 1.
    pub fn seen(&self) -> f64 {
        let n = self.outline.len();
        let around: f64 = (0..n)
            .map(|i| (self.outline[(i + 1) % n] - self.outline[i]).norm())
            .sum();
        let missing: f64 = self.unseen.iter().map(|(a, b)| (b - a).norm()).sum();
        1.0 - missing / around.max(1e-9)
    }
}

/// An opening the phone went through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Door {
    pub from: Point2<f64>,
    pub to: Point2<f64>,
}

/// In the plan's axes, along the walls: world x, y turned by `-yaw`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FloorPlan {
    pub yaw: f64,
    /// World heights; the ceiling is `None` until enough of it was seen, and
    /// there are no rooms before.
    pub floor: Option<f64>,
    pub ceiling: Option<f64>,
    /// The largest first.
    pub rooms: Vec<Room>,
    pub doors: Vec<Door>,
}

impl FloorPlan {
    /// A world point in the plan's axes.
    pub fn to_plan(&self, x: f64, y: f64) -> Point2<f64> {
        let (s, c) = self.yaw.sin_cos();
        Point2::new(c * x + s * y, c * y - s * x)
    }
}

#[derive(Clone)]
struct Track {
    observations: Vec<BearingObservation>,
    last_seen: usize,
}

/// A pixel's ray in the world (unit depth), and what is on it.
#[derive(Clone)]
struct DepthFrame {
    center: Vector3<f64>,
    width: usize,
    rays: Vec<Vector3<f64>>,
    disparity: Vec<f64>,
    /// Tracks seen in the frame: key, disparity there.
    anchors: Vec<(u64, f64)>,
    camera_from_world: Isometry3<f64>,
    fit: Option<(f64, f64)>,
    /// The fit to the anchors alone, if there are enough.
    own: Option<(f64, f64)>,
}

/// `normal . x = offset`; a wall ends at `ends` along `along`.
#[derive(Clone)]
struct Plane {
    normal: Vector3<f64>,
    offset: f64,
    wall: Option<(Vector3<f64>, f64, f64)>,
}

#[derive(Clone)]
struct RecentFrame {
    id: u64,
    camera_to_world: Isometry3<f64>,
    seen: Vec<(u64, f64, f64)>,
}

#[derive(Clone)]
pub struct FloorPlanner {
    focal: (f64, f64),
    principal_point: (f64, f64),
    triangulation: TriangulationParams,
    tracks: HashMap<u64, Track>,
    points: HashMap<u64, Vector3<f64>>,
    /// Added to track numbers, so that they stay unique after a restart.
    numbering: u64,
    recent: VecDeque<RecentFrame>,
    frames: usize,
    path: Vec<Vector2<f64>>,
    depths: Vec<DepthFrame>,
    next_refit: usize,
    planes: Vec<Plane>,
    plan: FloorPlan,
    /// [`STEEP`] and [`BAND`]'s first.
    steep: f64,
    band: f64,
}

impl FloorPlanner {
    /// For a pinhole camera, in the pixels that tracks come in.
    pub fn new(focal: (f64, f64), principal_point: (f64, f64)) -> Self {
        Self {
            focal,
            principal_point,
            triangulation: TriangulationParams {
                max_ray_error_rad: 0.4f64.to_radians(),
                min_parallax_rad: 4f64.to_radians(),
                ..Default::default()
            },
            tracks: HashMap::new(),
            points: HashMap::new(),
            numbering: 0,
            recent: VecDeque::new(),
            frames: 0,
            path: Vec::new(),
            depths: Vec::new(),
            next_refit: 0,
            planes: Vec::new(),
            plan: FloorPlan::default(),
            steep: STEEP,
            band: BAND.0,
        }
    }

    pub fn plan(&self) -> &FloorPlan {
        &self.plan
    }

    /// Disparity maps in use: those whose scale could be found.
    pub fn fitted(&self) -> usize {
        self.depths.iter().filter(|d| d.fit.is_some()).count()
    }

    /// A tracked frame: its pose (x right, y down, z forward; world z up,
    /// metres) and the tracks seen in it, `(track, x, y)`.
    pub fn add_frame(
        &mut self,
        id: u64,
        camera_to_world: Isometry3<f64>,
        mut seen: Vec<(u64, f64, f64)>,
    ) {
        self.frames += 1;
        let at = camera_to_world.translation.vector.xy();
        if self.path.last().is_none_or(|p| (p - at).norm() > 0.03) {
            self.path.push(at);
        }
        for s in &mut seen {
            s.0 += self.numbering;
            if self.points.contains_key(&s.0) {
                continue;
            }
            let t = self.tracks.entry(s.0).or_insert(Track {
                observations: Vec::new(),
                last_seen: 0,
            });
            t.last_seen = self.frames;
            t.observations.push(BearingObservation {
                camera_to_world,
                bearing: Vector3::new(
                    (s.1 - self.principal_point.0) / self.focal.0,
                    (s.2 - self.principal_point.1) / self.focal.1,
                    1.0,
                )
                .normalize(),
            });
            if t.observations.len() > MAX_OBSERVATIONS {
                let mut i = 0;
                t.observations.retain(|_| {
                    i += 1;
                    i % 2 == 1
                });
            }
        }
        self.recent.push_back(RecentFrame {
            id,
            camera_to_world,
            seen,
        });
        if self.recent.len() > RECENT_FRAMES {
            self.recent.pop_front();
        }
        if self.frames.is_multiple_of(RECENT_FRAMES) {
            self.place_tracks();
            let oldest = self.frames - RECENT_FRAMES;
            self.tracks.retain(|_, t| t.last_seen > oldest);
        }
    }

    /// The disparity (any scale and offset; larger is nearer), row by row, of
    /// the whole picture of a frame given to [`Self::add_frame`] before, and
    /// the tracked picture's width. About 60 x 110 is enough. Updates the
    /// plan; false if the frame is not known or the map is not usable.
    pub fn add_depth(&mut self, id: u64, picture_width: f64, width: usize, map: &[f32]) -> bool {
        let Some(frame) = self.recent.iter().rfind(|f| f.id == id) else {
            return false;
        };
        let height = map.len().checked_div(width).unwrap_or(0);
        if width < 8 || height < 8 || map.len() != width * height {
            return false;
        }
        if map.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let scale = width as f64 / picture_width;
        let rotation = frame.camera_to_world.rotation;
        let rays = (0..width * height)
            .map(|i| {
                let x = ((i % width) as f64 + 0.5) / scale - 0.5;
                let y = ((i / width) as f64 + 0.5) / scale - 0.5;
                rotation
                    * Vector3::new(
                        (x - self.principal_point.0) / self.focal.0,
                        (y - self.principal_point.1) / self.focal.1,
                        1.0,
                    )
            })
            .collect();
        let anchors = frame
            .seen
            .iter()
            .filter_map(|&(track, x, y)| {
                let (x, y) = ((x + 0.5) * scale, (y + 0.5) * scale);
                let inside = x >= 0.0 && y >= 0.0 && x < width as f64 && y < height as f64;
                inside.then(|| (track, f64::from(map[y as usize * width + x as usize])))
            })
            .collect();
        if self.depths.len() >= MAX_MAPS {
            // Every other one of the older three quarters goes.
            let mut i = 0;
            self.depths.retain(|_| {
                i += 1;
                i % 2 == 1 || i > MAX_MAPS * 3 / 4
            });
        }
        self.depths.push(DepthFrame {
            center: frame.camera_to_world.translation.vector,
            width,
            rays,
            disparity: map.iter().map(|v| f64::from(*v)).collect(),
            anchors,
            camera_from_world: frame.camera_to_world.inverse(),
            fit: None,
            own: None,
        });
        self.place_tracks();
        let newest = self.depths.len() - 1;
        self.fit(newest);
        for _ in 0..REFITS.min(newest) {
            self.next_refit = (self.next_refit + 1) % newest;
            self.fit(self.next_refit);
        }
        self.update();
        true
    }

    /// Fits every frame again to what all of them show, `rounds` times: for the
    /// end of a walk (3 is plenty).
    pub fn refine(&mut self, rounds: usize) {
        for _ in 0..rounds {
            for i in 0..self.depths.len() {
                self.fit(i);
            }
            self.update();
        }
    }

    /// How far the plan can be trusted, 0 to 1: the mean of all [`Self::trial`]s.
    /// In tests with real rooms most plans that were badly wrong had less than
    /// 0.8, and nearly all good ones more.
    pub fn agreement(&self, rounds: usize) -> f64 {
        let trials = (0..Self::TRIALS).map(|i| self.trial(i, rounds));
        trials.sum::<f64>() / Self::TRIALS as f64
    }

    /// How many slightly other settings there are.
    pub const TRIALS: usize = OTHERS.len();

    /// The overlap, 0 to 1, with the plan that the `i`th of some slightly other
    /// settings makes of the same walk, found anew from the frames' own scales
    /// in `rounds` rounds. For after [`Self::refine`]; takes as long.
    pub fn trial(&self, i: usize, rounds: usize) -> f64 {
        let mut other = self.clone();
        (other.steep, other.band) = OTHERS[i % OTHERS.len()];
        for d in &mut other.depths {
            d.fit = d.own;
        }
        other.plan = FloorPlan {
            yaw: self.plan.yaw,
            ..Default::default()
        };
        other.planes.clear();
        other.update();
        other.refine(rounds);
        overlap(&self.plan, &other.plan)
    }

    /// Forgets the tracks and the frames awaiting a disparity map, not the plan:
    /// for a tracker that restarted in the same world.
    pub fn restart_tracks(&mut self) {
        self.place_tracks();
        self.tracks.clear();
        self.recent.clear();
        self.numbering += 1 << 32;
    }

    fn place_tracks(&mut self) {
        for (key, t) in &self.tracks {
            if t.observations.len() >= 8 {
                if let Some(p) = triangulate(&t.observations, &self.triangulation) {
                    self.points.insert(*key, p.coords);
                }
            }
        }
        let points = &self.points;
        self.tracks.retain(|key, _| !points.contains_key(key));
    }

    /// Disparity and `1 / depth` where the frame sees triangulated points.
    fn anchors(&self, d: &DepthFrame) -> Vec<(f64, f64)> {
        d.anchors
            .iter()
            .filter_map(|(track, v)| {
                let p = self.points.get(track)?;
                let z = d.camera_from_world.transform_point(&(*p).into()).z;
                (z > 0.3).then_some((*v, 1.0 / z))
            })
            .collect()
    }

    /// Moves the floor and the ceiling to where all frames' anchors want them:
    /// least squares over both heights and every frame's fit at once.
    fn adjust(&self, floor: f64, ceiling: f64) -> (f64, f64) {
        struct View {
            fit: Vector2<f64>,
            anchors: Vec<(f64, f64)>,
            /// Per level, its height over the camera and its pixels:
            /// disparity, and the ray's rise per depth.
            levels: [(f64, Vec<(f64, f64)>); 2],
        }
        let mut heights = [floor, ceiling];
        let mut views: Vec<View> = Vec::new();
        for d in &self.depths {
            let (Some((a, b)), anchors) = (d.fit, self.anchors(d)) else {
                continue;
            };
            if anchors.len() < 5 {
                continue;
            }
            let on = |level: f64| {
                let gap = level - d.center.z;
                let pixels = (0..d.rays.len())
                    .step_by(3)
                    .filter(|&i| {
                        let (rise, inverse) = (d.rays[i].z, a * d.disparity[i] + b);
                        rise / gap > 0.12
                            && (gap < 0.0 || rise > self.steep)
                            && (rise / inverse.max(0.05) - gap).abs() < 0.12
                    })
                    .map(|i| (d.disparity[i], d.rays[i].z))
                    .collect();
                (d.center.z, pixels)
            };
            views.push(View {
                fit: Vector2::new(a, b),
                levels: heights.map(on),
                anchors,
            });
        }
        for _ in 0..8 {
            let mut m = Matrix2::identity() * 1e-3;
            let mut v = Vector2::zeros();
            let mut parts = Vec::new();
            for view in &views {
                // Normal equations of the fit (a, b) and the two steps.
                let (mut aa, mut ah) = (Matrix2::identity() * 1e-9, Matrix2::zeros());
                let (mut hh, mut ay, mut hy) =
                    (Matrix2::zeros(), Vector2::zeros(), Vector2::zeros());
                let mut add = |x: Vector2<f64>, h: Vector2<f64>, y: f64, weight: f64| {
                    let w = weight / (x.dot(&view.fit) - y).abs().max(0.01);
                    aa += x * x.transpose() * w;
                    ah += x * h.transpose() * w;
                    hh += h * h.transpose() * w;
                    ay += x * y * w;
                    hy += h * y * w;
                };
                for &(disparity, inverse) in &view.anchors {
                    let x = Vector2::new(disparity, 1.0);
                    let off = ((x.dot(&view.fit) - inverse).abs() / 0.05).max(1.0);
                    let weight = 1.0 / (off * off * view.anchors.len().max(20) as f64);
                    add(x, Vector2::zeros(), inverse, weight);
                }
                for (k, (center, pixels)) in view.levels.iter().enumerate() {
                    let gap = heights[k] - center;
                    let n = pixels.len() as f64;
                    if n < 5.0 {
                        continue;
                    }
                    for &(disparity, rise) in pixels {
                        let mut h = Vector2::zeros();
                        h[k] = rise / (gap * gap);
                        let weight = (n / 20.0).min(1.0) / n;
                        add(Vector2::new(disparity, 1.0), h, rise / gap, weight);
                    }
                }
                let Some(inverse) = aa.try_inverse() else {
                    parts.push(None);
                    continue;
                };
                m += hh - ah.transpose() * inverse * ah;
                v += hy - ah.transpose() * inverse * ay;
                parts.push(Some((inverse, ah, ay)));
            }
            let Some(step) = m.try_inverse().map(|m| (m * v).map(|s| s.clamp(-0.1, 0.1))) else {
                break;
            };
            for (view, part) in views.iter_mut().zip(parts) {
                if let Some((inverse, ah, ay)) = part {
                    view.fit = inverse * (ay - ah * step);
                }
            }
            heights[0] += step[0];
            heights[1] += step[1];
        }
        (heights[0], heights[1])
    }

    fn fit(&mut self, i: usize) {
        let nearest = (0..self.depths.len())
            .filter(|&k| self.depths[k].fit.is_some())
            .min_by_key(|&k| k.abs_diff(i))
            .and_then(|k| self.depths[k].fit);
        let d = &self.depths[i];
        let anchors = self.anchors(d);
        let own = (anchors.len() >= 12)
            .then(|| d.solve(&anchors, &[], anchor_start(&anchors)))
            .flatten();
        let mut starts: Vec<(f64, f64)> = d.fit.or(nearest).into_iter().collect();
        if anchors.len() >= 8 {
            starts.push(own.unwrap_or_else(|| anchor_start(&anchors)));
        }
        let start = match (self.plan.floor, self.plan.ceiling) {
            (Some(floor), Some(ceiling)) => d.guess(&anchors, floor, ceiling, starts),
            _ if d.fit.is_none() && anchors.len() >= 8 => starts.last().copied(),
            _ => starts.first().copied(),
        };
        let Some(start) = start else {
            return;
        };
        let fit = d.solve(&anchors, &self.planes, start);
        self.depths[i].own = own;
        self.depths[i].fit = fit;
    }

    /// Floor, ceiling, walls and rooms from the fitted frames.
    fn update(&mut self) {
        let clouds = |fit: fn(&DepthFrame) -> Option<(f64, f64)>| -> Vec<Cloud> {
            let cloud = |d: &DepthFrame| Some(d.cloud(fit(d)?));
            self.depths.iter().filter_map(cloud).collect()
        };
        let own = levels(&clouds(|d| d.own), self.steep);
        let clouds = clouds(|d| d.fit);
        let all = levels(&clouds, self.steep);
        // Stay with the known heights, unless the level points are elsewhere:
        // a first guess may have been a table.
        let keep = |known: Option<f64>, own: Option<f64>, all: Option<f64>| {
            let far = |other: &f64, by: f64| known.is_some_and(|k| (k - other).abs() > by);
            let other = own.filter(|o| far(o, 0.4)).or(all.filter(|a| far(a, 0.2)));
            other.or(known).or(own).or(all)
        };
        let mut floor = keep(self.plan.floor, own.0, all.0);
        let mut ceiling = keep(self.plan.ceiling, own.1, all.1);
        if let (Some(f), Some(c)) = (floor, ceiling) {
            let (f, c) = self.adjust(f, c);
            (floor, ceiling) = (Some(f), Some(c));
        }
        self.plan.floor = floor;
        self.plan.ceiling = ceiling;
        self.planes = [floor, ceiling]
            .into_iter()
            .flatten()
            .map(|z| Plane {
                normal: Vector3::z(),
                offset: z,
                wall: None,
            })
            .collect();
        let (Some(floor), Some(ceiling)) = (floor, ceiling) else {
            self.plan.rooms.clear();
            self.plan.doors.clear();
            return;
        };
        let Some(yaw) = main_direction(&clouds) else {
            return;
        };
        // Quarter turns look the same: keep the plan from jumping.
        let quarter = std::f64::consts::FRAC_PI_2;
        self.plan.yaw = yaw + quarter * ((self.plan.yaw - yaw) / quarter).round();
        let plan = &mut self.plan;
        let axes = FloorPlan {
            yaw: plan.yaw,
            ..Default::default()
        };
        let turn = |v: Vector2<f64>| axes.to_plan(v.x, v.y).coords;
        let path: Vec<_> = self.path.iter().map(|p| turn(*p)).collect();
        let votes = Votes::new(&clouds, &path, ceiling, self.band, &turn);
        let lines = votes.lines();
        let strongest = lines.iter().map(|l| l.strength).fold(0.0, f64::max);
        let (s, c) = plan.yaw.sin_cos();
        let world = |v: Vector2<f64>| Vector3::new(c * v.x - s * v.y, s * v.x + c * v.y, 0.0);
        for l in lines.iter().filter(|l| l.strength > 0.25 * strongest) {
            let axis = l.facing / 2;
            let normal = FACING[l.facing];
            self.planes.push(Plane {
                normal: world(normal),
                offset: l.position * normal[axis],
                wall: Some((world(FACING[2 * (1 - axis)]), l.ends.0, l.ends.1)),
            });
        }
        let (mut rooms, partitions) = votes.rooms(&lines);
        // What was only seen through a door is a guess.
        rooms.retain(|r| path.iter().any(|p| r.contains(*p)));
        plan.rooms = rooms;
        plan.doors = doors(&partitions, &path, &clouds, floor, &turn);
    }
}

/// A fitted frame's points and normals (towards the camera; zero if unknown).
struct Cloud {
    center: Vector3<f64>,
    points: Vec<Vector3<f64>>,
    normals: Vec<Vector3<f64>>,
    depths: Vec<f64>,
}

impl DepthFrame {
    fn normals(&self, points: &[Vector3<f64>]) -> Vec<Vector3<f64>> {
        let (w, h) = (self.width, points.len() / self.width);
        let mut normals = vec![Vector3::zeros(); points.len()];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let n = (points[i + w] - points[i - w]).cross(&(points[i + 1] - points[i - 1]));
                if let Some(n) = n.try_normalize(1e-12) {
                    normals[i] = n * (self.center - points[i]).dot(&n).signum();
                }
            }
        }
        normals
    }

    fn points(&self, (a, b): (f64, f64)) -> (Vec<Vector3<f64>>, Vec<f64>) {
        let depths: Vec<f64> = self
            .disparity
            .iter()
            .map(|d| 1.0 / (a * d + b).max(0.05))
            .collect();
        let points = self
            .rays
            .iter()
            .zip(&depths)
            .map(|(r, z)| self.center + r * *z)
            .collect();
        (points, depths)
    }

    fn cloud(&self, fit: (f64, f64)) -> Cloud {
        let (points, depths) = self.points(fit);
        Cloud {
            center: self.center,
            normals: self.normals(&points),
            points,
            depths,
        }
    }

    /// The best of `starts` and of fits that put two pixels on the floor or the
    /// ceiling: a network's scale jumps between frames, and [`Self::solve`]
    /// only improves a fit. Good is what puts many pixels on the floor and the
    /// ceiling and none beyond them.
    fn guess(
        &self,
        anchors: &[(f64, f64)],
        floor: f64,
        ceiling: f64,
        mut starts: Vec<(f64, f64)>,
    ) -> Option<(f64, f64)> {
        const ACROSS: usize = 5;
        const DOWN: usize = 12;
        let height = self.disparity.len() / self.width;
        // The disparity and `1 / depth` of some pixels if they are on a plane.
        let level: Vec<(f64, f64)> = (0..ACROSS * DOWN)
            .filter_map(|k| {
                let x = (2 * (k % ACROSS) + 1) * self.width / (2 * ACROSS);
                let y = (2 * (k / ACROSS) + 1) * height / (2 * DOWN);
                let i = y * self.width + x;
                let rise = self.rays[i].z;
                let plane = if rise < 0.0 { floor } else { ceiling };
                let inverse = rise / (plane - self.center.z);
                (inverse > 0.15).then_some((self.disparity[i], inverse))
            })
            .collect();
        for (k, p) in level.iter().enumerate() {
            for q in &level[k + 1..] {
                let a = (p.1 - q.1) / (p.0 - q.0);
                if a.is_finite() && a > 0.0 {
                    starts.push((a, p.1 - a * p.0));
                }
            }
        }
        let score = |&(a, b): &(f64, f64)| {
            let mut score = 0.0;
            for i in (0..self.rays.len()).step_by(7) {
                let z = self.center.z + self.rays[i].z / (a * self.disparity[i] + b).max(0.05);
                if (z - floor).abs() < 0.06 || (z - ceiling).abs() < 0.06 {
                    score += 1.0;
                } else if z < floor || z > ceiling {
                    score -= 1.0;
                }
            }
            let agree = |(d, inverse): &&(f64, f64)| (a * d + b - inverse).abs() < 0.05;
            score + 4.0 * anchors.iter().filter(agree).count() as f64
        };
        let mut best: Option<((f64, f64), f64)> = None;
        for start in starts {
            let s = score(&start);
            if best.is_none_or(|b| s > b.1) {
                best = Some((start, s));
            }
        }
        best.map(|b| b.0)
    }

    /// Reweighted least squares of `1 / depth` over the anchors and the pixels
    /// near each plane, closing in on the planes.
    fn solve(
        &self,
        anchors: &[(f64, f64)],
        planes: &[Plane],
        start: (f64, f64),
    ) -> Option<(f64, f64)> {
        const ROUNDS: usize = 12;
        let normals = if planes.iter().any(|p| p.wall.is_some()) {
            self.normals(&self.points(start).0)
        } else {
            Vec::new()
        };
        let ceiling = planes
            .iter()
            .filter(|p| p.wall.is_none())
            .map(|p| p.offset)
            .fold(f64::MIN, f64::max);
        // Per plane: its pixels as (disparity, 1 / depth on the plane, ray).
        let candidates: Vec<Vec<(f64, f64, Vector3<f64>)>> = planes
            .iter()
            .map(|p| {
                let gap = p.offset - self.center.dot(&p.normal);
                (0..self.rays.len())
                    .filter(|&i| p.wall.is_none() || normals[i].dot(&p.normal) > 0.8)
                    .filter_map(|i| {
                        let inverse = self.rays[i].dot(&p.normal) / gap;
                        (inverse > 0.12).then_some((self.disparity[i], inverse, self.rays[i]))
                    })
                    .collect()
            })
            .collect();
        let (mut a, mut b) = start;
        let mut covered = 0;
        for round in 0..ROUNDS {
            let tolerance = (0.35 * (1.0 - round as f64 / ROUNDS as f64)).max(0.08);
            let mut m = Matrix2::new(1e-9, 0.0, 0.0, 1e-9);
            let mut v = Vector2::zeros();
            let mut add = |disparity: f64, inverse: f64, weight: f64| {
                let x = Vector2::new(disparity, 1.0);
                let w = weight / (a * disparity + b - inverse).abs().max(0.01);
                m += x * x.transpose() * w;
                v += x * inverse * w;
            };
            for &(disparity, inverse) in anchors {
                let off = ((a * disparity + b - inverse).abs() / 0.05).max(1.0);
                add(
                    disparity,
                    inverse,
                    1.0 / (off * off * anchors.len().max(20) as f64),
                );
            }
            covered = 0;
            for (plane, pixels) in planes.iter().zip(&candidates) {
                let near: Vec<_> = pixels
                    .iter()
                    .filter(|(disparity, _, ray)| {
                        let p = self.center + ray / (a * disparity + b).max(0.05);
                        (p.dot(&plane.normal) - plane.offset).abs() < tolerance
                            && plane.wall.is_none_or(|(along, from, to)| {
                                let u = p.dot(&along);
                                u > from - 0.1 && u < to + 0.1 && p.z > ceiling - 0.8
                            })
                    })
                    .collect();
                if near.len() > 12 {
                    let n = near.len() as f64;
                    let weight = (n / 60.0).min(1.0) / n;
                    near.iter()
                        .for_each(|(disparity, inverse, _)| add(*disparity, *inverse, weight));
                    covered += near.len();
                }
            }
            let x = m.try_inverse()? * v;
            (a, b) = (x[0], x[1]);
        }
        // Until both levels are known, a frame may well show the other one.
        let levels = planes.iter().filter(|p| p.wall.is_none()).count();
        let held = covered > 40 || levels < 2 && anchors.len() >= 8;
        (a > 0.0 && b.is_finite() && held).then_some((a, b))
    }
}

/// A first scale from the middle anchor, without an offset.
fn anchor_start(anchors: &[(f64, f64)]) -> (f64, f64) {
    let middle = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let disparity = middle(anchors.iter().map(|a| a.0).collect());
    let inverse = middle(anchors.iter().map(|a| a.1).collect());
    (inverse / disparity.max(1e-6), 0.0)
}

/// Heights of the floor and the ceiling: where most level points are, below
/// and above the phone. A walk may start with the phone held low, so all of its
/// heights count, not the first.
fn levels(clouds: &[Cloud], steep: f64) -> (Option<f64>, Option<f64>) {
    let mut heights: Vec<f64> = clouds.iter().map(|c| c.center.z).collect();
    if heights.is_empty() {
        return (None, None);
    }
    heights.sort_by(f64::total_cmp);
    let usual = heights[heights.len() / 2];
    let (lowest, highest) = (heights[0], heights[heights.len() - 1]);
    let (low, step, bins) = (usual + HEIGHTS.0, HEIGHTS.1, HEIGHTS.2);
    let mut counts = vec![0.0; bins];
    let mut flat = vec![0.0; bins]; // the ceiling at a flat angle
    for c in clouds {
        for ((p, n), z) in c.points.iter().zip(&c.normals).zip(&c.depths) {
            let bin = ((p.z - low) / step).floor();
            if n.z.abs() > 0.93 && *z < 4.0 && bin >= 0.0 && (bin as usize) < bins {
                let rise = (p.z - c.center.z) / z;
                let counts = if rise > 0.0 && rise < steep {
                    &mut flat
                } else {
                    &mut counts
                };
                counts[bin as usize] += 1.0;
            }
        }
    }
    let peak = |counts: &[f64], from: f64, to: f64| {
        let index = |z: f64| ((z - low) / step).round() as usize;
        let smooth = |i: usize| -> f64 {
            counts[i.saturating_sub(2)..(i + 3).min(bins)]
                .iter()
                .sum::<f64>()
        };
        let best = (index(from)..index(to).min(bins))
            .max_by(|&i, &j| smooth(i).total_cmp(&smooth(j)))
            .filter(|&i| smooth(i) > 150.0)?;
        let around = best.saturating_sub(2)..(best + 3).min(bins);
        let height = |i: usize| low + (i as f64 + 0.5) * step;
        Some(around.map(|i| height(i) * counts[i]).sum::<f64>() / smooth(best))
    };
    let over = |counts: &[f64]| {
        let top = low + step * bins as f64;
        peak(counts, (usual + 0.5).max(highest + 0.1), top)
    };
    (
        peak(&counts, low, (usual - 0.6).min(lowest - 0.2).max(low)),
        over(&counts).or_else(|| over(&flat)),
    )
}

/// The area two plans of the same world share, over the area of both.
fn overlap(a: &FloorPlan, b: &FloorPlan) -> f64 {
    let world = |plan: &FloorPlan| {
        let (s, c) = plan.yaw.sin_cos();
        let corners = plan.rooms.iter().flat_map(|r| &r.outline);
        corners
            .map(|p| Vector2::new(c * p.x - s * p.y, s * p.x + c * p.y))
            .collect::<Vec<_>>()
    };
    let corners = [world(a), world(b)].concat();
    let Some(first) = corners.first() else {
        return 0.0;
    };
    let low = corners.iter().fold(*first, |l, p| l.inf(p));
    let size = (corners.iter().fold(*first, |h, p| h.sup(p)) - low) / CELL;
    let inside = |plan: &FloorPlan, p: Vector2<f64>| {
        let p = plan.to_plan(p.x, p.y).coords;
        plan.rooms.iter().any(|r| r.contains(p))
    };
    let (mut both, mut either) = (0, 0);
    for i in 0..=size.x as usize {
        for j in 0..=size.y as usize {
            let p = low + Vector2::new(i as f64, j as f64) * CELL;
            let (a, b) = (inside(a, p), inside(b, p));
            both += usize::from(a && b);
            either += usize::from(a || b);
        }
    }
    both as f64 / either.max(1) as f64
}

/// The walls' direction, modulo a quarter turn.
fn main_direction(clouds: &[Cloud]) -> Option<f64> {
    let mut sum = Vector2::zeros();
    for n in clouds.iter().flat_map(|c| &c.normals) {
        if n.z.abs() < 0.3 && n.norm_squared() > 0.5 {
            let (s, c) = (4.0 * n.y.atan2(n.x)).sin_cos();
            sum += Vector2::new(c, s);
        }
    }
    (sum.norm() > 1e-6).then(|| sum.y.atan2(sum.x) / 4.0)
}

/// The plan's grid: rays that crossed a cell, and walls seen in it by the way
/// they face.
struct Votes {
    origin: Vector2<f64>,
    size: [usize; 2],
    free: Vec<f64>,
    wall: [Vec<f64>; 4],
}

struct Line {
    facing: usize,
    position: f64,
    /// Metres of wall seen on it, more for walls seen often.
    strength: f64,
    ends: (f64, f64),
}

/// A wall between two rooms, on the line where `axis` has the value
/// `position`.
struct Partition {
    axis: usize,
    position: f64,
    ends: (f64, f64),
}

impl Votes {
    fn new(
        clouds: &[Cloud],
        path: &[Vector2<f64>],
        ceiling: f64,
        band: f64,
        turn: &dyn Fn(Vector2<f64>) -> Vector2<f64>,
    ) -> Self {
        // A frame's walls, one hit per degree around it.
        struct Hit {
            direction: Vector2<f64>,
            range: f64,
            normal: Vector2<f64>,
        }
        let mut views = Vec::new();
        let (mut low, mut high) = (
            Vector2::repeat(f64::INFINITY),
            Vector2::repeat(f64::NEG_INFINITY),
        );
        for p in path {
            (low, high) = (low.inf(p), high.sup(p));
        }
        for c in clouds {
            let center = turn(c.center.xy());
            let mut around: Vec<(Vec<f64>, Vector2<f64>)> = vec![Default::default(); 360];
            for ((p, n), z) in c.points.iter().zip(&c.normals).zip(&c.depths) {
                let in_band = p.z > ceiling - band && p.z < ceiling - BAND.1;
                if !in_band || n.z.abs() > 0.35 || n.norm_squared() < 0.5 || *z > 6.0 {
                    continue;
                }
                let d = turn(p.xy()) - center;
                let degree = d.y.atan2(d.x).to_degrees().round().rem_euclid(360.0) as usize % 360;
                around[degree].0.push(d.norm());
                around[degree].1 += turn(n.xy());
            }
            let hits: Vec<Hit> = around
                .into_iter()
                .enumerate()
                .filter(|(_, (ranges, _))| ranges.len() >= 2)
                .map(|(degree, (mut ranges, normal))| {
                    ranges.sort_by(f64::total_cmp);
                    let (s, c) = (degree as f64).to_radians().sin_cos();
                    Hit {
                        direction: Vector2::new(c, s),
                        range: ranges[ranges.len() / 2],
                        normal: normal.try_normalize(1e-9).unwrap_or_default(),
                    }
                })
                .collect();
            for h in &hits {
                let p = center + h.direction * h.range;
                (low, high) = (low.inf(&p), high.sup(&p));
            }
            views.push((center, hits));
        }
        let origin = low.add_scalar(-0.5);
        let extent = (high - origin).add_scalar(0.5) / CELL;
        let size = [extent.x as usize + 1, extent.y as usize + 1];
        let cells = size[0] * size[1];
        let mut votes = Self {
            origin,
            size,
            free: vec![0.0; cells],
            wall: std::array::from_fn(|_| vec![0.0; cells]),
        };
        // A frame votes once in a cell.
        let mut mine: HashMap<(usize, usize), f64> = HashMap::new();
        for (center, hits) in views {
            mine.clear();
            for h in hits {
                let weight = 1.0 / (1.0 + (h.range / 2.5).powi(2));
                let mut vote = |layer: usize, cell: [usize; 2]| {
                    if cell[0] < size[0] && cell[1] < size[1] {
                        let v = mine
                            .entry((layer, cell[0] * size[1] + cell[1]))
                            .or_insert(0.0);
                        *v = v.max(weight);
                    }
                };
                let steps = ((h.range - 0.1).max(0.0) / 0.04) as usize;
                for i in 0..steps {
                    vote(4, votes.cell(center + h.direction * (0.04 * i as f64)));
                }
                let at = votes.cell(center + h.direction * h.range);
                for (facing, normal) in FACING.iter().enumerate() {
                    if h.normal.dot(normal) < 0.9 {
                        continue;
                    }
                    // The hit is as wide as a degree is there.
                    let slant = (-h.direction.dot(normal)).max(0.2);
                    let half = (h.range * 0.0175 / CELL / slant / 2.0) as usize + 1;
                    let along = 1 - facing / 2;
                    for k in at[along].saturating_sub(half)..=at[along] + half {
                        let mut cell = at;
                        cell[along] = k;
                        vote(facing, cell);
                    }
                }
            }
            for (&(layer, cell), v) in &mine {
                if layer == 4 {
                    votes.free[cell] += v;
                } else {
                    votes.wall[layer][cell] += v;
                }
            }
        }
        votes
    }

    fn cell(&self, p: Vector2<f64>) -> [usize; 2] {
        let c = (p - self.origin) / CELL;
        [c.x.max(0.0) as usize, c.y.max(0.0) as usize]
    }

    /// The index of the cell at `across` on `axis` and `along` on the other.
    fn index(&self, axis: usize, across: usize, along: usize) -> usize {
        if axis == 0 {
            across * self.size[1] + along
        } else {
            along * self.size[1] + across
        }
    }

    /// Votes for a wall in the cells `across` ± 2, at each place along.
    fn profile(&self, facing: usize, across: usize) -> Vec<f64> {
        let axis = facing / 2;
        let near = across.saturating_sub(2)..(across + 3).min(self.size[axis]);
        (0..self.size[1 - axis])
            .map(|u| {
                near.clone()
                    .map(|k| self.wall[facing][self.index(axis, k, u)])
                    .sum()
            })
            .collect()
    }

    fn lines(&self) -> Vec<Line> {
        let mut lines = Vec::new();
        for facing in 0..4 {
            let axis = facing / 2;
            let (n, m) = (self.size[axis], self.size[1 - axis]);
            let at = |k: usize, u: usize| self.wall[facing][self.index(axis, k, u)];
            let strength: Vec<f64> = (0..n)
                .map(|k| {
                    let near = k.saturating_sub(1)..(k + 2).min(n);
                    let seen = |u: usize| near.clone().map(|k| at(k, u)).sum::<f64>().min(1.5);
                    (0..m).map(seen).sum::<f64>() * CELL
                })
                .collect();
            for k in 0..n {
                let best = strength[k];
                let earlier = &strength[k.saturating_sub(3)..k];
                let later = &strength[k + 1..(k + 4).min(n)];
                if best < 0.45
                    || earlier.iter().any(|s| *s >= best)
                    || later.iter().any(|s| *s > best)
                {
                    continue;
                }
                let (mut sum, mut total) = (0.0, 0.0);
                for i in k.saturating_sub(2)..(k + 3).min(n) {
                    let votes: f64 = (0..m).map(|u| at(i, u)).sum();
                    sum += votes * (i as f64 + 0.5);
                    total += votes;
                }
                let profile = self.profile(facing, k);
                let mut sorted = profile.clone();
                sorted.sort_by(f64::total_cmp);
                let enough = 0.25 * sorted[(m - 1) * 97 / 100];
                let first = profile.iter().position(|v| *v > enough).unwrap_or(0);
                let last = profile.iter().rposition(|v| *v > enough).unwrap_or(m - 1);
                let start = self.origin[1 - axis];
                lines.push(Line {
                    facing,
                    position: self.origin[axis] + CELL * sum / total,
                    strength: best,
                    ends: (
                        start + first as f64 * CELL,
                        start + (last + 1) as f64 * CELL,
                    ),
                });
            }
        }
        lines
    }

    /// How surely a wall stands at each place along a line (0 to 1), against
    /// the rays that passed there.
    fn evidence(&self, facing: usize, across: usize) -> Vec<f64> {
        let axis = facing / 2;
        let profile = self.profile(facing, across);
        let row = across.min(self.size[axis] - 1);
        (0..profile.len())
            .map(|u| {
                let near = &profile[u.saturating_sub(2)..(u + 3).min(profile.len())];
                let wall = near.iter().copied().fold(0.0, f64::max);
                let free = self.free[self.index(axis, row, u)];
                if wall > 0.3 {
                    wall / (wall + 0.5 * free + 0.2)
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn rooms(&self, lines: &[Line]) -> (Vec<Room>, Vec<Partition>) {
        // The cells' edges: the lines, with near ones joined, and the ends of
        // the grid.
        let edges: [Vec<f64>; 2] = std::array::from_fn(|axis| {
            let mut found: Vec<(f64, f64)> = lines
                .iter()
                .filter(|l| l.facing / 2 == axis)
                .map(|l| (l.position, l.strength))
                .collect();
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut joined: Vec<(f64, f64)> = Vec::new();
            for (p, s) in found {
                match joined.last_mut() {
                    Some(last) if p - last.0 < 0.09 => {
                        *last = ((last.0 * last.1 + p * s) / (last.1 + s), last.1 + s);
                    }
                    _ => joined.push((p, s)),
                }
            }
            let start = self.origin[axis];
            let end = start + self.size[axis] as f64 * CELL;
            std::iter::once(start)
                .chain(joined.into_iter().map(|j| j.0))
                .chain(std::iter::once(end))
                .collect()
        });
        let n = [edges[0].len() - 1, edges[1].len() - 1];
        let grid: [Vec<usize>; 2] = std::array::from_fn(|axis| {
            let cell = |e: &f64| ((e - self.origin[axis]) / CELL).round() as usize;
            edges[axis].iter().map(cell).collect()
        });
        // Evidence on each inner edge for the wall of a room before and after
        // it: the one before is closed by a wall facing back at it.
        let evidence: [Vec<[Vec<f64>; 2]>; 2] = std::array::from_fn(|axis| {
            (0..n[axis])
                .map(|k| {
                    if k == 0 {
                        Default::default()
                    } else {
                        [2 * axis + 1, 2 * axis].map(|f| self.evidence(f, grid[axis][k]))
                    }
                })
                .collect()
        });
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;

        // Inside or outside: a minimum cut.
        let id = |c: [usize; 2]| c[0] * n[1] + c[1];
        let (inside, outside) = (n[0] * n[1], n[0] * n[1] + 1);
        let mut graph = Graph::new(outside + 1);
        for i in 0..n[0] {
            for j in 0..n[1] {
                let c = [i, j];
                let length: [f64; 2] = std::array::from_fn(|a| edges[a][c[a] + 1] - edges[a][c[a]]);
                let area = length[0] * length[1];
                let (mut seen, mut count) = (0.0, 0);
                for x in grid[0][i]..grid[0][i + 1] {
                    for y in grid[1][j]..grid[1][j + 1] {
                        seen += (self.free[x * self.size[1] + y] / 0.6).min(1.0);
                        count += 1;
                    }
                }
                let seen = if count > 0 { seen / count as f64 } else { 0.0 };
                let border = (0..2).any(|a| c[a] == 0 || c[a] + 1 == n[a]);
                graph.add(inside, id(c), area * seen);
                let edge = if border { 99.0 } else { 0.0 };
                graph.add(id(c), outside, area * (1.0 - seen) * 0.6 + edge);
                for axis in 0..2 {
                    let mut next = c;
                    next[axis] += 1;
                    if next[axis] == n[axis] {
                        continue;
                    }
                    let other = 1 - axis;
                    let span = grid[other][c[other]]..grid[other][c[other] + 1];
                    let cost = |side: usize| {
                        let wall = mean(&evidence[axis][next[axis]][side][span.clone()]);
                        length[other] * (0.05 + 0.3 * (1.0 - wall))
                    };
                    graph.add(id(c), id(next), cost(0));
                    graph.add(id(next), id(c), cost(1));
                }
            }
        }
        let mut label = graph.source_side(inside, outside);

        // Where a wall stands on a line through the inside, it parts it.
        let mut parted = std::collections::HashSet::new();
        let mut partitions = Vec::new();
        for axis in 0..2 {
            let other = 1 - axis;
            let at = |k: usize, u: usize| if axis == 0 { [k, u] } else { [u, k] };
            for k in 1..n[axis] {
                let [a, b] = &evidence[axis][k];
                let wall: Vec<f64> = a.iter().zip(b).map(|(a, b)| a.max(*b)).collect();
                let row = grid[axis][k].min(self.size[axis] - 1);
                let free: Vec<f64> = (0..wall.len())
                    .map(|u| self.free[self.index(axis, row, u)])
                    .collect();
                let runs = runs(&wall, &free);
                let stands = |u: usize| {
                    let span = grid[other][u]..grid[other][u + 1];
                    let covered = span
                        .clone()
                        .filter(|u| runs.iter().any(|r| r.contains(u)))
                        .count();
                    let both = label[id(at(k - 1, u))] && label[id(at(k, u))];
                    both && 2 * covered > span.len()
                };
                let mut u = 0;
                while u < n[other] {
                    let from = u;
                    while u < n[other] && stands(u) {
                        u += 1;
                    }
                    if u == from {
                        u += 1;
                        continue;
                    }
                    parted.extend((from..u).map(|u| (axis, k, u)));
                    partitions.push(Partition {
                        axis,
                        position: edges[axis][k],
                        ends: (edges[other][from], edges[other][u]),
                    });
                }
            }
        }

        // The two faces of a wall are lines of their own: what is between them
        // is the wall.
        for (c, inside) in label.iter_mut().take(n[0] * n[1]).enumerate() {
            let c = [c / n[1], c % n[1]];
            *inside &= !(0..2).any(|axis| {
                let k = c[axis];
                edges[axis][k + 1] - edges[axis][k] < THICKEST_WALL
                    && [k, k + 1]
                        .iter()
                        .any(|&k| parted.contains(&(axis, k, c[1 - axis])))
            });
        }

        let mut room_of = vec![usize::MAX; n[0] * n[1]];
        let mut rooms = Vec::new();
        for first in 0..n[0] * n[1] {
            if !label[first] || room_of[first] != usize::MAX {
                continue;
            }
            let number = rooms.len();
            let mut cells = vec![[first / n[1], first % n[1]]];
            room_of[first] = number;
            let mut done = 0;
            while done < cells.len() {
                let c = cells[done];
                done += 1;
                for axis in 0..2 {
                    for up in [false, true] {
                        let mut next = c;
                        if up {
                            next[axis] += 1;
                        } else if c[axis] > 0 {
                            next[axis] -= 1;
                        } else {
                            continue;
                        }
                        let line = c[axis].max(next[axis]);
                        if next[axis] < n[axis]
                            && label[id(next)]
                            && room_of[id(next)] == usize::MAX
                            && !parted.contains(&(axis, line, c[1 - axis]))
                        {
                            room_of[id(next)] = number;
                            cells.push(next);
                        }
                    }
                }
            }
            rooms.push(cells);
        }
        let mut rooms: Vec<Room> = rooms
            .iter()
            .filter_map(|cells| outline(cells, &edges))
            .filter(|r| r.area > 1.0)
            .collect();
        rooms.sort_by(|a, b| b.area.total_cmp(&a.area));
        for r in &mut rooms {
            r.unseen = self.unseen(&r.outline);
        }
        (rooms, partitions)
    }

    /// Stretches of a room's outline without votes for a wall that faces the
    /// room, nor rays that went on behind it.
    fn unseen(&self, outline: &[Point2<f64>]) -> Vec<(Point2<f64>, Point2<f64>)> {
        let mut found = Vec::new();
        for (i, a) in outline.iter().enumerate() {
            let b = outline[(i + 1) % outline.len()];
            // Along y the wall is at an x; the room is on the left.
            let axis = usize::from((b.x - a.x).abs() > (b.y - a.y).abs());
            let up = if axis == 0 { b.y < a.y } else { b.x > a.x };
            let facing = 2 * axis + usize::from(!up);
            let across = ((a[axis] - self.origin[axis]) / CELL).round() as usize;
            let behind = if up {
                across.saturating_sub(3)
            } else {
                across + 2
            };
            let wall = self.profile(facing, across.min(self.size[axis] - 1));
            let cell = |v: f64| ((v - self.origin[1 - axis]) / CELL).round().max(0.0) as usize;
            let (from, to) = (cell(a[1 - axis]), cell(b[1 - axis]));
            let (from, to) = (from.min(to), from.max(to).min(wall.len()));
            let looked_at = |u: usize| {
                let near = u.saturating_sub(2)..(u + 3).min(wall.len());
                let wall = wall[near].iter().copied().fold(0.0, f64::max);
                let free = if behind < self.size[axis] {
                    self.free[self.index(axis, behind, u)]
                } else {
                    0.0
                };
                wall.max(free) > LOOKED_AT
            };
            let mut u = from;
            while u < to {
                let start = u;
                while u < to && !looked_at(u) {
                    u += 1;
                }
                if (u - start) as f64 * CELL >= SHORTEST_UNSEEN {
                    let end = |u: usize| {
                        let mut p = *a;
                        p[1 - axis] = self.origin[1 - axis] + u as f64 * CELL;
                        p
                    };
                    found.push((end(start), end(u)));
                }
                u += 1;
            }
        }
        found
    }
}

/// The stretches of a line where a wall stands. It goes on where nobody
/// looked, and may have short gaps where rays passed.
fn runs(wall: &[f64], free: &[f64]) -> Vec<std::ops::Range<usize>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    let mut open = 0;
    for (u, (wall, free)) in wall.iter().zip(free).enumerate() {
        if *wall > 0.5 {
            match runs.last_mut() {
                Some(run) if open as f64 * CELL < 0.7 => run.end = u + 1,
                _ => runs.push(u..u + 1),
            }
            open = 0;
        } else if *free > 0.5 {
            open += 1;
        }
    }
    runs.retain(|r| r.len() as f64 * CELL > 0.7);
    let unseen = |u: &usize| free[*u] <= 0.5;
    for r in &mut runs {
        r.start -= (0..r.start).rev().take_while(unseen).count();
        r.end += (r.end..free.len()).take_while(unseen).count();
    }
    runs
}

/// The outer outline of connected cells, counter-clockwise.
fn outline(cells: &[[usize; 2]], edges: &[Vec<f64>; 2]) -> Option<Room> {
    let own: std::collections::HashSet<_> = cells.iter().copied().collect();
    let has = |x: isize, y: isize| x >= 0 && y >= 0 && own.contains(&[x as usize, y as usize]);
    // From each corner, where the borders go with the room on their left.
    let mut next: HashMap<[usize; 2], Vec<[usize; 2]>> = HashMap::new();
    for &[i, j] in cells {
        let (x, y) = (i as isize, j as isize);
        for (outside, from, to) in [
            (!has(x, y - 1), [i, j], [i + 1, j]),
            (!has(x + 1, y), [i + 1, j], [i + 1, j + 1]),
            (!has(x, y + 1), [i + 1, j + 1], [i, j + 1]),
            (!has(x - 1, y), [i, j + 1], [i, j]),
        ] {
            if outside {
                next.entry(from).or_default().push(to);
            }
        }
    }
    let start = *cells.iter().min()?;
    let mut corners = vec![start];
    let mut at = next.get_mut(&start)?.pop()?;
    while at != start {
        let before = *corners.last()?;
        corners.push(at);
        let ways = next.get_mut(&at)?;
        // Where two borders meet in a corner, stay with this one: turn left.
        let turn = |to: &[usize; 2]| {
            let step = |a: [usize; 2], b: [usize; 2]| {
                Vector2::new(b[0] as f64 - a[0] as f64, b[1] as f64 - a[1] as f64)
            };
            step(before, at).perp(&step(at, *to))
        };
        let best = (0..ways.len()).max_by(|&a, &b| turn(&ways[a]).total_cmp(&turn(&ways[b])))?;
        at = ways.swap_remove(best);
    }
    let n = corners.len();
    let outline = (0..n)
        .filter(|&i| {
            let (a, b) = (corners[(i + n - 1) % n], corners[(i + 1) % n]);
            a[0] != b[0] && a[1] != b[1]
        })
        .map(|i| Point2::new(edges[0][corners[i][0]], edges[1][corners[i][1]]))
        .collect();
    let area = cells
        .iter()
        .map(|&[i, j]| (edges[0][i + 1] - edges[0][i]) * (edges[1][j + 1] - edges[1][j]))
        .sum();
    Some(Room {
        outline,
        area,
        unseen: Vec::new(),
    })
}

/// Where the path goes through a partition, as wide as rays at door height
/// pass it.
fn doors(
    partitions: &[Partition],
    path: &[Vector2<f64>],
    clouds: &[Cloud],
    floor: f64,
    turn: &dyn Fn(Vector2<f64>) -> Vector2<f64>,
) -> Vec<Door> {
    const WIDTH: f64 = 0.8;
    let mut doors: Vec<Door> = Vec::new();
    for w in partitions {
        let (axis, other) = (w.axis, 1 - w.axis);
        let cross = |a: Vector2<f64>, b: Vector2<f64>| {
            let (from, to) = (a[axis] - w.position, b[axis] - w.position);
            (from * to < 0.0).then(|| a[other] + (b[other] - a[other]) * from / (from - to))
        };
        for step in path.windows(2) {
            let Some(at) = cross(step[0], step[1]) else {
                continue;
            };
            let point = |u: f64| {
                let mut p = Point2::origin();
                p[axis] = w.position;
                p[other] = u;
                p
            };
            let known = doors.iter().any(|d| {
                // The wall's other side may have a line of its own.
                d.from[axis] == d.to[axis]
                    && (d.from[axis] - w.position).abs() < 0.5
                    && at > d.from[other] - 0.3
                    && at < d.to[other] + 0.3
            });
            if at < w.ends.0 || at > w.ends.1 || known {
                continue;
            }
            // Frames that look through, by place along the wall.
            let mut through: HashMap<i64, usize> = HashMap::new();
            for c in clouds {
                let center = turn(c.center.xy());
                let mut mine = std::collections::HashSet::new();
                for p in &c.points {
                    if p.z < floor + 0.6 || p.z > floor + 1.7 {
                        continue;
                    }
                    let p = turn(p.xy());
                    if (p[axis] - w.position).abs() > 0.4 && (center[axis] - w.position).abs() < 2.5
                    {
                        if let Some(u) = cross(center, p) {
                            mine.insert(((u - at) / CELL).round() as i64);
                        }
                    }
                }
                for u in mine {
                    *through.entry(u).or_insert(0) += 1;
                }
            }
            let most = through.values().copied().max().unwrap_or(0);
            let open = |u: i64| through.get(&u).is_some_and(|n| 3 * n > most);
            let reach = |sign: i64| (0..=20).take_while(|&k| open(sign * k)).count() as f64 * CELL;
            let (mut back, mut on) = (reach(-1), reach(1));
            if !(0.55..=1.9).contains(&(back + on)) {
                (back, on) = (WIDTH / 2.0, WIDTH / 2.0);
            }
            doors.push(Door {
                from: point((at - back).max(w.ends.0)),
                to: point((at + on).min(w.ends.1)),
            });
        }
    }
    doors
}

/// Maximum flow by shortest augmenting paths; the graphs here are small.
struct Graph {
    /// Arcs in pairs, each with its reverse: head, capacity left.
    arcs: Vec<(usize, i64)>,
    from: Vec<Vec<usize>>,
}

impl Graph {
    fn new(nodes: usize) -> Self {
        Self {
            arcs: Vec::new(),
            from: vec![Vec::new(); nodes],
        }
    }

    fn add(&mut self, a: usize, b: usize, capacity: f64) {
        self.from[a].push(self.arcs.len());
        self.arcs.push((b, (capacity * 1e4).round() as i64));
        self.from[b].push(self.arcs.len());
        self.arcs.push((a, 0));
    }

    /// The nodes on the source's side of the minimum cut.
    fn source_side(&mut self, source: usize, sink: usize) -> Vec<bool> {
        loop {
            let mut by = vec![usize::MAX; self.from.len()];
            let mut reached = vec![false; self.from.len()];
            reached[source] = true;
            let mut queue = VecDeque::from([source]);
            while let Some(a) = queue.pop_front() {
                for &arc in &self.from[a] {
                    let (b, left) = self.arcs[arc];
                    if left > 0 && !reached[b] {
                        reached[b] = true;
                        by[b] = arc;
                        queue.push_back(b);
                    }
                }
            }
            if !reached[sink] {
                return reached;
            }
            let back = |node: usize| (by[node], self.arcs[by[node] ^ 1].0);
            let mut flow = i64::MAX;
            let mut at = sink;
            while at != source {
                let (arc, before) = back(at);
                flow = flow.min(self.arcs[arc].1);
                at = before;
            }
            at = sink;
            while at != source {
                let arc = by[at];
                self.arcs[arc].1 -= flow;
                self.arcs[arc ^ 1].1 += flow;
                at = self.arcs[arc ^ 1].0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Rotation3, Translation3, UnitQuaternion};

    const F: f64 = 465.0;
    const C: (f64, f64) = (179.5, 319.5);
    const FLOOR: f64 = -1.45;
    const CEILING: f64 = 0.95;
    /// Two rooms, 4 x 3 and 3 x 3, with a wall 0.1 thick and a door 0.8 wide
    /// and 2 high between them.
    const WALLS: [f64; 4] = [0.0, 4.0, 4.1, 7.1];
    const DEPTH: f64 = 3.0;
    const DOOR: (f64, f64) = (1.0, 1.8);
    const TURN: f64 = 0.3;

    /// Distance to the first surface, by the ray's length.
    fn cast(p: Vector3<f64>, d: Vector3<f64>) -> f64 {
        let mut nearest = f64::INFINITY;
        let mut hit = |axis: usize, at: f64, is_there: &dyn Fn(Vector3<f64>) -> bool| {
            let s = (at - p[axis]) / d[axis];
            if s > 1e-6 && s < nearest && is_there(p + d * s) {
                nearest = s;
            }
        };
        for z in [FLOOR, CEILING] {
            hit(2, z, &|_| true);
        }
        for y in [0.0, DEPTH] {
            hit(1, y, &|_| true);
        }
        for (i, x) in WALLS.into_iter().enumerate() {
            let inner = i == 1 || i == 2;
            hit(0, x, &|q| {
                !(inner && q.y > DOOR.0 && q.y < DOOR.1 && q.z < FLOOR + 2.0)
            });
        }
        nearest
    }

    #[test]
    fn two_rooms_and_a_door() {
        let world = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), TURN);
        let mut planner = FloorPlanner::new((F, F), C);
        // Marks on the walls, seen through nothing but the camera's own room.
        let marks: Vec<Vector3<f64>> = (0..70)
            .flat_map(|i| {
                let x = 0.05 + 0.1 * f64::from(i);
                let z = -0.9 + 0.37 * f64::from(i % 5);
                [Vector3::new(x, 0.0, z), Vector3::new(x, DEPTH, z)]
            })
            .collect();
        let frames = 400;
        for i in 0..frames {
            let s = f64::from(i) / f64::from(frames);
            let p = Vector3::new(1.2 + 4.6 * s, 1.4 + 0.05 * (20.0 * s).sin(), 0.0);
            // A turn in each room, facing the door in between.
            let around = (3.0 * s).fract() * std::f64::consts::TAU;
            let heading = if (1.0..2.0).contains(&(3.0 * s)) {
                0.0
            } else {
                around
            };
            let forward = Vector3::new(heading.cos(), heading.sin(), 0.05).normalize();
            let right = forward.cross(&Vector3::z()).normalize();
            let r = Matrix3::from_columns(&[right, forward.cross(&right), forward]);
            let pose = Isometry3::from_parts(
                Translation3::from(p),
                UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r)),
            );
            let seen = marks
                .iter()
                .enumerate()
                .filter_map(|(k, m)| {
                    let c = pose.inverse_transform_point(&(*m).into());
                    let (x, y) = (F * c.x / c.z + C.0, F * c.y / c.z + C.1);
                    let visible = c.z > 0.2
                        && (0.0..360.0).contains(&x)
                        && (0.0..640.0).contains(&y)
                        && cast(p, m - p) > 0.99;
                    visible.then_some((k as u64, x, y))
                })
                .collect();
            let turned = Isometry3::from_parts(Translation3::identity(), world) * pose;
            planner.add_frame(i as u64, turned, seen);
            if i % 6 == 5 {
                let k = f64::from(i);
                let (scale, offset) = (3.0 + (0.7 * k).sin(), 0.4 * (1.3 * k).cos());
                let map: Vec<f32> = (0..45 * 80)
                    .map(|n| {
                        let x = (f64::from(n % 45) + 0.5) * 8.0 - 0.5;
                        let y = (f64::from(n / 45) + 0.5) * 8.0 - 0.5;
                        let d = pose.rotation * Vector3::new((x - C.0) / F, (y - C.1) / F, 1.0);
                        (scale / cast(p, d) + offset) as f32
                    })
                    .collect();
                assert!(planner.add_depth(i as u64, 360.0, 45, &map));
            }
        }
        planner.refine(3);
        let plan = planner.plan();
        assert!((plan.floor.unwrap() - FLOOR).abs() < 0.03, "{plan:?}");
        assert!((plan.ceiling.unwrap() - CEILING).abs() < 0.03, "{plan:?}");
        let areas: Vec<f64> = plan.rooms.iter().map(|r| r.area).collect();
        assert_eq!(areas.len(), 2, "{plan:?}");
        assert!((areas[0] - 12.0).abs() < 0.6, "{plan:?}");
        assert!((areas[1] - 9.0).abs() < 0.6, "{plan:?}");
        assert!(plan.rooms.iter().all(|r| r.outline.len() == 4), "{plan:?}");
        assert!(plan.rooms.iter().all(|r| r.seen() > 0.95), "{plan:?}");
        assert_eq!(plan.doors.len(), 1, "{plan:?}");
        let door = plan.doors[0];
        assert!(
            ((door.to - door.from).norm() - 0.8).abs() < 0.25,
            "{plan:?}"
        );
        assert!(planner.agreement(2) > 0.95);
    }

    /// Heights count from where the walk started: here half a metre over the
    /// floor. A washing machine stands 0.4 m over the start.
    #[test]
    fn levels_of_a_walk_that_started_with_the_phone_held_low() {
        let level = |center: f64, z: f64, count: usize| Cloud {
            center: Vector3::new(0.0, 0.0, center),
            points: vec![Vector3::new(1.0, 0.0, z); count],
            normals: vec![Vector3::z(); count],
            depths: vec![1.5; count],
        };
        let clouds = [
            level(0.0, -0.49, 100),
            level(0.9, -0.49, 400),
            level(1.0, 0.41, 600),
            level(0.9, 2.11, 300),
        ];
        let (floor, ceiling) = levels(&clouds, 0.0);
        assert!((floor.unwrap() + 0.49).abs() < 0.02, "{floor:?}");
        assert!((ceiling.unwrap() - 2.11).abs() < 0.02, "{ceiling:?}");
        assert_eq!(levels(&[], 0.0), (None, None));
    }

    #[test]
    fn a_ceiling_seen_at_a_flat_angle_counts_only_without_a_better_one() {
        // A ceiling 1 m above the camera, seen too low (0.8 m) from the side.
        let cloud = |ceilings: &[(f64, f64)]| {
            let mut points = vec![Vector3::new(0.5, 0.0, -1.4); 400];
            let mut depths = vec![1.5; 400];
            for &(height, depth) in ceilings {
                points.extend(vec![Vector3::new(0.5, 0.0, height); 400]);
                depths.extend(vec![depth; 400]);
            }
            Cloud {
                center: Vector3::zeros(),
                normals: vec![Vector3::z(); points.len()],
                points,
                depths,
            }
        };
        let ceiling = |c: Cloud| levels(&[c], STEEP).1.unwrap();
        assert!((ceiling(cloud(&[(0.8, 3.0)])) - 0.8).abs() < 0.02);
        assert!((ceiling(cloud(&[(0.8, 3.0), (0.8, 3.0), (1.0, 1.5)])) - 1.0).abs() < 0.02);
    }

    #[test]
    fn plans_overlap_by_the_area_they_share() {
        let plan = |x: f64, yaw: f64| {
            let corners = [(x, 0.0), (x + 4.0, 0.0), (x + 4.0, 3.0), (x, 3.0)];
            let turned = FloorPlan {
                yaw,
                ..Default::default()
            };
            let outline = corners.map(|(x, y)| turned.to_plan(x, y)).to_vec();
            FloorPlan {
                rooms: vec![Room {
                    outline,
                    area: 12.0,
                    unseen: Vec::new(),
                }],
                ..turned
            }
        };
        let quarter = std::f64::consts::FRAC_PI_2;
        assert!(overlap(&plan(0.0, 0.0), &plan(0.0, quarter)) > 0.96);
        assert!((overlap(&plan(0.0, 0.0), &plan(1.0, 0.0)) - 0.6).abs() < 0.03);
        assert_eq!(overlap(&plan(0.0, 0.0), &FloorPlan::default()), 0.0);
        assert_eq!(overlap(&FloorPlan::default(), &FloorPlan::default()), 0.0);
    }

    #[test]
    fn walls_that_no_ray_met_are_unseen() {
        // Rays from (1, 1) in a room of 3 m by 2 m, not at the wall x = 3; the
        // wall y = 2 is open from x = 0 to 1.
        let mut votes = Votes {
            origin: Vector2::new(-0.5, -0.5),
            size: [80, 60],
            free: vec![0.0; 80 * 60],
            wall: std::array::from_fn(|_| vec![0.0; 80 * 60]),
        };
        for u in 10..70 {
            votes.wall[2][u * 60 + 10] = 1.0;
            if u >= 30 {
                votes.wall[3][u * 60 + 50] = 1.0;
            } else {
                votes.free[u * 60 + 52] = 1.0;
            }
        }
        for u in 10..50 {
            votes.wall[0][10 * 60 + u] = 1.0;
        }
        let corners = [(0.0, 0.0), (3.0, 0.0), (3.0, 2.0), (0.0, 2.0)];
        let outline: Vec<_> = corners.map(|(x, y)| Point2::new(x, y)).into();
        let unseen = votes.unseen(&outline);
        assert_eq!(unseen.len(), 1, "{unseen:?}");
        let (a, b) = unseen[0];
        assert!((a.x - 3.0).abs() < 1e-9 && (b.x - 3.0).abs() < 1e-9);
        assert!(a.y.abs() < 0.01 && (b.y - 2.0).abs() < 0.01, "{unseen:?}");
        let room = Room {
            outline,
            area: 6.0,
            unseen,
        };
        assert!((room.seen() - 0.8).abs() < 0.01);
    }

    #[test]
    fn an_unknown_frame_or_a_broken_map_is_refused() {
        let mut planner = FloorPlanner::new((F, F), C);
        assert!(!planner.add_depth(1, 360.0, 45, &vec![1.0; 45 * 80]));
        planner.add_frame(1, Isometry3::identity(), Vec::new());
        assert!(!planner.add_depth(1, 360.0, 45, &[1.0; 100]));
        assert!(!planner.add_depth(1, 360.0, 0, &[]));
        assert!(!planner.add_depth(1, 360.0, 45, &vec![f32::NAN; 45 * 80]));
        assert!(planner.add_depth(1, 360.0, 45, &vec![1.0; 45 * 80]));
        assert!(planner.plan().rooms.is_empty());
    }
}
