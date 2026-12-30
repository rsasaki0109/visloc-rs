//! The things in a room as a 3D map, built while a phone walks through it:
//! what stands where, and how many of each.
//!
//! A tracker (VIO) gives a pose and its feature tracks for every frame; a
//! detector of everyday things gives named boxes for some of them, later.
//! [`RoomMapper`] joins the two:
//!
//! 1. A box's distance is that of the triangulated tracks in it, or around
//!    it if it has none.
//! 2. Boxes are followed from picture to picture: each goes to the thing that
//!    the map shows at its place, or starts one.
//! 3. The things are settled: entries in one place are merged, every box goes
//!    to the entry that fits it best over all pictures, and an entry whose
//!    boxes others explain goes. This is what keeps one chair from being
//!    counted twice.
//!
//! All of it is done again from everything seen so far whenever boxes come
//! in, which takes milliseconds; nothing uses later frames.

use std::collections::{HashMap, HashSet, VecDeque};

use nalgebra::{Isometry3, Matrix3, Point3, Vector3};

use crate::bbox::BBox;
use crate::metric::{triangulate, BearingObservation, TriangulationParams};

/// Frames a detection may lag behind, and that an unseen track is kept for.
const RECENT_FRAMES: usize = 150;
/// Observations kept of a track; past it, every other one goes.
const MAX_OBSERVATIONS: usize = 64;
/// Tracks remembered per box.
const TRACKS_PER_BOX: usize = 24;
/// Parts of a box, in its own size, whose tracks give its distance: the
/// middle, all of it, and around it.
const RINGS: [f64; 3] = [0.8, 1.0, 1.6];
/// Boxes nearer than this to the picture's edge are taken as cut by it.
const EDGE: f64 = 4.0;
const NEAREST: f64 = 0.15;
const ROUNDS: usize = 3;
/// How far off a tracker's place may be after a metre's walk, and at most.
const DRIFT: f64 = 0.03;
const MOST_DRIFT: f64 = 0.3;

/// What the mapper knows of a detector's class.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ThingClass {
    /// Furniture: other things stand on it, so it is no double of what is at
    /// its place.
    pub furniture: bool,
    /// Bits of the groups of classes that a detector takes for each other
    /// (a monitor and a laptop).
    pub alike: u32,
    /// Bits of the groups whose members stand on each other (a cup and its
    /// saucer): never merged.
    pub stacked: u32,
    /// The larger of width and height, least and most, in metres: a cup is
    /// no 0.3 m. `None` takes any.
    pub extent: Option<(f64, f64)>,
}

/// Settings of [`RoomMapper`]. Lengths are metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomMapParams {
    /// Boxes farther away are left out (4.5).
    pub max_range: f64,
    /// Pictures a thing must be found in (3).
    pub min_views: usize,
    /// Share of the pictures it should be in that it must be found in (0.3)...
    pub min_share: f64,
    /// ...unless it was found in this many (12).
    pub enough_views: usize,
    /// Share of its name among its boxes' (0.5).
    pub min_agreement: f64,
}

impl Default for RoomMapParams {
    fn default() -> Self {
        Self {
            max_range: 4.5,
            min_views: 3,
            min_share: 0.3,
            enough_views: 12,
            min_agreement: 0.5,
        }
    }
}

/// A named box of a detector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThingBox {
    pub class: usize,
    pub score: f64,
    pub bbox: BBox,
}

/// A thing of the room.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thing {
    pub class: usize,
    /// Its middle.
    pub position: Point3<f64>,
    /// Width and height as the pictures show them; how deep it is, is not
    /// measured.
    pub size: (f64, f64),
    /// Pictures it was found in.
    pub views: usize,
    /// The picture that shows it best: the detection's number, counted from
    /// 0, and the box's in it.
    pub best_view: (usize, usize),
}

struct Track {
    observations: Vec<BearingObservation>,
    last_seen: usize,
    /// Times it was seen, in all and when it was last triangulated.
    seen: usize,
    tried: usize,
}

struct RecentFrame {
    id: u64,
    camera_to_world: Isometry3<f64>,
    /// Track and pixel.
    seen: Vec<(u64, f64, f64)>,
}

struct Sighting {
    view: usize,
    /// Its place among the boxes given for the view.
    index: usize,
    class: usize,
    score: f64,
    bbox: BBox,
    cut: bool,
    /// To the box's middle, one metre along the optical axis.
    ray: Vector3<f64>,
    tracks: [Vec<u64>; RINGS.len()],
    depth: Option<f64>,
}

struct View {
    camera_to_world: Isometry3<f64>,
    frame: usize,
    /// Metres walked until then.
    walked: f64,
    /// Indices into the sightings.
    first: usize,
    end: usize,
}

/// A thing while the map is made.
#[derive(Clone)]
struct Entry {
    /// Sightings, one a view at most.
    boxes: Vec<usize>,
    votes: Vec<(usize, f64)>,
    position: Point3<f64>,
    size: (f64, f64),
}

impl Entry {
    fn extent(&self) -> f64 {
        self.size.0.max(self.size.1)
    }

    fn class(&self) -> usize {
        self.votes
            .iter()
            .fold(
                (0, f64::NEG_INFINITY),
                |a, &b| if b.1 > a.1 { b } else { a },
            )
            .0
    }

    fn agreement(&self) -> f64 {
        let (best, all) = self
            .votes
            .iter()
            .fold((0.0f64, 0.0), |(m, s), v| (m.max(v.1), s + v.1));
        best / all
    }
}

pub struct RoomMapper {
    focal: (f64, f64),
    principal_point: (f64, f64),
    /// Of the pictures, in pixels.
    picture: (f64, f64),
    classes: Vec<ThingClass>,
    params: RoomMapParams,
    triangulation: TriangulationParams,
    tracks: HashMap<u64, Track>,
    points: HashMap<u64, Point3<f64>>,
    recent: VecDeque<RecentFrame>,
    frames: usize,
    /// Added to the tracker's numbers, which start over when it does.
    numbering: u64,
    highest: u64,
    views: Vec<View>,
    sightings: Vec<Sighting>,
    things: Vec<Thing>,
}

impl RoomMapper {
    /// For a pinhole camera, in the pixels that tracks and boxes come in.
    /// `classes` tells the detector's classes apart; one beyond its end is
    /// plain.
    pub fn new(
        focal: (f64, f64),
        principal_point: (f64, f64),
        picture: (f64, f64),
        classes: Vec<ThingClass>,
        params: RoomMapParams,
    ) -> Self {
        Self {
            focal,
            principal_point,
            picture,
            classes,
            params,
            triangulation: TriangulationParams {
                max_ray_error_rad: 0.4f64.to_radians(),
                ..Default::default()
            },
            tracks: HashMap::new(),
            points: HashMap::new(),
            recent: VecDeque::new(),
            frames: 0,
            numbering: 0,
            highest: 0,
            views: Vec::new(),
            sightings: Vec::new(),
            things: Vec::new(),
        }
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
        for (track, x, y) in &mut seen {
            *track += self.numbering;
            self.highest = self.highest.max(*track);
            let bearing = self.ray(*x, *y).normalize();
            let t = self.tracks.entry(*track).or_insert(Track {
                observations: Vec::new(),
                last_seen: 0,
                seen: 0,
                tried: 0,
            });
            t.last_seen = self.frames;
            t.seen += 1;
            t.observations.push(BearingObservation {
                camera_to_world,
                bearing,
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
            let oldest = self.frames - RECENT_FRAMES;
            self.tracks.retain(|_, t| t.last_seen > oldest);
        }
    }

    /// The boxes of a frame given to [`Self::add_frame`] before. Makes the
    /// map anew; false if the frame is no longer (or not) known.
    pub fn add_detection(&mut self, frame: u64, boxes: &[ThingBox]) -> bool {
        let Some(at) = self.recent.iter().rposition(|f| f.id == frame) else {
            return false;
        };
        let looked = &self.recent[at];
        let view = self.views.len();
        let first = self.sightings.len();
        // One box a thing: the best named one of those that overlap.
        let mut order: Vec<usize> = (0..boxes.len()).collect();
        order.sort_by(|&a, &b| boxes[b].score.total_cmp(&boxes[a].score));
        for index in order {
            let ThingBox { class, score, bbox } = boxes[index];
            if self.sightings[first..]
                .iter()
                .any(|s| s.bbox.iou(&bbox) > 0.55)
            {
                continue;
            }
            let (cx, cy) = bbox.center();
            let half = (bbox.width() / 2.0, bbox.height() / 2.0);
            let tracks = RINGS.map(|ring| {
                let least = if ring > 1.0 { self.pixels(8.0) } else { 0.0 };
                let (w, h) = ((half.0 * ring).max(least), (half.1 * ring).max(least));
                looked
                    .seen
                    .iter()
                    .filter(|(_, x, y)| (x - cx).abs() < w && (y - cy).abs() < h)
                    .map(|s| s.0)
                    .take(TRACKS_PER_BOX)
                    .collect()
            });
            self.sightings.push(Sighting {
                view,
                index,
                class,
                score,
                bbox,
                cut: bbox.x_min < EDGE
                    || bbox.y_min < EDGE
                    || bbox.x_max > self.picture.0 - EDGE
                    || bbox.y_max > self.picture.1 - EDGE,
                ray: looked.camera_to_world.rotation * self.ray(cx, cy),
                tracks,
                depth: None,
            });
        }
        let walked = self.views.last().map_or(0.0, |v| {
            let step =
                looked.camera_to_world.translation.vector - v.camera_to_world.translation.vector;
            v.walked + step.norm()
        });
        self.views.push(View {
            camera_to_world: looked.camera_to_world,
            walked,
            frame: self.frames,
            first,
            end: self.sightings.len(),
        });
        self.measure();
        self.things = self.find_things();
        true
    }

    /// Forgets the tracks and the frames awaiting boxes, not the map: for a
    /// tracker that restarted in the same world and numbers its tracks (or
    /// frames) afresh.
    pub fn restart_tracks(&mut self) {
        self.tracks.clear();
        self.recent.clear();
        self.numbering = self.highest + 1;
    }

    /// The things found so far, those in the most pictures first.
    pub fn things(&self) -> &[Thing] {
        &self.things
    }

    fn ray(&self, x: f64, y: f64) -> Vector3<f64> {
        Vector3::new(
            (x - self.principal_point.0) / self.focal.0,
            (y - self.principal_point.1) / self.focal.1,
            1.0,
        )
    }

    /// `v` pixels of a 640 x 480 picture, in this one's.
    fn pixels(&self, v: f64) -> f64 {
        v * self.picture.0.hypot(self.picture.1) / 800.0
    }

    fn traits(&self, class: usize) -> ThingClass {
        self.classes.get(class).copied().unwrap_or_default()
    }

    fn alike(&self, a: usize, b: usize) -> bool {
        self.traits(a).alike & self.traits(b).alike != 0
    }

    /// Distances of the boxes, those of late anew: their tracks may have
    /// become points since.
    fn measure(&mut self) {
        let oldest = self.frames.saturating_sub(RECENT_FRAMES);
        let recent = self.views.partition_point(|v| v.frame < oldest);
        let Some(from) = self.views.get(recent).map(|v| v.first) else {
            return;
        };
        let mut wanted: Vec<u64> = self.sightings[from..]
            .iter()
            .flat_map(|s| s.tracks.iter().flatten().copied())
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        for id in wanted {
            // Again only when it has been seen a good deal more.
            let Some(t) = self
                .tracks
                .get_mut(&id)
                .filter(|t| 4 * t.seen > 5 * t.tried)
            else {
                continue;
            };
            t.tried = t.seen;
            // A path that drifts bends long tracks: then the latest part.
            let all = &t.observations;
            let point = [0, all.len() / 2, all.len() - all.len() / 4]
                .into_iter()
                .find_map(|from| triangulate(&all[from..], &self.triangulation));
            if let Some(p) = point {
                self.points.insert(id, p);
            }
        }
        for s in &mut self.sightings[from..] {
            let camera = &self.views[s.view].camera_to_world;
            s.depth = s.tracks.iter().enumerate().find_map(|(ring, tracks)| {
                let mut z: Vec<f64> = tracks
                    .iter()
                    .filter_map(|t| self.points.get(t))
                    .map(|p| camera.inverse_transform_point(p).z)
                    .filter(|z| *z > NEAREST)
                    .collect();
                if z.len() < if ring == 2 { 2 } else { 3 } {
                    return None;
                }
                z.sort_by(f64::total_cmp);
                // What is behind a thing shows beside it, seldom what is
                // before it.
                Some(quantile(&z, if ring == 0 { 0.35 } else { 0.5 }))
            });
        }
        // The points of boxes measured for good have done their part.
        if self.points.len() > 20_000 {
            let used: HashSet<u64> = self.sightings[from..]
                .iter()
                .flat_map(|s| s.tracks.iter().flatten().copied())
                .collect();
            self.points.retain(|id, _| used.contains(id));
        }
    }

    fn find_things(&self) -> Vec<Thing> {
        let mut entries = self.follow();
        self.merge(&mut entries);
        for _ in 0..ROUNDS {
            entries = self.settle(entries);
            self.prune(&mut entries);
        }
        entries = self.settle(entries);
        let mut things: Vec<Thing> = entries
            .iter()
            .filter(|e| self.stands(e))
            .map(|e| {
                let show = |i: &usize| {
                    let s = &self.sightings[*i];
                    let named = if s.class == e.class() { 1.0 } else { 0.3 };
                    let whole = if s.cut { 0.4 } else { 1.0 };
                    let area = s.bbox.area();
                    s.score * named * whole * area.powf(0.25)
                };
                let best = e
                    .boxes
                    .iter()
                    .max_by(|a, b| show(a).total_cmp(&show(b)))
                    .map(|&i| &self.sightings[i]);
                Thing {
                    class: e.class(),
                    position: e.position,
                    size: e.size,
                    views: e.boxes.len(),
                    best_view: best.map_or((0, 0), |s| (s.view, s.index)),
                }
            })
            .collect();
        things.sort_by_key(|t| std::cmp::Reverse(t.views));
        things
    }

    /// Whether an entry was found often enough, where it could be seen.
    fn stands(&self, e: &Entry) -> bool {
        let n = e.boxes.len();
        if n < self.params.min_views || e.agreement() < self.params.min_agreement {
            return false;
        }
        if let Some((least, most)) = self.traits(e.class()).extent {
            // Boxes cut by the picture's edge may show a part of it.
            let whole = e.boxes.iter().any(|&i| !self.sightings[i].cut);
            if e.extent() > most || (whole && e.extent() < least) {
                return false;
            }
        }
        if n >= self.params.enough_views {
            return true;
        }
        let expected = self
            .views
            .iter()
            .filter(|v| {
                self.project(e, &v.camera_to_world).is_some_and(|(b, z)| {
                    let (x, y) = b.center();
                    let side = b.width().max(b.height());
                    let inside = |v: f64, end: f64| v > 0.04 * end && v < 0.96 * end;
                    z < self.params.max_range
                        && inside(x, self.picture.0)
                        && inside(y, self.picture.1)
                        && side > self.pixels(25.0)
                        && side < self.pixels(700.0)
                })
            })
            .count();
        n as f64 >= self.params.min_share * expected as f64
    }

    /// The box in which a camera would see an entry, and its distance.
    fn project(&self, e: &Entry, camera: &Isometry3<f64>) -> Option<(BBox, f64)> {
        let p = camera.inverse_transform_point(&e.position);
        if p.z < NEAREST {
            return None;
        }
        let u = self.focal.0 * p.x / p.z + self.principal_point.0;
        let v = self.focal.1 * p.y / p.z + self.principal_point.1;
        let w = e.size.0 * self.focal.0 / p.z / 2.0;
        let h = e.size.1 * self.focal.1 / p.z / 2.0;
        Some((BBox::new(u - w, v - h, u + w, v + h), p.z))
    }

    fn clip(&self, b: &BBox) -> BBox {
        let (w, h) = self.picture;
        BBox::new(
            b.x_min.clamp(0.0, w),
            b.y_min.clamp(0.0, h),
            b.x_max.clamp(0.0, w),
            b.y_max.clamp(0.0, h),
        )
    }

    /// Step 2: view after view, every box to what the map shows at its place.
    fn follow(&self) -> Vec<Entry> {
        let mut entries: Vec<Entry> = Vec::new();
        for view in &self.views {
            let own: Vec<usize> = (view.first..view.end)
                .filter(|&i| {
                    self.sightings[i]
                        .depth
                        .is_none_or(|d| d <= self.params.max_range)
                })
                .collect();
            let shown: Vec<_> = entries
                .iter()
                .map(|e| self.project(e, &view.camera_to_world))
                .collect();
            let mut pairs = Vec::new();
            for &i in &own {
                let s = &self.sightings[i];
                let (cx, cy) = s.bbox.center();
                let reach = (s.bbox.width().hypot(s.bbox.height()) / 2.0).max(self.pixels(14.0));
                for (n, (e, place)) in entries.iter().zip(&shown).enumerate() {
                    let Some((b, z)) = place else { continue };
                    let near = s
                        .depth
                        .is_none_or(|d| (d - z).abs() < 0.25f64.max(0.2 * z).max(0.6 * e.extent()));
                    if !near {
                        continue;
                    }
                    let overlap = self.clip(b).iou(&s.bbox);
                    let (x, y) = b.center();
                    let off = (x - cx).hypot(y - cy) / reach;
                    if e.votes.iter().any(|v| v.0 == s.class) {
                        if overlap > 0.15 || off < 0.9 {
                            pairs.push((overlap + (1.0 - off).max(0.0) + 0.2, i, n));
                        }
                    } else if overlap > 0.45 {
                        pairs.push((overlap, i, n));
                    }
                }
            }
            let taken = assign(pairs);
            for &i in &own {
                match taken.iter().find(|t| t.0 == i) {
                    Some(&(_, n)) => {
                        entries[n].boxes.push(i);
                        self.place(&mut entries[n], false);
                    }
                    None if self.sightings[i].depth.is_some() => {
                        entries.push(self.entry(vec![i]));
                    }
                    None => {}
                }
            }
        }
        for e in &mut entries {
            self.place(e, true);
        }
        entries
    }

    fn entry(&self, boxes: Vec<usize>) -> Entry {
        let mut e = Entry {
            boxes,
            votes: Vec::new(),
            position: Point3::origin(),
            size: (0.0, 0.0),
        };
        self.place(&mut e, false);
        e
    }

    /// Name, place and size of an entry from its boxes, one of which has a
    /// distance: the median of what each says, and with `rays` where the rays
    /// through the boxes' middles meet.
    fn place(&self, e: &mut Entry, rays: bool) {
        e.votes.clear();
        for &i in &e.boxes {
            let s = &self.sightings[i];
            match e.votes.iter_mut().find(|v| v.0 == s.class) {
                Some(v) => v.1 += s.score,
                None => e.votes.push((s.class, s.score)),
            }
        }
        let measured = |whole: bool| -> Vec<(&Sighting, f64)> {
            e.boxes
                .iter()
                .map(|&i| &self.sightings[i])
                .filter(|s| !whole || !s.cut)
                .filter_map(|s| Some((s, s.depth?)))
                .collect()
        };
        let mut from = measured(true);
        let whole = !from.is_empty();
        if !whole {
            from = measured(false);
        }
        if from.is_empty() {
            return;
        }
        let eye = |s: &Sighting| self.views[s.view].camera_to_world.translation.vector;
        let places: Vec<Vector3<f64>> = from.iter().map(|(s, d)| eye(s) + s.ray * *d).collect();
        let start = Vector3::from_fn(|k, _| median(places.iter().map(|p| p[k]).collect()));
        let width = |(s, d): &(&Sighting, f64)| s.bbox.width() / self.focal.0 * d;
        let height = |(s, d): &(&Sighting, f64)| s.bbox.height() / self.focal.1 * d;
        // Boxes cut by the edge show a part: the largest is nearest to the truth.
        let sum = |v: Vec<f64>| {
            if whole {
                median(v)
            } else {
                v.into_iter().fold(0.0, f64::max)
            }
        };
        e.size = (
            sum(from.iter().map(width).collect()),
            sum(from.iter().map(height).collect()),
        );
        e.position = Point3::from(start);
        if !rays {
            return;
        }
        let lines: Vec<(Vector3<f64>, Matrix3<f64>)> = e
            .boxes
            .iter()
            .map(|&i| &self.sightings[i])
            .filter(|s| !s.cut)
            .map(|s| {
                let d = s.ray.normalize();
                (eye(s), Matrix3::identity() - d * d.transpose())
            })
            .collect();
        if lines.len() < 4 {
            return;
        }
        let width = 0.25 * e.extent() + 0.01;
        let mut x = start;
        for _ in 0..8 {
            let (mut a, mut b, mut total) = (Matrix3::zeros(), Vector3::zeros(), 0.0);
            for (eye, across) in &lines {
                let off = (across * (x - eye)).norm();
                let weight = 1.0 / (1.0 + (off / width).powi(2));
                a += across * weight;
                b += across * eye * weight;
                total += weight;
            }
            let hold = 0.03 * total + 1e-3;
            a += Matrix3::identity() * hold;
            b += start * hold;
            let Some(inverse) = a.try_inverse() else {
                return;
            };
            x = inverse * b;
        }
        if (x - start).norm() < 1.5 * e.extent() {
            e.position = Point3::from(x);
        }
    }

    /// Joins entries in one place, the nearest pair first, unless they were
    /// boxed apart in one picture.
    fn merge(&self, entries: &mut Vec<Entry>) {
        entries.sort_by_key(|e| std::cmp::Reverse(e.boxes.len()));
        let mut same: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..entries.len() {
            for j in 0..i {
                same.extend(self.same(&entries[j], &entries[i]).map(|d| (j, i, d)));
            }
        }
        while let Some(&(j, i, _)) = same.iter().min_by(|a, b| a.2.total_cmp(&b.2)) {
            let gone = std::mem::take(&mut entries[i].boxes);
            entries[j].boxes.extend(gone);
            self.place(&mut entries[j], true);
            same.retain(|p| p.0 != i && p.1 != i && p.0 != j && p.1 != j);
            for k in 0..entries.len() {
                if k != j && !entries[k].boxes.is_empty() {
                    let (a, b) = (j.min(k), j.max(k));
                    same.extend(self.same(&entries[a], &entries[b]).map(|d| (a, b, d)));
                }
            }
        }
        entries.retain(|e| !e.boxes.is_empty());
    }

    /// Whether two entries are one thing: if so, how far apart they are, in
    /// their size.
    fn same(&self, a: &Entry, b: &Entry) -> Option<f64> {
        let (ca, cb) = (a.class(), b.class());
        let (ta, tb) = (self.traits(ca), self.traits(cb));
        if ca != cb && (ta.furniture || tb.furniture || ta.stacked & tb.stacked != 0) {
            return None;
        }
        let (large, small) = (a.extent().max(b.extent()), a.extent().min(b.extent()));
        let far = (a.position - b.position).norm();
        // Seen again after a walk, a thing is where the drift has put it.
        let drift = if ca == cb {
            (DRIFT * (self.when(a) - self.when(b)).abs()).min(MOST_DRIFT)
        } else {
            0.0
        };
        if far > 1.5 * large + drift {
            return None;
        }
        let one = if ca == cb {
            far < 0.6 * large
                || self.shown(a, b) > 0.35
                || (far < 0.6 * large + drift && self.apart(a, b) == 0)
        } else {
            (far < 0.4 * small && small > 0.55 * large)
                || (self.alike(ca, cb) && self.shown(a, b) > 0.4)
        };
        let limit = (0.15 * a.boxes.len().min(b.boxes.len()) as f64).max(1.0);
        (one && self.apart(a, b) as f64 <= limit).then_some(far / large.max(1e-6))
    }

    /// Metres walked when an entry was seen, by its middle box.
    fn when(&self, e: &Entry) -> f64 {
        let seen = e.boxes.iter().map(|&i| self.sightings[i].view);
        median(seen.map(|v| self.views[v].walked).collect())
    }

    /// Share of the boxes of `b` that `a` would fill.
    fn shown(&self, a: &Entry, b: &Entry) -> f64 {
        let least = if a.class() == b.class() { 0.25 } else { 0.4 };
        let filled = b
            .boxes
            .iter()
            .filter(|&&i| {
                let s = &self.sightings[i];
                self.project(a, &self.views[s.view].camera_to_world)
                    .is_some_and(|(place, _)| self.clip(&place).iou(&s.bbox) > least)
            })
            .count();
        filled as f64 / b.boxes.len() as f64
    }

    /// Pictures in which both have a box, side by side.
    fn apart(&self, a: &Entry, b: &Entry) -> usize {
        let own: HashMap<usize, usize> = a
            .boxes
            .iter()
            .map(|&i| (self.sightings[i].view, i))
            .collect();
        b.boxes
            .iter()
            .filter(|&&i| {
                let s = &self.sightings[i];
                own.get(&s.view).is_some_and(|&o| {
                    let (p, q) = (&self.sightings[o].bbox, &s.bbox);
                    let w = p.x_max.min(q.x_max) - p.x_min.max(q.x_min);
                    let h = p.y_max.min(q.y_max) - p.y_min.max(q.y_min);
                    let least = p.area().min(q.area());
                    w.max(0.0) * h.max(0.0) < 0.3 * least
                })
            })
            .count()
    }

    /// How well a box shows an entry, 0 to 1.
    fn fit(&self, e: &Entry, class: usize, s: &Sighting) -> f64 {
        if s.class != class
            && !self.alike(s.class, class)
            && !e.votes.iter().any(|v| v.0 == s.class)
        {
            return 0.0;
        }
        let Some((place, z)) = self.project(e, &self.views[s.view].camera_to_world) else {
            return 0.0;
        };
        let mut fit = if s.cut {
            self.clip(&place).iou(&s.bbox)
        } else {
            let ((x, y), (u, v)) = (place.center(), s.bbox.center());
            let (w, h) = (s.bbox.width(), s.bbox.height());
            let off = (x - u).hypot(y - v) / (0.4 * w.hypot(h) + self.pixels(5.0));
            let (a, b) = (place.area(), w * h);
            (-off * off).exp() * (1.4 * (a.min(b) / a.max(b)).sqrt()).min(1.0)
        };
        if s.depth
            .is_some_and(|d| (d - z).abs() > 0.35f64.max(0.3 * z).max(e.extent()))
        {
            fit *= 0.5;
        }
        if s.class == class {
            fit
        } else {
            0.75 * fit
        }
    }

    /// Step 3: every box to the entry that fits it best, one a view.
    fn settle(&self, mut entries: Vec<Entry>) -> Vec<Entry> {
        let classes: Vec<usize> = entries.iter().map(Entry::class).collect();
        let mut boxes: Vec<Vec<usize>> = vec![Vec::new(); entries.len()];
        let mut given = vec![false; self.sightings.len()];
        for &i in entries.iter().flat_map(|e| &e.boxes) {
            given[i] = true;
        }
        for view in &self.views {
            let mut pairs = Vec::new();
            for i in (view.first..view.end).filter(|&i| given[i]) {
                for (n, e) in entries.iter().enumerate() {
                    let fit = self.fit(e, classes[n], &self.sightings[i]);
                    if fit >= 0.2 {
                        pairs.push((fit, i, n));
                    }
                }
            }
            for (i, n) in assign(pairs) {
                boxes[n].push(i);
            }
        }
        for (e, own) in entries.iter_mut().zip(boxes) {
            e.boxes = own;
        }
        entries.retain(|e| {
            e.boxes.len() > 1 && e.boxes.iter().any(|&i| self.sightings[i].depth.is_some())
        });
        for e in &mut entries {
            self.place(e, true);
        }
        entries
    }

    /// Removes entries, the least seen first, half of whose boxes show
    /// another one that has no better box in those pictures.
    fn prune(&self, entries: &mut Vec<Entry>) {
        entries.sort_by_key(|e| e.boxes.len());
        let mut k = 0;
        while k < entries.len() {
            let e = &entries[k];
            let class = e.class();
            let others: Vec<(&Entry, usize, HashMap<usize, f64>)> = entries
                .iter()
                .enumerate()
                .filter(|&(n, o)| {
                    let c = o.class();
                    n != k
                        && (c == class || self.alike(c, class))
                        && (o.position - e.position).norm() < 2.5 * o.extent().max(e.extent()) + 0.1
                })
                .map(|(_, o)| {
                    let c = o.class();
                    let own = o.boxes.iter().map(|&i| {
                        let s = &self.sightings[i];
                        (s.view, self.fit(o, c, s))
                    });
                    (o, c, own.collect())
                })
                .collect();
            let explained = e
                .boxes
                .iter()
                .filter(|&&i| {
                    let s = &self.sightings[i];
                    others.iter().any(|(o, c, own)| {
                        let fit = self.fit(o, *c, s);
                        fit > 0.3 && own.get(&s.view).is_none_or(|&has| has < fit)
                    })
                })
                .count();
            if 2 * explained >= e.boxes.len() {
                entries.remove(k);
            } else {
                k += 1;
            }
        }
    }
}

/// Pairs `(value, box, entry)` picked by value, each box and entry once.
fn assign(mut pairs: Vec<(f64, usize, usize)>) -> Vec<(usize, usize)> {
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut taken: Vec<(usize, usize)> = Vec::new();
    for (_, i, n) in pairs {
        if taken.iter().all(|t| t.0 != i && t.1 != n) {
            taken.push((i, n));
        }
    }
    taken
}

/// Of sorted values, between them.
fn quantile(v: &[f64], q: f64) -> f64 {
    let at = q * (v.len() - 1) as f64;
    let (low, part) = (at.floor() as usize, at.fract());
    v[low] + part * (v[(low + 1).min(v.len() - 1)] - v[low])
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    quantile(&v, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Rotation3, Translation3, UnitQuaternion};

    const F: f64 = 400.0;
    const PICTURE: (f64, f64) = (360.0, 480.0);
    const CHAIR: usize = 0;
    const CUP: usize = 1;

    /// Class, middle, width and height.
    type Real = (usize, [f64; 3], f64, f64);

    /// Walks along x and back at y = 2.5, looking along -y at `things`; the
    /// way back is off by `drift` metres. Every tenth frame gets its boxes.
    fn walk(things: &[Real], drift: f64, restart_at: Option<u64>) -> RoomMapper {
        let forward = -Vector3::y();
        let r = Matrix3::from_columns(&[(-Vector3::z()).cross(&forward), -Vector3::z(), forward]);
        let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        let classes = vec![
            ThingClass {
                furniture: true,
                ..Default::default()
            },
            ThingClass {
                extent: Some((0.04, 0.2)),
                ..Default::default()
            },
        ];
        let center = (PICTURE.0 / 2.0, PICTURE.1 / 2.0);
        let mut mapper =
            RoomMapper::new((F, F), center, PICTURE, classes, RoomMapParams::default());
        for i in 0..400u64 {
            if restart_at == Some(i) {
                mapper.restart_tracks();
            }
            let along = 0.02 * (200 - i.abs_diff(200)) as f64;
            let real = Isometry3::from_parts(Translation3::new(along, 2.5, 1.2), rotation);
            let off = if i < 200 { 0.0 } else { drift };
            let believed = Translation3::new(off, 0.0, 0.0) * real;
            let pixel = |x: f64, y: f64, z: f64| {
                let p = real.inverse_transform_point(&Point3::new(x, y, z));
                (F * p.x / p.z + center.0, F * p.y / p.z + center.1)
            };
            let inside = |(x, y): (f64, f64)| x > 0.0 && x < PICTURE.0 && y > 0.0 && y < PICTURE.1;
            let (mut seen, mut boxes) = (Vec::new(), Vec::new());
            for (n, &(class, [x, y, z], w, h)) in things.iter().enumerate() {
                for k in 0..9 {
                    let (a, b) = ((k % 3) as f64 - 1.0, (k / 3) as f64 - 1.0);
                    let p = pixel(x + 0.3 * a * w, y, z + 0.3 * b * h);
                    if inside(p) {
                        // The tracker finds a thing anew on the way back.
                        let id = 9 * (n as u64 + if i < 200 { 0 } else { 100 }) + k as u64;
                        seen.push((id, p.0, p.1));
                    }
                }
                let (a, b) = (
                    pixel(x + w / 2.0, y, z + h / 2.0),
                    pixel(x - w / 2.0, y, z - h / 2.0),
                );
                if inside(a) && inside(b) {
                    boxes.push(ThingBox {
                        class,
                        score: 0.8,
                        bbox: BBox::new(a.0, a.1, b.0, b.1),
                    });
                }
            }
            mapper.add_frame(i, believed, seen);
            if i % 10 == 9 {
                assert!(mapper.add_detection(i, &boxes));
            }
        }
        mapper
    }

    fn counts(mapper: &RoomMapper) -> [usize; 2] {
        [CHAIR, CUP].map(|c| mapper.things().iter().filter(|t| t.class == c).count())
    }

    const ROOM: [Real; 5] = [
        (CHAIR, [1.0, 0.0, 0.5], 0.5, 0.9),
        (CHAIR, [1.7, 0.0, 0.5], 0.5, 0.9),
        (CHAIR, [3.0, -0.4, 0.5], 0.5, 0.9),
        (CUP, [2.3, 0.2, 0.8], 0.08, 0.1),
        (CUP, [2.45, 0.2, 0.8], 0.08, 0.1),
    ];

    #[test]
    fn everything_is_counted_once_at_its_place() {
        for restart in [None, Some(150)] {
            let mapper = walk(&ROOM, 0.0, restart);
            assert_eq!(counts(&mapper), [3, 2], "restart {restart:?}");
            for (class, at, w, h) in ROOM {
                let found = mapper.things().iter().any(|t| {
                    t.class == class
                        && (t.position - Point3::from(at)).norm() < 0.05
                        && (t.size.0 - w).abs() < 0.03
                        && (t.size.1 - h).abs() < 0.03
                });
                assert!(found, "{class} at {at:?}: {:?}", mapper.things());
            }
        }
    }

    #[test]
    fn a_thing_seen_again_after_some_drift_is_the_same() {
        let mapper = walk(&ROOM[..1], 0.1, None);
        assert_eq!(counts(&mapper), [1, 0]);
        let mapper = walk(&ROOM[3..4], 0.06, None);
        assert_eq!(counts(&mapper), [0, 1]);
    }

    #[test]
    fn a_cup_as_large_as_a_bucket_is_none() {
        let mapper = walk(&[(CUP, [2.0, 0.0, 0.5], 0.3, 0.4)], 0.0, None);
        assert_eq!(counts(&mapper), [0, 0]);
    }

    #[test]
    fn boxes_of_an_unknown_frame_are_refused() {
        let mut mapper = walk(&ROOM, 0.0, None);
        assert!(!mapper.add_detection(100_000, &[]));
        mapper.restart_tracks();
        assert!(!mapper.add_detection(399, &[]));
        assert_eq!(counts(&mapper), [3, 2]);
    }
}
