//! A [`StoreMap`] built while the phone walks.
//!
//! A tracker (VIO) gives a pose and its feature tracks for every frame; a
//! detector gives product boxes for some of them, later. [`StoreMapper`]
//! joins the two: a track that lay on a product when the detector looked
//! stays on it in the frames between, and becomes a [`StorePoint`] once its
//! rays diverge enough. Each detection rebuilds the map from everything seen
//! so far.

use std::collections::{HashMap, VecDeque};

use nalgebra::{Isometry3, Point3, Vector3};

use crate::bbox::BBox;
use crate::metric::{triangulate, BearingObservation, TriangulationParams};
use crate::store_map::{build_store_map, StoreMap, StoreMapParams, StorePoint, StoreView};

/// Frames a detection may lag behind, and that an unseen track is kept for.
const RECENT_FRAMES: usize = 150;
/// Observations kept of a track; past it, every other one goes.
const MAX_OBSERVATIONS: usize = 64;
/// A face may have this few points while the map has few.
const EARLY_FACE_POINTS: usize = 15;

struct Track {
    observations: Vec<BearingObservation>,
    on_product: bool,
    placed: bool,
    last_seen: usize,
}

struct RecentFrame {
    id: u64,
    camera_to_world: Isometry3<f64>,
    /// Track and pixel.
    seen: Vec<(u64, f64, f64)>,
}

pub struct StoreMapper {
    focal: (f64, f64),
    principal_point: (f64, f64),
    params: StoreMapParams,
    triangulation: TriangulationParams,
    tracks: HashMap<u64, Track>,
    recent: VecDeque<RecentFrame>,
    frames: usize,
    points: Vec<StorePoint>,
    views: Vec<StoreView>,
    map: StoreMap,
}

impl StoreMapper {
    /// For a pinhole camera, in the pixels that tracks and boxes come in.
    pub fn new(focal: (f64, f64), principal_point: (f64, f64), params: StoreMapParams) -> Self {
        Self {
            focal,
            principal_point,
            params,
            triangulation: TriangulationParams {
                max_ray_error_rad: 0.4f64.to_radians(),
                ..Default::default()
            },
            tracks: HashMap::new(),
            recent: VecDeque::new(),
            frames: 0,
            points: Vec::new(),
            views: Vec::new(),
            map: StoreMap::default(),
        }
    }

    /// A tracked frame: its pose (x right, y down, z forward; world z up,
    /// metres) and the tracks seen in it, `(track, x, y)`.
    pub fn add_frame(
        &mut self,
        id: u64,
        camera_to_world: Isometry3<f64>,
        seen: Vec<(u64, f64, f64)>,
    ) {
        self.frames += 1;
        for &(track, x, y) in &seen {
            let t = self.tracks.entry(track).or_insert(Track {
                observations: Vec::new(),
                on_product: false,
                placed: false,
                last_seen: 0,
            });
            t.last_seen = self.frames;
            if t.placed {
                continue;
            }
            t.observations.push(BearingObservation {
                camera_to_world,
                bearing: Vector3::new(
                    (x - self.principal_point.0) / self.focal.0,
                    (y - self.principal_point.1) / self.focal.1,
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
        for &(track, ..) in &seen {
            self.place(track);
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

    /// The product boxes of a frame given to [`Self::add_frame`] before.
    /// Rebuilds the map; false if the frame is no longer (or not) known.
    pub fn add_detection(&mut self, frame: u64, products: Vec<BBox>) -> bool {
        let Some(looked) = self.recent.iter().rfind(|f| f.id == frame) else {
            return false;
        };
        let on_products: Vec<u64> = looked
            .seen
            .iter()
            .filter(|(_, x, y)| {
                products
                    .iter()
                    .any(|b| *x > b.x_min && *x < b.x_max && *y > b.y_min && *y < b.y_max)
            })
            .map(|s| s.0)
            .collect();
        self.views.push(StoreView {
            camera_to_world: looked.camera_to_world,
            focal: self.focal,
            principal_point: self.principal_point,
            products,
        });
        for track in on_products {
            if let Some(t) = self.tracks.get_mut(&track) {
                t.on_product = true;
            }
            self.place(track);
        }
        // Something to see early, and a map of a small shelf; with more points
        // that few would make faces out of noise.
        let early = (self.points.len() / 10).max(EARLY_FACE_POINTS);
        let params = StoreMapParams {
            min_face_points: self.params.min_face_points.min(early),
            ..self.params
        };
        self.map = build_store_map(&self.points, &self.views, &params);
        true
    }

    /// Forgets the tracks and the frames awaiting boxes, not the map: for a
    /// tracker that restarted in the same world and numbers its tracks (or
    /// frames) afresh.
    pub fn restart_tracks(&mut self) {
        self.tracks.clear();
        self.recent.clear();
    }

    pub fn map(&self) -> &StoreMap {
        &self.map
    }

    /// The detections so far, which [`crate::Product::best_view`] indexes.
    pub fn views(&self) -> &[StoreView] {
        &self.views
    }

    pub fn points(&self) -> &[StorePoint] {
        &self.points
    }

    /// Makes a track a point if it is known to lie on a product and its rays
    /// fix it. It is not moved afterwards.
    fn place(&mut self, track: u64) {
        let Some(t) = self.tracks.get_mut(&track) else {
            return;
        };
        if t.placed || !t.on_product {
            return;
        }
        let (Some(position), Some(last)) = (
            triangulate(&t.observations, &self.triangulation),
            t.observations.last(),
        ) else {
            return;
        };
        self.points.push(StorePoint {
            position,
            seen_from: Point3::from(last.camera_to_world.translation.vector),
        });
        t.placed = true;
        t.observations = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Rotation3, Translation3, UnitQuaternion};

    const F: f64 = 500.0;
    const C: (f64, f64) = (240.0, 320.0);

    /// Walks along a shelf at y = 0 with 10 x 3 products, looking at it. Every
    /// tenth frame gets its boxes, `delay` frames later.
    fn walk(delay: u64, restart_at: Option<u64>) -> StoreMapper {
        let forward = -Vector3::y();
        let r = Matrix3::from_columns(&[(-Vector3::z()).cross(&forward), -Vector3::z(), forward]);
        let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        let params = StoreMapParams {
            min_product_views: 2,
            ..Default::default()
        };
        let mut mapper = StoreMapper::new((F, F), C, params);
        let pose =
            |i: u64| Isometry3::from_parts(Translation3::new(0.02 * i as f64, 1.2, 1.0), rotation);
        let pixel = |i: u64, x: f64, z: f64| {
            let p = pose(i).inverse_transform_point(&Point3::new(x, 0.0, z));
            (F * p.x / p.z + C.0, F * p.y / p.z + C.1)
        };
        let visible = |(x, y): (f64, f64)| x > 0.0 && x < 2.0 * C.0 && y > 0.0 && y < 2.0 * C.1;
        let mut numbering = 0;
        for i in 0..130 {
            if restart_at == Some(i) {
                mapper.restart_tracks();
                numbering = 1000;
            }
            let (mut seen, mut boxes) = (Vec::new(), Vec::new());
            for k in 0..30 {
                let (x, z) = (0.1 + 0.2 * (k % 10) as f64, 0.7 + 0.3 * (k / 10) as f64);
                for (n, (dx, dz)) in [(-0.05, 0.1), (0.05, 0.0), (0.0, -0.1)].iter().enumerate() {
                    let p = pixel(i, x + dx, z + dz);
                    if visible(p) {
                        seen.push((numbering + 3 * k + n as u64, p.0, p.1));
                    }
                }
                let at = i.saturating_sub(delay);
                let (a, b) = (pixel(at, x - 0.09, z + 0.13), pixel(at, x + 0.09, z - 0.13));
                if visible(a) && visible(b) {
                    boxes.push(BBox::new(
                        a.0.min(b.0),
                        a.1.min(b.1),
                        a.0.max(b.0),
                        a.1.max(b.1),
                    ));
                }
            }
            mapper.add_frame(i, pose(i), seen);
            if i >= delay && (i - delay).is_multiple_of(10) {
                let known = mapper.add_detection(i - delay, boxes);
                assert_eq!(known, restart_at.is_none_or(|r| i < r || i - delay >= r));
            }
        }
        mapper
    }

    #[test]
    fn boxes_of_every_tenth_frame_map_the_shelf_however_late() {
        for delay in [0, 7, 15] {
            let mapper = walk(delay, None);
            assert_eq!(mapper.map().faces.len(), 1, "delay {delay}");
            assert_eq!(mapper.map().products.len(), 30, "delay {delay}");
        }
    }

    #[test]
    fn a_restarted_tracker_goes_on_in_the_same_map() {
        let mapper = walk(7, Some(50));
        assert_eq!(mapper.map().faces.len(), 1);
        assert_eq!(mapper.map().products.len(), 30);
    }
}
