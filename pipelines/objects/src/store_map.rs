//! A store's shelves and products as a 3D map, from one walked video.
//!
//! The input is what a monocular SLAM or SfM gives (camera poses and sparse
//! points, world z up) plus 2D product boxes from any detector. The output is
//! a small structured map instead of a point cloud:
//!
//! 0. [`estimate_up`] if the map has no gravity direction (no IMU).
//! 1. [`fit_shelf_faces`]: the points that lie on products, projected to the
//!    floor plan, gather on lines, one per shelf front. A Hough vote finds
//!    the lines, a least-squares line refines them, and gaps along a line
//!    split it into separate shelves.
//! 2. [`place_products`]: each 2D box is cast onto the shelf face it looks
//!    at, which gives a rectangle on the face. Rectangles of many frames that
//!    overlap are one product, placed at their median.
//!
//! [`build_store_map`] does both from scratch. It takes milliseconds, so a
//! live map calls it again with everything seen so far: each update is
//! causal, and a face that moves as more points arrive moves its products
//! with it.
//!
//! Shelf depth is not observed from the front, so a face carries none.
//! Lengths are in the units of the poses: a monocular map without an IMU has
//! no metric scale of its own, and nothing here sets one.

use nalgebra::{Isometry3, Matrix3, Point3, UnitQuaternion, Vector2, Vector3};

use crate::bbox::BBox;

/// A sparse map point and the centre of a camera that saw it, which tells a
/// shelf's front from its back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StorePoint {
    pub position: Point3<f64>,
    pub seen_from: Point3<f64>,
}

/// One frame's camera (to world, x right, y down, z forward; pinhole) and the
/// product boxes found in it.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreView {
    pub camera_to_world: Isometry3<f64>,
    pub focal: (f64, f64),
    pub principal_point: (f64, f64),
    pub products: Vec<BBox>,
}

/// Settings of [`build_store_map`]. Lengths assume poses in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoreMapParams {
    /// Points within this distance of a face lie on it (0.12): products
    /// stand at different depths on a shelf.
    pub face_tolerance: f64,
    /// Points a face needs (40).
    pub min_face_points: usize,
    /// Shortest face (0.5).
    pub min_face_length: f64,
    /// An empty stretch longer than this ends a face (0.6).
    pub max_gap: f64,
    /// Shelves stand along two perpendicular directions: faces farther than
    /// this from both are dropped (12°). `None` keeps every direction.
    pub aisle_tolerance_rad: Option<f64>,
    /// Rays that meet a face at a flatter angle than this, from its plane,
    /// place no product (15°): a small box error becomes a long rectangle.
    pub min_incidence_rad: f64,
    /// A product is placed on a face only this far past its fitted ends (0.3).
    pub face_margin: f64,
    /// Farthest camera a product is placed from (6).
    pub max_range: f64,
    /// Product sides, smallest and largest (0.03, 0.7).
    pub product_size: (f64, f64),
    /// Rectangles overlapping this much are one product (IoU 0.35).
    pub merge_iou: f64,
    /// Frames a product must be seen in (3).
    pub min_product_views: usize,
}

impl Default for StoreMapParams {
    fn default() -> Self {
        Self {
            face_tolerance: 0.12,
            min_face_points: 40,
            min_face_length: 0.5,
            max_gap: 0.6,
            aisle_tolerance_rad: Some(12f64.to_radians()),
            min_incidence_rad: 15f64.to_radians(),
            face_margin: 0.3,
            max_range: 6.0,
            product_size: (0.03, 0.7),
            merge_iou: 0.35,
            min_product_views: 3,
        }
    }
}

/// The front of a shelf: an upright rectangle. A point on it is
/// `origin + u * along + v * z`, with `v` the world height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShelfFace {
    /// The point of the face's line at `u = 0`, at world height 0.
    pub origin: Point3<f64>,
    /// Horizontal unit vector, towards the side the face is seen from.
    pub normal: Vector3<f64>,
    /// Horizontal unit vector along the face, to the right for someone
    /// looking at it.
    pub along: Vector3<f64>,
    pub u_range: (f64, f64),
    pub v_range: (f64, f64),
    /// Points on the face.
    pub points: usize,
}

impl ShelfFace {
    pub fn length(&self) -> f64 {
        self.u_range.1 - self.u_range.0
    }

    pub fn point(&self, u: f64, v: f64) -> Point3<f64> {
        self.origin + self.along * u + Vector3::z() * v
    }

    /// Where a ray from the front meets the face's plane: `(u, v, range)`.
    fn intersect(
        &self,
        from: &Point3<f64>,
        direction: &Vector3<f64>,
        min_sin: f64,
    ) -> Option<(f64, f64, f64)> {
        let toward = -direction.dot(&self.normal);
        let distance = (from - self.origin).dot(&self.normal);
        if toward < min_sin || distance <= 0.0 {
            return None;
        }
        let range = distance / toward;
        let hit = from + direction * range;
        Some(((hit - self.origin).dot(&self.along), hit.z, range))
    }
}

/// A product on a shelf face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Product {
    /// Index into [`StoreMap::faces`].
    pub face: usize,
    pub u_range: (f64, f64),
    pub v_range: (f64, f64),
    /// Frames it was seen in.
    pub views: usize,
    /// The view with the largest box of it, and that box's index: the best
    /// picture of the product.
    pub best_view: (usize, usize),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoreMap {
    pub faces: Vec<ShelfFace>,
    pub products: Vec<Product>,
}

/// Faces and products from everything seen so far.
pub fn build_store_map(
    points: &[StorePoint],
    views: &[StoreView],
    params: &StoreMapParams,
) -> StoreMap {
    let faces = fit_shelf_faces(points, params);
    let products = place_products(&faces, views, params);
    StoreMap { faces, products }
}

/// Which way is up, for a map without an IMU: `points` on products and the
/// cameras' orientations (to world) that saw them.
///
/// Two things are known. A phone is held without roll, on average, so up is
/// perpendicular to the cameras' x axes. And shelves are upright, so seen
/// from straight above, their fronts are the thinnest lines. The first gives
/// a start, and the second the tilt (within 20°) that puts the most points
/// on the fewest floor-plan lines.
pub fn estimate_up(
    points: &[Point3<f64>],
    cameras: &[UnitQuaternion<f64>],
    tolerance: f64,
) -> Option<Vector3<f64>> {
    let mean_up = cameras
        .iter()
        .map(|q| q * -Vector3::y())
        .sum::<Vector3<f64>>()
        .try_normalize(1e-9)?;
    // Roll-free: the smallest eigenvector of the x axes' scatter, held near
    // the mean up where the cameras never turned.
    let scatter = cameras.iter().fold(Matrix3::zeros(), |m, q| {
        let x = q * Vector3::x();
        m + x * x.transpose()
    }) / cameras.len() as f64
        + (Matrix3::identity() - mean_up * mean_up.transpose()) * 0.02;
    let eigen = scatter.symmetric_eigen();
    let mut up: Vector3<f64> = eigen.eigenvectors.column(eigen.eigenvalues.imin()).into();
    if up.dot(&mean_up) < 0.0 {
        up = -up;
    }
    let center = points.iter().map(|p| p.coords).sum::<Vector3<f64>>() / points.len().max(1) as f64;
    let sharpness = |up: &Vector3<f64>| {
        let to_z = UnitQuaternion::rotation_between(up, &Vector3::z())
            .unwrap_or_else(UnitQuaternion::identity);
        // Squared votes of the floor-plan lines along one direction: high
        // when few lines hold many points.
        let flat: Vec<Vector2<f64>> = points
            .iter()
            .map(|p| (to_z * (p.coords - center)).xy())
            .collect();
        let lines = |angle: f64| {
            let normal = Vector2::new(angle.cos(), angle.sin());
            let mut votes = std::collections::HashMap::<i64, usize>::new();
            for p in &flat {
                *votes
                    .entry((normal.dot(p) / tolerance).floor() as i64)
                    .or_default() += 1;
            }
            votes.values().map(|&n| (n * n) as f64).sum::<f64>()
        };
        // Shelves stand along two perpendicular directions: the best pair.
        (0..45)
            .map(|i| (2.0 * i as f64).to_radians())
            .map(|a| lines(a) + lines(a + std::f64::consts::FRAC_PI_2))
            .fold(0.0, f64::max)
    };
    // With shelves along one direction only, the lines do not show a tilt
    // along them; the cameras' roll, a few degrees at most, does.
    let roll_sigma = 3f64.to_radians();
    let score = |up: &Vector3<f64>| {
        let roll = cameras
            .iter()
            .map(|q| (q * Vector3::x()).dot(up).powi(2))
            .sum::<f64>()
            / cameras.len() as f64;
        sharpness(up).max(1.0).ln() - roll / (2.0 * roll_sigma * roll_sigma)
    };
    let start = up;
    for step_deg in [6.0f64, 3.0, 1.5, 0.75, 0.4] {
        for _ in 0..4 {
            let side = up
                .cross(&if up.x.abs() < 0.9 {
                    Vector3::x()
                } else {
                    Vector3::y()
                })
                .normalize();
            let other = up.cross(&side);
            let best = (0..8)
                .map(|k| {
                    let a = std::f64::consts::FRAC_PI_4 * k as f64;
                    (up + (side * a.cos() + other * a.sin()) * step_deg.to_radians().tan())
                        .normalize()
                })
                .filter(|c| c.angle(&start) < 20f64.to_radians())
                .map(|c| (score(&c), c))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            match best {
                Some((value, candidate)) if value > score(&up) => up = candidate,
                _ => break,
            }
        }
    }
    Some(up)
}

const HOUGH_ANGLES: usize = 180;

/// A line in the floor plan: `normal · p = offset`.
#[derive(Clone, Copy)]
struct Line {
    normal: Vector2<f64>,
    offset: f64,
}

impl Line {
    fn distance(&self, p: &Vector2<f64>) -> f64 {
        (self.normal.dot(p) - self.offset).abs()
    }
}

/// Shelf fronts supported by `points`, which should be points on products
/// (inside a product box in some frame): points on the floor, walls and
/// ceiling only add lines that are no shelves.
pub fn fit_shelf_faces(points: &[StorePoint], params: &StoreMapParams) -> Vec<ShelfFace> {
    let mut left: Vec<(Vector2<f64>, StorePoint)> = points
        .iter()
        .filter(|p| p.position.coords.iter().all(|v| v.is_finite()))
        .map(|p| (p.position.coords.xy(), *p))
        .collect();
    let mut faces: Vec<ShelfFace> = Vec::new();
    // The aisles' direction, set by the first (best supported) face.
    let mut aisle: Option<f64> = None;
    while left.len() >= params.min_face_points {
        let allowed = |angle: f64| match (aisle, params.aisle_tolerance_rad) {
            (Some(a), Some(tolerance)) => quarter_turn_distance(angle, a) <= tolerance,
            _ => true,
        };
        let Some((line, votes)) = hough_line(&left, params.face_tolerance, allowed) else {
            break;
        };
        if votes < params.min_face_points {
            break;
        }
        let line = refine_line(&left, line, params.face_tolerance);
        let (on, off): (Vec<_>, Vec<_>) = left
            .into_iter()
            .partition(|(p, _)| line.distance(p) <= params.face_tolerance);
        if on.is_empty() {
            break;
        }
        let before = faces.len();
        let angle = line.normal.y.atan2(line.normal.x);
        if allowed(angle) {
            faces.extend(split_faces(&line, &on, params));
        }
        if faces.len() > before && aisle.is_none() {
            aisle = Some(angle);
        }
        left = off;
    }
    faces.sort_by_key(|f| std::cmp::Reverse(f.points));
    faces
}

/// Angle between two directions, modulo quarter turns.
fn quarter_turn_distance(a: f64, b: f64) -> f64 {
    let quarter = std::f64::consts::FRAC_PI_2;
    let d = (a - b).rem_euclid(quarter);
    d.min(quarter - d)
}

fn hough_line(
    points: &[(Vector2<f64>, StorePoint)],
    tolerance: f64,
    allowed: impl Fn(f64) -> bool,
) -> Option<(Line, usize)> {
    let radius = points.iter().map(|(p, _)| p.norm()).fold(0.0, f64::max);
    let half = (radius / tolerance).ceil() as usize + 1;
    let mut best: Option<(Line, usize)> = None;
    let mut votes = vec![0usize; 2 * half + 1];
    for i in 0..HOUGH_ANGLES {
        let angle = std::f64::consts::PI * i as f64 / HOUGH_ANGLES as f64;
        if !allowed(angle) {
            continue;
        }
        let normal = Vector2::new(angle.cos(), angle.sin());
        votes.fill(0);
        for (p, _) in points {
            let bin = (normal.dot(p) / tolerance).round() + half as f64;
            votes[bin as usize] += 1;
        }
        // Two neighbouring bins: a line may sit on the edge between them.
        for (bin, pair) in votes.windows(2).enumerate() {
            let count = pair[0] + pair[1];
            if best.is_none_or(|(_, n)| count > n) {
                let offset = (bin as f64 + 0.5 - half as f64) * tolerance;
                best = Some((Line { normal, offset }, count));
            }
        }
    }
    best
}

/// Least-squares line through the points near `line`, a few times over.
fn refine_line(points: &[(Vector2<f64>, StorePoint)], line: Line, tolerance: f64) -> Line {
    let mut line = line;
    for _ in 0..5 {
        let near: Vec<&Vector2<f64>> = points
            .iter()
            .map(|(p, _)| p)
            .filter(|p| line.distance(p) <= tolerance)
            .collect();
        if near.len() < 2 {
            break;
        }
        let mean = near.iter().copied().sum::<Vector2<f64>>() / near.len() as f64;
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for p in &near {
            let d = *p - mean;
            xx += d.x * d.x;
            xy += d.x * d.y;
            yy += d.y * d.y;
        }
        let along = 0.5 * (2.0 * xy).atan2(xx - yy);
        let mut normal = Vector2::new(-along.sin(), along.cos());
        if normal.dot(&line.normal) < 0.0 {
            normal = -normal;
        }
        line = Line {
            normal,
            offset: normal.dot(&mean),
        };
    }
    line
}

/// Cut a line's points into faces at the gaps, one side of the line at a time
/// (a thin shelf's two fronts can share a line).
fn split_faces(
    line: &Line,
    on: &[(Vector2<f64>, StorePoint)],
    params: &StoreMapParams,
) -> Vec<ShelfFace> {
    let mut faces = Vec::new();
    for side in [1.0, -1.0] {
        let normal = Vector3::new(line.normal.x, line.normal.y, 0.0) * side;
        let along = Vector3::z().cross(&normal);
        let origin = Point3::from(normal * (line.offset * side));
        let mut on_face: Vec<(f64, f64)> = on
            .iter()
            .filter(|(_, p)| (p.seen_from - origin).dot(&normal) > 0.0)
            .map(|(_, p)| ((p.position - origin).dot(&along), p.position.z))
            .collect();
        on_face.sort_by(|a, b| a.0.total_cmp(&b.0));
        for run in on_face.chunk_by(|a, b| b.0 - a.0 <= params.max_gap) {
            if run.len() < params.min_face_points {
                continue;
            }
            // Robust ends: a few stray points do not stretch the face.
            let u_range = (quantile(run, 0.01, |p| p.0), quantile(run, 0.99, |p| p.0));
            let v_range = (quantile(run, 0.02, |p| p.1), quantile(run, 0.98, |p| p.1));
            if u_range.1 - u_range.0 < params.min_face_length {
                continue;
            }
            faces.push(ShelfFace {
                origin,
                normal,
                along,
                u_range,
                v_range,
                points: run.len(),
            });
        }
    }
    faces
}

fn quantile<T>(items: &[T], q: f64, value: impl Fn(&T) -> f64) -> f64 {
    let mut values: Vec<f64> = items.iter().map(value).collect();
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * q).round() as usize]
}

struct Sighting {
    rect: BBox,
    view: usize,
    product: usize,
    area_px: f64,
}

/// Cast every product box onto the face it looks at, and merge the
/// rectangles of all views into products.
pub fn place_products(
    faces: &[ShelfFace],
    views: &[StoreView],
    params: &StoreMapParams,
) -> Vec<Product> {
    let min_sin = params.min_incidence_rad.sin();
    let mut groups: Vec<(usize, Vec<Sighting>, BBox)> = Vec::new();
    for (view_index, view) in views.iter().enumerate() {
        let center = Point3::from(view.camera_to_world.translation.vector);
        let ray = |x: f64, y: f64| {
            let bearing = Vector3::new(
                (x - view.principal_point.0) / view.focal.0,
                (y - view.principal_point.1) / view.focal.1,
                1.0,
            );
            (view.camera_to_world.rotation * bearing).normalize()
        };
        for (product_index, b) in view.products.iter().enumerate() {
            let (cx, cy) = b.center();
            let middle = ray(cx, cy);
            // The nearest face in the way hides those behind it.
            let hit = faces
                .iter()
                .enumerate()
                .filter_map(|(i, face)| {
                    let (u, v, range) = face.intersect(&center, &middle, min_sin)?;
                    let m = params.face_margin;
                    let inside = u >= face.u_range.0 - m
                        && u <= face.u_range.1 + m
                        && v >= face.v_range.0 - m
                        && v <= face.v_range.1 + m;
                    (inside && range <= params.max_range).then_some((i, range))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let Some((face_index, _)) = hit else { continue };
            let face = &faces[face_index];
            let edge = |x, y| face.intersect(&center, &ray(x, y), 0.5 * min_sin);
            let (Some(l), Some(r), Some(t), Some(d)) = (
                edge(b.x_min, cy),
                edge(b.x_max, cy),
                edge(cx, b.y_min),
                edge(cx, b.y_max),
            ) else {
                continue;
            };
            let rect = BBox::new(l.0.min(r.0), d.1.min(t.1), l.0.max(r.0), d.1.max(t.1));
            let (low, high) = params.product_size;
            if rect.width().min(rect.height()) < low || rect.width().max(rect.height()) > high {
                continue;
            }
            let sighting = Sighting {
                rect,
                view: view_index,
                product: product_index,
                area_px: b.area(),
            };
            let group = groups
                .iter()
                .enumerate()
                // One box per view and product: two boxes of a frame are two
                // products.
                .filter(|(_, g)| {
                    g.0 == face_index && g.1.last().is_some_and(|s| s.view != view_index)
                })
                .map(|(i, g)| (i, g.2.iou(&rect)))
                .filter(|(_, iou)| *iou >= params.merge_iou)
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);
            match group {
                Some(i) => {
                    groups[i].1.push(sighting);
                    groups[i].2 = median_rect(&groups[i].1);
                }
                None => groups.push((face_index, vec![sighting], rect)),
            }
        }
    }
    // The best seen first; a product overlapping one already kept is the same
    // one again, placed apart by a pose or box error.
    groups.retain(|g| g.1.len() >= params.min_product_views);
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.len()));
    let mut kept: Vec<(usize, Vec<Sighting>, BBox)> = Vec::new();
    for g in groups {
        let covered = kept
            .iter()
            .any(|k| k.0 == g.0 && overlap_of_smaller(&k.2, &g.2) > 0.5);
        if !covered {
            kept.push(g);
        }
    }
    kept.iter()
        .filter_map(|(face, sightings, rect)| {
            let best = sightings
                .iter()
                .max_by(|a, b| a.area_px.total_cmp(&b.area_px))?;
            Some(Product {
                face: *face,
                u_range: (rect.x_min, rect.x_max),
                v_range: (rect.y_min, rect.y_max),
                views: sightings.len(),
                best_view: (best.view, best.product),
            })
        })
        .collect()
}

fn median_rect(sightings: &[Sighting]) -> BBox {
    let median = |side: fn(&BBox) -> f64| quantile(sightings, 0.5, |s| side(&s.rect));
    BBox::new(
        median(|r| r.x_min),
        median(|r| r.y_min),
        median(|r| r.x_max),
        median(|r| r.y_max),
    )
}

/// Intersection over the smaller box's area.
fn overlap_of_smaller(a: &BBox, b: &BBox) -> f64 {
    let w = (a.x_max.min(b.x_max) - a.x_min.max(b.x_min)).max(0.0);
    let h = (a.y_max.min(b.y_max) - a.y_min.max(b.y_min)).max(0.0);
    let smaller = a.area().min(b.area());
    if smaller > 0.0 {
        w * h / smaller
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Rotation3, Translation3};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const F: f64 = 500.0;
    const C: (f64, f64) = (240.0, 320.0);

    /// A camera at `p` looking along the horizontal `forward`.
    fn camera(p: Point3<f64>, forward: Vector3<f64>) -> Isometry3<f64> {
        let down = -Vector3::z();
        let right = down.cross(&forward);
        let r = Rotation3::from_matrix_unchecked(Matrix3::from_columns(&[right, down, forward]));
        Isometry3::from_parts(
            Translation3::from(p.coords),
            UnitQuaternion::from_rotation_matrix(&r),
        )
    }

    fn project(pose: &Isometry3<f64>, p: &Point3<f64>) -> (f64, f64) {
        let q = pose.inverse_transform_point(p);
        (F * q.x / q.z + C.0, F * q.y / q.z + C.1)
    }

    /// An aisle along x between two shelves facing each other, at y = 0 and
    /// y = 1.8, 3 m long, with 0.2 m wide, 0.3 m high products.
    fn aisle() -> (Vec<StorePoint>, Vec<StoreView>, usize) {
        let mut rng = StdRng::seed_from_u64(7);
        let mut points = Vec::new();
        let mut views = Vec::new();
        for (y, forward) in [(0.0, -Vector3::y()), (1.8, Vector3::y())] {
            for _ in 0..400 {
                let p = Point3::new(
                    rng.gen_range(0.0..3.0),
                    y + rng.gen_range(-0.03..0.03),
                    rng.gen_range(0.2..1.7),
                );
                points.push(StorePoint {
                    position: p,
                    seen_from: Point3::new(p.x, 0.9, 1.4),
                });
            }
            for step in 0..31 {
                let pose = camera(Point3::new(0.1 * step as f64, 0.9, 1.0), forward);
                let mut products = Vec::new();
                for (col, row) in (0..15).flat_map(|c| (0..3).map(move |r| (c, r))) {
                    let (x, z) = (0.2 * col as f64 + 0.1, 0.3 * row as f64 + 0.65);
                    let a = project(&pose, &Point3::new(x - 0.09, y, z + 0.13));
                    let b = project(&pose, &Point3::new(x + 0.09, y, z - 0.13));
                    let jitter = &mut || rng.gen_range(-2.0..2.0);
                    let b = BBox::new(
                        a.0.min(b.0) + jitter(),
                        a.1.min(b.1) + jitter(),
                        a.0.max(b.0) + jitter(),
                        a.1.max(b.1) + jitter(),
                    );
                    if b.x_min > 0.0 && b.x_max < 2.0 * C.0 && b.y_min > 0.0 && b.y_max < 2.0 * C.1
                    {
                        products.push(b);
                    }
                }
                views.push(StoreView {
                    camera_to_world: pose,
                    focal: (F, F),
                    principal_point: C,
                    products,
                });
            }
        }
        (points, views, 2 * 15 * 3)
    }

    #[test]
    fn an_aisle_becomes_two_facing_shelves_with_every_product_once() {
        let (points, views, products) = aisle();
        let map = build_store_map(&points, &views, &StoreMapParams::default());
        assert_eq!(map.faces.len(), 2);
        for face in &map.faces {
            assert!((face.length() - 3.0).abs() < 0.15, "{face:?}");
            // Each faces the aisle, from its own side.
            let to_aisle = Point3::new(1.5, 0.9, 0.0) - face.origin;
            assert!((to_aisle.dot(&face.normal) - 0.9).abs() < 0.02, "{face:?}");
        }
        assert_eq!(map.products.len(), products);
        for p in &map.products {
            let w = p.u_range.1 - p.u_range.0;
            let h = p.v_range.1 - p.v_range.0;
            assert!(
                (w - 0.18).abs() < 0.015 && (h - 0.26).abs() < 0.015,
                "{p:?}"
            );
        }
    }

    #[test]
    fn stray_points_make_no_shelf_and_a_gap_splits_one() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut points: Vec<StorePoint> = Vec::new();
        let mut add = |x: f64, y: f64, z: f64| {
            points.push(StorePoint {
                position: Point3::new(x, y, z),
                seen_from: Point3::new(x, 2.0, 1.4),
            })
        };
        for _ in 0..300 {
            let x = rng.gen_range(0.0..4.0);
            // An empty stretch from 1.5 to 2.5.
            let x = if x < 2.0 { x * 0.75 } else { x + 0.5 };
            add(x, 0.0, rng.gen_range(0.0..1.6));
        }
        for _ in 0..60 {
            add(
                rng.gen_range(0.0..5.0),
                rng.gen_range(0.5..5.0),
                rng.gen_range(0.0..2.0),
            );
        }
        let faces = fit_shelf_faces(&points, &StoreMapParams::default());
        assert_eq!(faces.len(), 2, "{faces:?}");
        assert!(faces.iter().all(|f| f.normal.y > 0.99));
    }

    #[test]
    fn a_shelf_hides_the_one_behind_it() {
        let face = |y: f64| ShelfFace {
            origin: Point3::new(0.0, y, 0.0),
            normal: Vector3::y(),
            along: -Vector3::x(),
            u_range: (-1.0, 1.0),
            v_range: (0.0, 2.0),
            points: 100,
        };
        let view = StoreView {
            camera_to_world: camera(Point3::new(0.0, 2.0, 1.0), -Vector3::y()),
            focal: (F, F),
            principal_point: C,
            products: vec![BBox::from_center_size(C.0, C.1, 50.0, 50.0)],
        };
        let params = StoreMapParams {
            min_product_views: 1,
            ..Default::default()
        };
        let products = place_products(&[face(-1.0), face(0.0)], &[view], &params);
        assert_eq!(products.len(), 1);
        assert_eq!(products[0].face, 1);
        assert!((products[0].u_range.1 - products[0].u_range.0 - 0.2).abs() < 1e-9);
    }

    #[test]
    fn up_is_recovered_from_a_tilted_map() {
        let (points, views, _) = aisle();
        // Held 12° nose-down, in a world turned arbitrarily.
        let world = UnitQuaternion::from_euler_angles(0.4, -0.9, 1.3);
        let down = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -12f64.to_radians());
        let cameras: Vec<_> = views
            .iter()
            .map(|v| world * v.camera_to_world.rotation * down)
            .collect();
        let points: Vec<_> = points.iter().map(|p| world * p.position).collect();
        for tolerance in [0.05, 0.12] {
            let up = estimate_up(&points, &cameras, tolerance).unwrap();
            let error = up.angle(&(world * Vector3::z())).to_degrees();
            assert!(error < 2.0, "{error} at {tolerance}");
        }
    }
}
