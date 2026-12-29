//! A full upright 3D box for an object on the ground: length, width, height
//! and heading, from its 2D boxes over a track (Phase 1 of
//! `docs/object_pipeline_plan.md`).
//!
//! Each frame's 2D box has four edges, and each edge, unprojected, is a
//! plane through the camera. A 3D box projects tightly into that 2D box when,
//! for each of the four planes, its outermost corner lies on the plane. The
//! fit moves an upright box standing on the ground (its centre, heading and
//! size, and for a moving object a constant velocity) until that holds over
//! all frames, in angles, so near and far frames weigh alike.
//!
//! A car seen only from behind says nothing about its length, so each class
//! has a size prior (a log-normal per side), weak where the views constrain
//! the size and deciding where they do not.

use nalgebra::{DMatrix, DVector, Point3, Vector2, Vector3};

use crate::ground::{GroundTrack, GroundView};
use crate::metric::UprightBox;

/// A class's typical size: length, width, height (m), and how far each may
/// be off, as a standard deviation of its logarithm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizePrior {
    pub size: [f64; 3],
    pub log_sigma: [f64; 3],
    /// The share of each side that a detector's 2D box outlines. A car's
    /// rounded corners, bumpers and roof stay inside the cuboid that
    /// encloses it, so its box is tighter than the cuboid's projection: the
    /// fit projects a cuboid this much smaller and reports the full one.
    pub outline: [f64; 3],
}

/// The size prior of a COCO class that stands on the ground, `None` for
/// others. The sizes are typical of road scenes (KITTI's mean boxes are
/// close: car 3.9 x 1.6 x 1.5 m, pedestrian 0.8 x 0.6 x 1.8 m).
///
/// The outline of a car (0.78, 0.95, 0.90) is measured: YOLOX-S boxes
/// against KITTI's tracklet cuboids, cars within 20 m on drives 0022, 0059
/// and 0084, where it is 0.70-0.84 in length per drive. Other classes keep
/// the whole cuboid.
pub fn size_prior(class_id: u32) -> Option<SizePrior> {
    let outline = match class_id {
        2 => [0.78, 0.95, 0.90],
        _ => [1.0; 3],
    };
    let (size, log_sigma) = match class_id {
        0 => ([0.8, 0.6, 1.7], [0.3, 0.3, 0.2]),     // person
        1 => ([1.7, 0.6, 1.6], [0.2, 0.3, 0.2]),     // bicycle (with its rider)
        2 => ([4.2, 1.75, 1.55], [0.15, 0.1, 0.15]), // car
        3 => ([2.0, 0.8, 1.5], [0.2, 0.3, 0.2]),     // motorcycle
        5 => ([11.0, 2.55, 3.2], [0.3, 0.1, 0.15]),  // bus
        6 => ([15.0, 2.6, 3.5], [0.5, 0.1, 0.15]),   // train or tram
        7 => ([6.5, 2.3, 2.8], [0.4, 0.15, 0.25]),   // truck
        _ => return None,
    };
    Some(SizePrior {
        size,
        log_sigma,
        outline,
    })
}

/// Settings of [`fit_ground_box`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundBoxParams {
    /// How far a 2D box's edge may be off, as an angle (0.004 rad, about
    /// 3 px at a focal length of 720 px). Larger residuals count linearly
    /// (Huber), so a frame with a poor box does not dominate.
    pub angular_noise: f64,
    /// Gauss-Newton iterations per start (30).
    pub iterations: usize,
}

impl Default for GroundBoxParams {
    fn default() -> Self {
        Self {
            angular_noise: 0.004,
            iterations: 30,
        }
    }
}

/// The fitted box of an object on the ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundBox {
    /// The box at `timestamp_ns` (its centre halfway up; `length` is the
    /// longer side, along `yaw`).
    pub upright: UprightBox,
    /// The time of `upright`: the middle of the track.
    pub timestamp_ns: i64,
    /// Horizontal velocity (m/s); zero for a still object.
    pub velocity: Vector2<f64>,
    /// RMS of the edge residuals (rad).
    pub rms: f64,
    /// Frames with a measured range, and the RMS of their residuals in
    /// sigmas (NaN without ranges): an object that is not where its 2D
    /// boxes on the ground put it shows here.
    pub ranges: usize,
    pub range_rms: f64,
    /// Frames used.
    pub frames: usize,
}

/// A distance measured to the object in one view, as by a stereo pair
/// ([`crate::box_disparity`]): along the unit world ray `direction` from the
/// view's camera, the object's surface is `range` m away, give or take
/// `sigma`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeView {
    pub direction: Vector3<f64>,
    pub range: f64,
    pub sigma: f64,
}

/// A range measurement with the view's camera and time.
#[derive(Debug, Clone, Copy)]
struct RangeRay {
    camera: Point3<f64>,
    direction: Vector3<f64>,
    range: f64,
    sigma: f64,
    seconds: f64,
}

/// One edge plane of a view: through `camera`, with unit `normal` pointing
/// out of the 2D box.
#[derive(Debug, Clone, Copy)]
struct EdgePlane {
    camera: Point3<f64>,
    normal: Vector3<f64>,
    seconds: f64,
}

fn edge_planes(views: &[GroundView], t_ref: i64) -> Vec<EdgePlane> {
    let mut planes = Vec::with_capacity(4 * views.len());
    for v in views {
        let c = &v.rays.corners;
        let inside = (c[0] + c[1] + c[2] + c[3]).normalize();
        for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
            let Some(mut n) = c[a].cross(&c[b]).try_normalize(1e-12) else {
                continue;
            };
            if n.dot(&inside) > 0.0 {
                n = -n;
            }
            planes.push(EdgePlane {
                camera: v.camera_center,
                normal: n,
                seconds: (v.timestamp_ns - t_ref) as f64 * 1e-9,
            });
        }
    }
    planes
}

/// Parameters: x, y, yaw, log l, log w, log h, then vx, vy when moving.
fn corners(p: &[f64], outline: &[f64; 3], ground_z: f64, seconds: f64) -> [Point3<f64>; 8] {
    let (vx, vy) = if p.len() > 6 {
        (p[6], p[7])
    } else {
        (0.0, 0.0)
    };
    let (x, y) = (p[0] + vx * seconds, p[1] + vy * seconds);
    let (s, c) = p[2].sin_cos();
    let (l, w, h) = (
        p[3].exp() * outline[0] / 2.0,
        p[4].exp() * outline[1] / 2.0,
        p[5].exp() * outline[2],
    );
    let mut out = [Point3::origin(); 8];
    for (i, (a, b)) in [(l, w), (l, -w), (-l, -w), (-l, w)].iter().enumerate() {
        let (px, py) = (x + c * a - s * b, y + s * a + c * b);
        out[i] = Point3::new(px, py, ground_z);
        out[i + 4] = Point3::new(px, py, ground_z + h);
    }
    out
}

/// Where the ray from `camera` along unit `direction` first meets the box
/// `p` (outlined as the fit projects it): the distance along the ray. A ray
/// that misses gets the distance to the box's centre less half its width,
/// which is continuous enough to pull the box back onto the ray.
fn ray_hit(p: &[f64], outline: &[f64; 3], ground_z: f64, ray: &RangeRay) -> f64 {
    let (vx, vy) = if p.len() > 6 {
        (p[6], p[7])
    } else {
        (0.0, 0.0)
    };
    let (x, y) = (p[0] + vx * ray.seconds, p[1] + vy * ray.seconds);
    let (s, c) = p[2].sin_cos();
    let half = [p[3].exp() * outline[0] / 2.0, p[4].exp() * outline[1] / 2.0];
    let h = p[5].exp() * outline[2];
    // Into the box's frame: x along its length, z up from the ground.
    let (ox, oy) = (ray.camera.x - x, ray.camera.y - y);
    let o = [
        c * ox + s * oy,
        -s * ox + c * oy,
        ray.camera.z - ground_z - h / 2.0,
    ];
    let d = [
        c * ray.direction.x + s * ray.direction.y,
        -s * ray.direction.x + c * ray.direction.y,
        ray.direction.z,
    ];
    let lim = [half[0], half[1], h / 2.0];
    let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
    for k in 0..3 {
        if d[k].abs() < 1e-12 {
            if o[k].abs() > lim[k] {
                t0 = f64::INFINITY;
            }
            continue;
        }
        let (a, b) = ((-lim[k] - o[k]) / d[k], (lim[k] - o[k]) / d[k]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    if t0 <= t1 && t0 > 0.0 {
        t0
    } else {
        let to_centre = -(o[0] * d[0] + o[1] * d[1] + o[2] * d[2]);
        to_centre - half[1]
    }
}

/// Residuals: one per edge plane (the outermost corner's angle out of the
/// plane, over the noise), one per range (the box's distance along the ray
/// against the measured one, over its sigma), then one per side for the
/// prior.
fn residuals(
    p: &[f64],
    planes: &[EdgePlane],
    ranges: &[RangeRay],
    ground_z: f64,
    prior: &SizePrior,
    noise: f64,
) -> DVector<f64> {
    let robust = planes.len() + ranges.len();
    let mut r = DVector::zeros(robust + 3);
    for (i, plane) in planes.iter().enumerate() {
        let worst = corners(p, &prior.outline, ground_z, plane.seconds)
            .iter()
            .filter_map(|k| (k - plane.camera).try_normalize(1e-9))
            .map(|u| plane.normal.dot(&u))
            .fold(f64::NEG_INFINITY, f64::max);
        r[i] = worst / noise;
    }
    for (i, ray) in ranges.iter().enumerate() {
        r[planes.len() + i] = (ray_hit(p, &prior.outline, ground_z, ray) - ray.range) / ray.sigma;
    }
    for k in 0..3 {
        r[robust + k] = (p[3 + k] - prior.size[k].ln()) / prior.log_sigma[k];
    }
    r
}

/// Huber weights for the edge and range residuals (the prior's stay 1).
fn huber_weights(r: &DVector<f64>, n_edges: usize) -> DVector<f64> {
    const K: f64 = 1.5;
    DVector::from_fn(r.len(), |i, _| {
        if i < n_edges && r[i].abs() > K {
            K / r[i].abs()
        } else {
            1.0
        }
    })
}

fn cost(r: &DVector<f64>, n_edges: usize) -> f64 {
    const K: f64 = 1.5;
    r.iter()
        .enumerate()
        .map(|(i, &x)| {
            if i < n_edges && x.abs() > K {
                K * (2.0 * x.abs() - K)
            } else {
                x * x
            }
        })
        .sum()
}

/// Levenberg-Marquardt with a numerical Jacobian and Huber reweighting.
fn refine(
    mut p: Vec<f64>,
    planes: &[EdgePlane],
    ranges: &[RangeRay],
    ground_z: f64,
    prior: &SizePrior,
    params: &GroundBoxParams,
) -> (Vec<f64>, f64) {
    let n = p.len();
    let robust = planes.len() + ranges.len();
    let eval = |p: &[f64]| residuals(p, planes, ranges, ground_z, prior, params.angular_noise);
    let mut r = eval(&p);
    let mut c = cost(&r, robust);
    let mut lambda = 1e-3;
    for _ in 0..params.iterations {
        let w = huber_weights(&r, robust);
        let mut jac = DMatrix::zeros(r.len(), n);
        for j in 0..n {
            let step = 1e-6 * (1.0 + p[j].abs());
            let mut q = p.clone();
            q[j] += step;
            let rq = eval(&q);
            jac.set_column(j, &((rq - &r) / step));
        }
        let jw = DMatrix::from_fn(r.len(), n, |i, j| jac[(i, j)] * w[i].sqrt());
        let rw = DVector::from_fn(r.len(), |i, _| r[i] * w[i].sqrt());
        let jtj = jw.transpose() * &jw;
        let jtr = jw.transpose() * &rw;
        let mut improved = false;
        for _ in 0..8 {
            let mut a = jtj.clone();
            for d in 0..n {
                a[(d, d)] += lambda * (1.0 + jtj[(d, d)]);
            }
            let Some(delta) = a.lu().solve(&(-&jtr)) else {
                lambda *= 10.0;
                continue;
            };
            let q: Vec<f64> = p.iter().zip(delta.iter()).map(|(a, b)| a + b).collect();
            let rq = eval(&q);
            let cq = cost(&rq, robust);
            if cq < c {
                let converged = (c - cq) < 1e-9 * c.max(1.0);
                (p, r, c) = (q, rq, cq);
                lambda = (lambda * 0.3).max(1e-9);
                improved = !converged;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    (p, c)
}

/// Fit an upright box standing on `ground_z` to an object's `views`. The
/// track (from [`crate::summarize_ground_track`]) gives where to start and
/// whether the object moves; a moving object's box moves at a fitted
/// constant velocity, a still one's stays. `None` without a size prior for
/// the class or with fewer than two views.
pub fn fit_ground_box(
    views: &[GroundView],
    ground_z: f64,
    track: &GroundTrack,
    params: &GroundBoxParams,
) -> Option<GroundBox> {
    fit_ground_box_with_ranges(views, &vec![None; views.len()], ground_z, track, params)
}

/// [`fit_ground_box`] with a measured distance in some views (`ranges[i]`
/// for `views[i]`, as from a stereo pair). Far away, where a pixel of the
/// box's bottom edge moves the foot by metres, the ranges place the box; the
/// fit also starts from them.
pub fn fit_ground_box_with_ranges(
    views: &[GroundView],
    ranges: &[Option<RangeView>],
    ground_z: f64,
    track: &GroundTrack,
    params: &GroundBoxParams,
) -> Option<GroundBox> {
    let prior = size_prior(track.class_id)?;
    if views.len() < 2 || track.path.is_empty() || ranges.len() != views.len() {
        return None;
    }
    let t_ref = views[views.len() / 2].timestamp_ns;
    let planes = edge_planes(views, t_ref);
    let rays: Vec<RangeRay> = views
        .iter()
        .zip(ranges)
        .filter_map(|(v, r)| {
            let r = r.as_ref()?;
            Some(RangeRay {
                camera: v.camera_center,
                direction: r.direction.try_normalize(1e-12)?,
                range: r.range,
                sigma: r.sigma,
                seconds: (v.timestamp_ns - t_ref) as f64 * 1e-9,
            })
        })
        .collect();
    // Start behind the near edge that ground contact found (or, with ranges,
    // the surface the range nearest in time found), away from the camera, by
    // a quarter of the typical length plus width.
    let mut feet: Vec<(i64, Point3<f64>)> = track.path.clone();
    feet.sort_by_key(|(t, _)| (t - t_ref).abs());
    let mut foot = feet[0].1;
    if let Some(ray) = rays
        .iter()
        .filter(|r| !track.moving || r.seconds.abs() < 0.5)
        .min_by(|a, b| a.seconds.abs().total_cmp(&b.seconds.abs()))
    {
        foot = ray.camera + ray.direction * ray.range;
    }
    let cam = views[views.len() / 2].camera_center;
    let away = Vector2::new(foot.x - cam.x, foot.y - cam.y)
        .try_normalize(1e-9)
        .unwrap_or_else(|| Vector2::new(1.0, 0.0));
    let back = (prior.size[0] + prior.size[1]) / 4.0;
    let start = Vector2::new(foot.x, foot.y) + away * back;
    let look = away.y.atan2(away.x);
    let yaws: Vec<f64> = if track.moving {
        vec![track.velocity.y.atan2(track.velocity.x)]
    } else {
        (0..4)
            .map(|k| look + k as f64 * std::f64::consts::FRAC_PI_4)
            .collect()
    };
    let mut best: Option<(Vec<f64>, f64)> = None;
    for yaw in yaws {
        let mut p = vec![
            start.x,
            start.y,
            yaw,
            prior.size[0].ln(),
            prior.size[1].ln(),
            prior.size[2].ln(),
        ];
        if track.moving {
            p.extend([track.velocity.x, track.velocity.y]);
        }
        let (p, c) = refine(p, &planes, &rays, ground_z, &prior, params);
        if best.as_ref().is_none_or(|(_, b)| c < *b) {
            best = Some((p, c));
        }
    }
    let (p, _) = best?;
    let r = residuals(&p, &planes, &rays, ground_z, &prior, params.angular_noise);
    let rms = (r.rows(0, planes.len()).norm_squared() / planes.len().max(1) as f64).sqrt()
        * params.angular_noise;
    let range_rms = if rays.is_empty() {
        f64::NAN
    } else {
        (r.rows(planes.len(), rays.len()).norm_squared() / rays.len() as f64).sqrt()
    };
    let (mut length, mut width, height) = (p[3].exp(), p[4].exp(), p[5].exp());
    let mut yaw = p[2];
    if width > length {
        std::mem::swap(&mut length, &mut width);
        yaw += std::f64::consts::FRAC_PI_2;
    }
    // A heading is a line: keep it in (-pi/2, pi/2].
    yaw = yaw.rem_euclid(std::f64::consts::PI);
    if yaw > std::f64::consts::FRAC_PI_2 {
        yaw -= std::f64::consts::PI;
    }
    let velocity = if p.len() > 6 {
        Vector2::new(p[6], p[7])
    } else {
        Vector2::zeros()
    };
    Some(GroundBox {
        upright: UprightBox {
            center: Point3::new(p[0], p[1], ground_z + height / 2.0),
            length,
            width,
            height,
            yaw,
        },
        timestamp_ns: t_ref,
        velocity,
        rms,
        ranges: rays.len(),
        range_rms,
        frames: views.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ground::BoxRays;
    use nalgebra::{Matrix3, Rotation3, UnitQuaternion};

    const F: f64 = 720.0;
    /// The tests' 2D boxes outline a car as the fit expects.
    const CAR_OUTLINE: [f64; 3] = [0.78, 0.95, 0.90];

    /// A camera at `center` looking along world `forward` (horizontal),
    /// image x to the right, y down.
    fn camera(forward: Vector3<f64>) -> UnitQuaternion<f64> {
        let z = forward.normalize();
        let x = z.cross(&Vector3::z()).normalize();
        let y = z.cross(&x);
        UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
            Matrix3::from_columns(&[x, y, z]),
        ))
    }

    /// The view of `corners` from `center`: their 2D bounding box, as rays.
    fn view(
        center: Point3<f64>,
        rot: UnitQuaternion<f64>,
        corners: &[Point3<f64>; 8],
        t: i64,
    ) -> GroundView {
        let inv = rot.inverse();
        let (mut u0, mut v0, mut u1, mut v1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for k in corners {
            let p = inv * (k - center);
            let (u, v) = (F * p.x / p.z, F * p.y / p.z);
            (u0, v0, u1, v1) = (u0.min(u), v0.min(v), u1.max(u), v1.max(v));
        }
        let bbox = crate::BBox::new(u0, v0, u1, v1);
        let rays =
            BoxRays::from_box(&bbox, &rot, |x, y| Some(Vector3::new(x / F, y / F, 1.0))).unwrap();
        GroundView {
            timestamp_ns: t,
            camera_center: center,
            rays,
        }
    }

    fn track(
        class_id: u32,
        foot: Point3<f64>,
        moving: bool,
        velocity: Vector2<f64>,
    ) -> GroundTrack {
        GroundTrack {
            object_id: 1,
            class_id,
            height: 1.5,
            width: 1.8,
            distance: 10.0,
            path: vec![(0, foot)],
            velocity,
            speed_sigma: 0.1,
            moving,
            speed: velocity.norm(),
        }
    }

    /// A parked car beside the road, approached by a camera 1.65 m up.
    #[test]
    fn recovers_a_parked_car_approached() {
        let (l, w, h, yaw): (f64, f64, f64, f64) = (4.6, 1.8, 1.5, 0.3);
        let truth = [12.0, 4.0, yaw, l.ln(), w.ln(), h.ln()];
        let corners = corners(&truth, &CAR_OUTLINE, 0.0, 0.0);
        let views: Vec<GroundView> = (0..7)
            .map(|k| {
                let c = Point3::new(k as f64 * 1.0, 0.0, 1.65);
                view(c, camera(Vector3::x()), &corners, k as i64 * 100_000_000)
            })
            .collect();
        let near = Point3::new(10.5, 3.2, 0.0);
        let fit = fit_ground_box(
            &views,
            0.0,
            &track(2, near, false, Vector2::zeros()),
            &GroundBoxParams::default(),
        )
        .expect("a box");
        let b = fit.upright;
        assert!((b.length - l).abs() < 0.25, "length {}", b.length);
        assert!((b.width - w).abs() < 0.1, "width {}", b.width);
        assert!((b.height - h).abs() < 0.05, "height {}", b.height);
        assert!((b.yaw - yaw).abs() < 0.03, "yaw {}", b.yaw);
        assert!(
            (b.center.x - 12.0).abs() < 0.1 && (b.center.y - 4.0).abs() < 0.1,
            "{:?}",
            b.center
        );
        assert!(fit.rms < 1e-3, "rms {}", fit.rms);
    }

    /// A car 35 m ahead, with the ground taken 15 cm too high: ground
    /// contact alone puts it metres off, the ranges put it back.
    #[test]
    fn ranges_place_a_far_car_despite_a_wrong_ground() {
        let truth = [35.0, 2.0, 0.1, 4.2_f64.ln(), 1.75_f64.ln(), 1.5_f64.ln()];
        let corners = corners(&truth, &CAR_OUTLINE, 0.0, 0.0);
        let mut views = Vec::new();
        let mut ranges = Vec::new();
        for k in 0..6 {
            let c = Point3::new(k as f64 * 0.5, 0.0, 1.65);
            let v = view(c, camera(Vector3::x()), &corners, k as i64 * 100_000_000);
            let direction = (v.rays.corners.iter().sum::<Vector3<f64>>()).normalize();
            let ray = RangeRay {
                camera: c,
                direction,
                range: 0.0,
                sigma: 1.0,
                seconds: 0.0,
            };
            let range = ray_hit(&truth, &CAR_OUTLINE, 0.0, &ray);
            ranges.push(Some(RangeView {
                direction,
                range,
                sigma: 0.5,
            }));
            views.push(v);
        }
        let t = track(2, Point3::new(33.0, 2.0, 0.15), false, Vector2::zeros());
        let wrong_ground = 0.15;
        let params = GroundBoxParams::default();
        let plain = fit_ground_box(&views, wrong_ground, &t, &params).expect("a box");
        let ranged =
            fit_ground_box_with_ranges(&views, &ranges, wrong_ground, &t, &params).expect("a box");
        let off = |b: &GroundBox| (b.upright.center.x - 35.0).hypot(b.upright.center.y - 2.0);
        assert!(
            off(&plain) > 2.0,
            "without ranges {:?}",
            plain.upright.center
        );
        assert!(
            off(&ranged) < 0.5,
            "with ranges {:?}",
            ranged.upright.center
        );
    }

    /// Seen only from straight behind, the length is the prior's.
    #[test]
    fn falls_back_on_the_prior_for_an_unseen_side() {
        let truth = [15.0, 0.0, 0.0, 4.0_f64.ln(), 1.7_f64.ln(), 1.5_f64.ln()];
        let corners = corners(&truth, &CAR_OUTLINE, 0.0, 0.0);
        let views: Vec<GroundView> = (0..6)
            .map(|k| {
                view(
                    Point3::new(0.0, 0.0, 1.65),
                    camera(Vector3::x()),
                    &corners,
                    k,
                )
            })
            .collect();
        let fit = fit_ground_box(
            &views,
            0.0,
            &track(2, Point3::new(13.0, 0.0, 0.0), false, Vector2::zeros()),
            &GroundBoxParams::default(),
        )
        .expect("a box");
        assert!(
            (fit.upright.width - 1.7).abs() < 0.1,
            "width {}",
            fit.upright.width
        );
        assert!(
            (fit.upright.length - 4.2).abs() < 0.6,
            "length {}",
            fit.upright.length
        );
    }

    /// A car crossing ahead at 5 m/s: the box moves with it.
    #[test]
    fn follows_a_moving_car() {
        let (l, w, h): (f64, f64, f64) = (4.2, 1.7, 1.5);
        let v = Vector2::new(0.0, 5.0);
        let views: Vec<GroundView> = (0..10)
            .map(|k| {
                let s = (k as f64 - 5.0) * 0.1;
                let p = [
                    20.0 + v.x * s,
                    -3.0 + v.y * s,
                    std::f64::consts::FRAC_PI_2,
                    l.ln(),
                    w.ln(),
                    h.ln(),
                ];
                view(
                    Point3::new(0.0, 0.0, 1.65),
                    camera(Vector3::x()),
                    &corners(&p, &CAR_OUTLINE, 0.0, 0.0),
                    k * 100_000_000,
                )
            })
            .collect();
        let fit = fit_ground_box(
            &views,
            0.0,
            &track(
                2,
                Point3::new(19.0, -3.0, 0.0),
                true,
                Vector2::new(0.0, 4.0),
            ),
            &GroundBoxParams::default(),
        )
        .expect("a box");
        assert!(
            (fit.velocity - v).norm() < 0.3,
            "velocity {:?}",
            fit.velocity
        );
        assert!(
            (fit.upright.length - l).abs() < 0.3,
            "length {}",
            fit.upright.length
        );
        assert!(
            (fit.upright.yaw.abs() - std::f64::consts::FRAC_PI_2).abs() < 0.1,
            "yaw {}",
            fit.upright.yaw
        );
    }
}
