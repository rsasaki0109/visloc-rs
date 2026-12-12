//! Rolling-shutter bundle adjustment for survey blocks.
//!
//! Most drone cameras read their sensor out row by row: the last row is
//! exposed some 20–60 ms after the first. A camera moving at 10 m/s therefore
//! moves 0.2–0.6 m during the readout of one image. A global-shutter model
//! cannot represent that shift, and the error shows up in the reconstruction
//! as a systematic bending and a wrong scale or height.
//!
//! This module adds a linear motion model per image during the readout, as
//! photogrammetry suites do. An observation in row `v` of an image of height
//! `h` was exposed at the readout fraction `τ = (v − h/2) / h ∈ [−½, ½]`. The
//! camera at that moment has
//!
//! - centre `C(τ) = C + τ d`, where `d` is the displacement over the whole
//!   readout in world units;
//! - rotation `R(τ) = Exp(τ ω) R`, where `R` is world-to-camera and `ω` is
//!   the rotation over the readout, in the camera frame.
//!
//! The point is projected through `p = R(τ) (X − C(τ))` and the camera's lens
//! model. Using the observed row for `τ` is the usual first-order
//! approximation: the error is the reprojection error times the motion
//! during one row.
//!
//! [`adjust`] estimates every image's `(R, C, d, ω)` together with the tie
//! points, and optionally the shared intrinsics. It uses Levenberg–Marquardt
//! with the points eliminated by a Schur complement, a dense reduced camera
//! system and a Huber loss on the reprojection error.
//!
//! - Points listed in `fixed_points` (ground control points at their
//!   survey) and optional camera-centre priors fix the gauge.
//! - `d` and `ω` have weak zero-mean priors. With
//!   [`RsConfig::rolling_shutter`] off, the same solver runs a
//!   global-shutter BA, which is the baseline that a comparison needs.
//! - [`triangulate`] intersects check points with the same model.
//!
//! The dense reduced system is sized for blocks of up to a few hundred
//! images: (12 N + k)² entries for N images and k free intrinsics.

use std::collections::BTreeSet;

use nalgebra::{DMatrix, DVector, Matrix3, Point2, Point3, UnitQuaternion, Vector3};
use rayon::prelude::*;
use visloc_core::geometry::Pose;
use visloc_core::types::Camera;

/// Per-image state: the pose at mid-readout and the motion during readout.
#[derive(Debug, Clone, PartialEq)]
pub struct RsImage {
    /// World-to-camera rotation at mid-readout (`τ = 0`).
    pub rotation: UnitQuaternion<f64>,
    /// Camera centre at mid-readout.
    pub center: Point3<f64>,
    /// Displacement of the centre over the whole readout (world units).
    pub displacement: Vector3<f64>,
    /// Rotation over the whole readout (rad, camera frame).
    pub rotation_rate: Vector3<f64>,
}

impl RsImage {
    /// A static image (no motion during readout) at `pose`.
    pub fn from_pose(pose: &Pose) -> Self {
        Self {
            rotation: pose.world_to_camera.rotation,
            center: pose.camera_center_world(),
            displacement: Vector3::zeros(),
            rotation_rate: Vector3::zeros(),
        }
    }

    /// The pose at mid-readout.
    pub fn pose(&self) -> Pose {
        Pose::from_world_to_camera(self.rotation, -(self.rotation * self.center.coords))
    }

    /// World-to-camera rotation and camera centre at readout fraction `tau`.
    pub fn at(&self, tau: f64) -> (UnitQuaternion<f64>, Point3<f64>) {
        (
            UnitQuaternion::from_scaled_axis(self.rotation_rate * tau) * self.rotation,
            self.center + self.displacement * tau,
        )
    }

    /// The point in the camera frame at readout fraction `tau`.
    pub fn transform(&self, point: &Point3<f64>, tau: f64) -> Point3<f64> {
        let (r, c) = self.at(tau);
        Point3::from(r * (point - c))
    }
}

/// One tie-point (or GCP) observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RsObservation {
    pub image: usize,
    pub point: usize,
    /// Pixel (COLMAP convention, as [`Camera::project`]).
    pub xy: Point2<f64>,
}

/// A camera-centre prior (e.g. GNSS) with per-axis standard deviations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CenterPrior {
    pub center: Point3<f64>,
    pub std_dev: Vector3<f64>,
}

/// [`adjust`] settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RsConfig {
    /// Estimate `d` and `ω` (rolling shutter). Off: global-shutter BA
    /// (motion held at its input, normally zero).
    pub rolling_shutter: bool,
    /// Prior σ of each displacement component (world units).
    pub displacement_sigma: f64,
    /// Prior σ of each rotation-rate component (rad over the readout).
    pub rotation_sigma: f64,
    /// Indices into `camera.params` refined jointly (shared by all images).
    pub refine_intrinsics: Vec<usize>,
    /// Shared-readout model: with `Some(u)` (one vector per image, e.g. the
    /// spacing to the neighbouring images along the strip), every image's
    /// displacement is `k u_i` with one scalar `k` for the whole block and
    /// no rotation during readout. One parameter instead of six per image:
    /// right for a constant speed and frame interval, and far better
    /// conditioned. The motion priors do not apply.
    pub shared_directions: Option<Vec<Vector3<f64>>>,
    /// Huber threshold on the reprojection error (pixels).
    pub huber_px: f64,
    pub max_iterations: usize,
    /// Stop when the relative cost decrease of an accepted step is below this.
    pub cost_tolerance: f64,
}

impl Default for RsConfig {
    fn default() -> Self {
        Self {
            rolling_shutter: true,
            displacement_sigma: 2.0,
            rotation_sigma: 0.1,
            refine_intrinsics: Vec::new(),
            shared_directions: None,
            huber_px: 2.0,
            max_iterations: 50,
            cost_tolerance: 1e-7,
        }
    }
}

/// [`adjust`]'s outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct RsReport {
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations: usize,
    /// RMS reprojection error over all observations after the solve (px).
    pub rms_px: f64,
    pub observations: usize,
    /// The shared-readout scale `k` (shared mode only).
    pub readout_scale: Option<f64>,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum RsError {
    #[error("no observations")]
    Empty,
    #[error("observation {0} refers to a missing image or point")]
    BadIndex(usize),
    #[error("the camera does not project the initial points")]
    Projection,
}

const IMAGE_DOF: usize = 12;

/// One observation's normal-equation pieces: its columns in the reduced
/// system, `Jyᵀ W Jy`, `Jyᵀ W Jp` and `Jyᵀ W r`.
type ObsBlock = (Vec<usize>, DMatrix<f64>, DMatrix<f64>, DVector<f64>);

fn readout_fraction(camera: &Camera, xy: &Point2<f64>) -> f64 {
    let h = f64::from(camera.height.max(1));
    (xy.y - 0.5 * h) / h
}

fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Residual (projected − observed) of one observation, `None` if it does
/// not project.
fn residual(
    camera: &Camera,
    image: &RsImage,
    point: &Point3<f64>,
    xy: &Point2<f64>,
) -> Option<[f64; 2]> {
    let tau = readout_fraction(camera, xy);
    let pc = image.transform(point, tau);
    if pc.z <= 0.0 {
        return None;
    }
    let px = camera.project(&pc)?;
    Some([px.x - xy.x, px.y - xy.y])
}

fn huber_weight(norm: f64, k: f64) -> f64 {
    if norm <= k {
        1.0
    } else {
        k / norm
    }
}

fn huber_cost(norm: f64, k: f64) -> f64 {
    if norm <= k {
        0.5 * norm * norm
    } else {
        k * (norm - 0.5 * k)
    }
}

/// Linearisation of one observation: residual, Jacobian w.r.t. the image's
/// 12 parameters `[δθ, δC, δd, δω]`, the point (3) and the free intrinsics.
struct Linearized {
    r: [f64; 2],
    j_image: nalgebra::SMatrix<f64, 2, 12>,
    j_point: nalgebra::SMatrix<f64, 2, 3>,
    j_intr: DMatrix<f64>,
}

fn linearize(
    camera: &Camera,
    image: &RsImage,
    point: &Point3<f64>,
    xy: &Point2<f64>,
    intrinsics: &[usize],
) -> Option<Linearized> {
    let tau = readout_fraction(camera, xy);
    let (r_tau, c_tau) = image.at(tau);
    let q = point - c_tau;
    let rq = image.rotation * q;
    let pc = Point3::from(r_tau * q);
    if pc.z <= 0.0 {
        return None;
    }
    let (px, jp) = camera.project_with_point_jacobian(&pc)?;
    let r_mat = r_tau.to_rotation_matrix().into_inner();
    let e_mat = UnitQuaternion::from_scaled_axis(image.rotation_rate * tau)
        .to_rotation_matrix()
        .into_inner();
    let d_theta = -e_mat * skew(&rq);
    let d_c = -r_mat;
    let d_d = -r_mat * tau;
    let d_w = -skew(&pc.coords) * tau;
    let mut j_image = nalgebra::SMatrix::<f64, 2, 12>::zeros();
    j_image
        .fixed_view_mut::<2, 3>(0, 0)
        .copy_from(&(jp * d_theta));
    j_image.fixed_view_mut::<2, 3>(0, 3).copy_from(&(jp * d_c));
    j_image.fixed_view_mut::<2, 3>(0, 6).copy_from(&(jp * d_d));
    j_image.fixed_view_mut::<2, 3>(0, 9).copy_from(&(jp * d_w));
    let j_point = jp * r_mat;
    let mut j_intr = DMatrix::zeros(2, intrinsics.len());
    if !intrinsics.is_empty() {
        let mut cam = camera.clone();
        for (k, &index) in intrinsics.iter().enumerate() {
            let p0 = camera.params[index];
            let h = 1e-7 * p0.abs().max(1.0);
            cam.params[index] = p0 + h;
            let plus = cam.project(&pc)?;
            cam.params[index] = p0 - h;
            let minus = cam.project(&pc)?;
            cam.params[index] = p0;
            j_intr[(0, k)] = (plus.x - minus.x) / (2.0 * h);
            j_intr[(1, k)] = (plus.y - minus.y) / (2.0 * h);
        }
    }
    Some(Linearized {
        r: [px.x - xy.x, px.y - xy.y],
        j_image,
        j_point,
        j_intr,
    })
}

struct Problem<'a> {
    observations: &'a [RsObservation],
    /// Observation indices per point.
    by_point: Vec<Vec<usize>>,
    fixed_points: &'a BTreeSet<usize>,
    priors: Option<&'a [Option<CenterPrior>]>,
    config: &'a RsConfig,
}

impl Problem<'_> {
    fn cost(&self, camera: &Camera, images: &[RsImage], points: &[Point3<f64>]) -> f64 {
        let k = self.config.huber_px;
        let reproj: f64 = self
            .observations
            .par_iter()
            .map(
                |o| match residual(camera, &images[o.image], &points[o.point], &o.xy) {
                    Some(r) => huber_cost(r[0].hypot(r[1]), k),
                    // A point behind the camera costs as a large error.
                    None => huber_cost(1e4, k),
                },
            )
            .sum();
        reproj + self.prior_cost(images)
    }

    fn prior_cost(&self, images: &[RsImage]) -> f64 {
        let mut c = 0.0;
        if self.config.rolling_shutter && self.config.shared_directions.is_none() {
            let (sd, sw) = (self.config.displacement_sigma, self.config.rotation_sigma);
            for im in images {
                c += 0.5 * im.displacement.norm_squared() / (sd * sd);
                c += 0.5 * im.rotation_rate.norm_squared() / (sw * sw);
            }
        }
        if let Some(priors) = self.priors {
            for (im, prior) in images.iter().zip(priors) {
                if let Some(p) = prior {
                    let e = im.center - p.center;
                    for a in 0..3 {
                        if p.std_dev[a] > 0.0 && p.std_dev[a].is_finite() {
                            c += 0.5 * (e[a] / p.std_dev[a]).powi(2);
                        }
                    }
                }
            }
        }
        c
    }
}

/// Rolling-shutter (or, with [`RsConfig::rolling_shutter`] off,
/// global-shutter) bundle adjustment; see the module documentation.
///
/// `images`, `points` and `camera` are refined in place. Points in
/// `fixed_points` stay where they are (control points); `priors`, when
/// given, has one optional camera-centre prior per image.
pub fn adjust(
    camera: &mut Camera,
    images: &mut [RsImage],
    points: &mut [Point3<f64>],
    observations: &[RsObservation],
    fixed_points: &BTreeSet<usize>,
    priors: Option<&[Option<CenterPrior>]>,
    config: &RsConfig,
) -> Result<RsReport, RsError> {
    if observations.is_empty() {
        return Err(RsError::Empty);
    }
    let mut by_point = vec![Vec::new(); points.len()];
    for (i, o) in observations.iter().enumerate() {
        if o.image >= images.len() || o.point >= points.len() {
            return Err(RsError::BadIndex(i));
        }
        by_point[o.point].push(i);
    }
    let problem = Problem {
        observations,
        by_point,
        fixed_points,
        priors,
        config,
    };
    let n_images = images.len();
    let k = config.refine_intrinsics.len();
    let shared = if config.rolling_shutter {
        config.shared_directions.as_deref()
    } else {
        None
    };
    if shared.is_some_and(|u| u.len() != n_images) {
        return Err(RsError::BadIndex(n_images));
    }
    let dim = IMAGE_DOF * n_images + k + usize::from(shared.is_some());
    let intr_base = IMAGE_DOF * n_images;
    let shared_index = intr_base + k;
    // Shared mode starts from k = 0 (no motion).
    let mut readout_scale = 0.0;
    if let Some(u) = shared {
        for (im, ui) in images.iter_mut().zip(u) {
            im.displacement = ui * readout_scale;
            im.rotation_rate = Vector3::zeros();
        }
    }

    let mut cost = problem.cost(camera, images, points);
    if !cost.is_finite() {
        return Err(RsError::Projection);
    }
    let initial_cost = cost;
    let mut lambda = 1e-4;
    let mut iterations = 0;
    let mut converged = false;
    for _ in 0..config.max_iterations {
        iterations += 1;
        // --- Build the reduced camera system --------------------------------
        let huber = config.huber_px;
        let free_point = |p: usize| !problem.fixed_points.contains(&p);
        let intr = &config.refine_intrinsics;
        // Per point: (S contributions as triplet blocks, g_y contribution,
        // Hpp, gp, the per-observation W blocks) are computed in parallel.
        struct PointBlock {
            hpp: Matrix3<f64>,
            gp: Vector3<f64>,
            // (column indices into y, Jy^T W J_p (m × 3), Jy^T W r)
            obs: Vec<ObsBlock>,
        }
        let cam_ref = &*camera;
        let images_ref = &*images;
        let points_ref = &*points;
        let blocks: Vec<Option<PointBlock>> = (0..points_ref.len())
            .into_par_iter()
            .map(|p| {
                let obs_ids = &problem.by_point[p];
                if obs_ids.is_empty() {
                    return None;
                }
                let mut hpp = Matrix3::zeros();
                let mut gp = Vector3::zeros();
                let mut obs = Vec::with_capacity(obs_ids.len());
                for &oi in obs_ids {
                    let o = &problem.observations[oi];
                    let Some(lin) =
                        linearize(cam_ref, &images_ref[o.image], &points_ref[p], &o.xy, intr)
                    else {
                        continue;
                    };
                    let rn = lin.r[0].hypot(lin.r[1]);
                    let w = huber_weight(rn, huber);
                    let r = nalgebra::Vector2::new(lin.r[0], lin.r[1]);
                    // Jy = [J_image | J_intr], columns at the image block and
                    // the intrinsics block.
                    let m = IMAGE_DOF + intr.len() + usize::from(shared.is_some());
                    let mut jy = DMatrix::zeros(2, m);
                    jy.view_mut((0, 0), (2, IMAGE_DOF)).copy_from(&lin.j_image);
                    if !intr.is_empty() {
                        jy.view_mut((0, IMAGE_DOF), (2, intr.len()))
                            .copy_from(&lin.j_intr);
                    }
                    let mut cols: Vec<usize> =
                        (0..IMAGE_DOF).map(|c| IMAGE_DOF * o.image + c).collect();
                    cols.extend((0..intr.len()).map(|c| intr_base + c));
                    if let Some(u) = shared {
                        let jk = lin.j_image.fixed_view::<2, 3>(0, 6) * u[o.image];
                        jy[(0, m - 1)] = jk[0];
                        jy[(1, m - 1)] = jk[1];
                        cols.push(shared_index);
                    }
                    let jyt_w = jy.transpose() * w;
                    let hyy = &jyt_w * &jy;
                    let gy = &jyt_w * DVector::from_column_slice(&[r.x, r.y]);
                    let mut hyp = DMatrix::zeros(m, 3);
                    if free_point(p) {
                        let jp = DMatrix::from_column_slice(2, 3, lin.j_point.as_slice());
                        hyp = &jyt_w * &jp;
                        hpp += lin.j_point.transpose() * w * lin.j_point;
                        gp += lin.j_point.transpose() * w * r;
                    }
                    obs.push((cols, hyy, hyp, gy));
                }
                Some(PointBlock { hpp, gp, obs })
            })
            .collect();

        let mut hyy = DMatrix::<f64>::zeros(dim, dim);
        let mut gy = DVector::<f64>::zeros(dim);
        for b in blocks.iter().flatten() {
            for (cols, h, _, g) in &b.obs {
                for (a, &ca) in cols.iter().enumerate() {
                    gy[ca] += g[a];
                    for (bb, &cb) in cols.iter().enumerate() {
                        hyy[(ca, cb)] += h[(a, bb)];
                    }
                }
            }
        }
        // Priors on the motion and on the centres.
        for (i, im) in images.iter().enumerate() {
            let base = IMAGE_DOF * i;
            if config.rolling_shutter && shared.is_none() {
                let wd = 1.0 / config.displacement_sigma.powi(2);
                let ww = 1.0 / config.rotation_sigma.powi(2);
                for a in 0..3 {
                    hyy[(base + 6 + a, base + 6 + a)] += wd;
                    gy[base + 6 + a] += wd * im.displacement[a];
                    hyy[(base + 9 + a, base + 9 + a)] += ww;
                    gy[base + 9 + a] += ww * im.rotation_rate[a];
                }
            }
            if let Some(Some(prior)) = priors.map(|p| p.get(i).copied().flatten()) {
                let e = im.center - prior.center;
                for a in 0..3 {
                    let s = prior.std_dev[a];
                    if s > 0.0 && s.is_finite() {
                        hyy[(base + 3 + a, base + 3 + a)] += 1.0 / (s * s);
                        gy[base + 3 + a] += e[a] / (s * s);
                    }
                }
            }
        }
        // Held parameters: the motion in global-shutter mode.
        let mut held = vec![false; dim];
        if !config.rolling_shutter || shared.is_some() {
            for i in 0..n_images {
                for a in 6..12 {
                    held[IMAGE_DOF * i + a] = true;
                }
            }
        }
        let has_gauge =
            !fixed_points.is_empty() || priors.is_some_and(|p| p.iter().any(Option::is_some));
        if !has_gauge {
            // Hold the first image's pose (the scale stays damped only).
            held[..6].fill(true);
        }

        // --- Solve with damping, retrying on rejection -----------------------
        let mut accepted = false;
        while lambda < 1e12 {
            let mut s = hyy.clone();
            for d in 0..dim {
                s[(d, d)] += lambda * (hyy[(d, d)] + 1e-9);
            }
            let mut rhs = -gy.clone();
            // Schur complement of the free points.
            let mut hpp_inv: Vec<Option<Matrix3<f64>>> = vec![None; blocks.len()];
            for (p, b) in blocks.iter().enumerate() {
                let Some(b) = b else { continue };
                if !free_point(p) || b.obs.is_empty() {
                    continue;
                }
                let mut hpp = b.hpp;
                for d in 0..3 {
                    hpp[(d, d)] += lambda * (hpp[(d, d)] + 1e-9);
                }
                let Some(inv) = hpp.try_inverse() else {
                    continue;
                };
                hpp_inv[p] = Some(inv);
                let inv_d = DMatrix::from_column_slice(3, 3, inv.as_slice());
                let gp = DVector::from_column_slice(b.gp.as_slice());
                let tmp: Vec<DMatrix<f64>> =
                    b.obs.iter().map(|(_, _, hyp, _)| hyp * &inv_d).collect();
                for (oa, (cols_a, _, _, _)) in b.obs.iter().enumerate() {
                    let t = &tmp[oa];
                    let v = t * &gp;
                    for (a, &ca) in cols_a.iter().enumerate() {
                        rhs[ca] += v[a];
                    }
                    for (cols_b, _, hyp_b, _) in &b.obs {
                        let block = t * hyp_b.transpose();
                        for (a, &ca) in cols_a.iter().enumerate() {
                            for (bb, &cb) in cols_b.iter().enumerate() {
                                s[(ca, cb)] -= block[(a, bb)];
                            }
                        }
                    }
                }
            }
            for d in 0..dim {
                if held[d] {
                    for e in 0..dim {
                        s[(d, e)] = 0.0;
                        s[(e, d)] = 0.0;
                    }
                    s[(d, d)] = 1.0;
                    rhs[d] = 0.0;
                }
            }
            let Some(chol) = s.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let dy = chol.solve(&rhs);
            // Back-substitute the points.
            let mut new_points = points.to_vec();
            for (p, b) in blocks.iter().enumerate() {
                let (Some(b), Some(inv)) = (b, hpp_inv[p]) else {
                    continue;
                };
                let mut rhs_p = -b.gp;
                for (cols, _, hyp, _) in &b.obs {
                    let dyl = DVector::from_iterator(cols.len(), cols.iter().map(|&c| dy[c]));
                    let v = hyp.transpose() * dyl;
                    rhs_p -= Vector3::new(v[0], v[1], v[2]);
                }
                new_points[p] += inv * rhs_p;
            }
            let mut new_images = images.to_vec();
            for (i, im) in new_images.iter_mut().enumerate() {
                let d = dy.rows(IMAGE_DOF * i, IMAGE_DOF);
                let dtheta = Vector3::new(d[0], d[1], d[2]);
                im.rotation = UnitQuaternion::from_scaled_axis(dtheta) * im.rotation;
                im.center += Vector3::new(d[3], d[4], d[5]);
                im.displacement += Vector3::new(d[6], d[7], d[8]);
                im.rotation_rate += Vector3::new(d[9], d[10], d[11]);
            }
            let new_scale = readout_scale
                + if shared.is_some() {
                    dy[shared_index]
                } else {
                    0.0
                };
            if let Some(u) = shared {
                for (im, ui) in new_images.iter_mut().zip(u) {
                    im.displacement = ui * new_scale;
                }
            }
            let mut new_camera = camera.clone();
            for (k_i, &index) in config.refine_intrinsics.iter().enumerate() {
                new_camera.params[index] += dy[intr_base + k_i];
            }
            let new_cost = problem.cost(&new_camera, &new_images, &new_points);
            if new_cost.is_finite() && new_cost < cost {
                let rel = (cost - new_cost) / cost.max(1e-300);
                *camera = new_camera;
                images.clone_from_slice(&new_images);
                points.copy_from_slice(&new_points);
                cost = new_cost;
                readout_scale = new_scale;
                lambda = (lambda / 10.0).max(1e-12);
                accepted = true;
                if rel < config.cost_tolerance {
                    converged = true;
                }
                break;
            }
            lambda *= 10.0;
        }
        if !accepted || converged {
            break;
        }
    }
    Ok(RsReport {
        initial_cost,
        final_cost: cost,
        iterations,
        rms_px: rms_px(camera, images, points, observations),
        observations: observations.len(),
        readout_scale: shared.map(|_| readout_scale),
    })
}

fn rms_px(
    camera: &Camera,
    images: &[RsImage],
    points: &[Point3<f64>],
    observations: &[RsObservation],
) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for o in observations {
        if let Some(r) = residual(camera, &images[o.image], &points[o.point], &o.xy) {
            sum += r[0] * r[0] + r[1] * r[1];
            n += 1;
        }
    }
    if n > 0 {
        (sum / n as f64).sqrt()
    } else {
        f64::NAN
    }
}

/// Intersects one point from its observations `(image, pixel)` with the
/// rolling-shutter model: linear triangulation at each observation's
/// readout pose, then Gauss–Newton on the reprojection error. `None` with
/// fewer than two usable observations.
pub fn triangulate(
    camera: &Camera,
    images: &[RsImage],
    observations: &[(usize, Point2<f64>)],
) -> Option<Point3<f64>> {
    let mut rows: Vec<[f64; 4]> = Vec::new();
    let mut usable = Vec::new();
    for &(i, xy) in observations {
        let im = images.get(i)?;
        let ray = camera.unit_ray_from_pixel(&xy)?;
        let tau = readout_fraction(camera, &xy);
        let (r, c) = im.at(tau);
        // Rows of the cross product ray × (R (X − C)) = 0, two independent.
        let rm = r.to_rotation_matrix().into_inner();
        let t = -(rm * c.coords);
        let p = nalgebra::Matrix3x4::from_columns(&[
            rm.column(0).into_owned(),
            rm.column(1).into_owned(),
            rm.column(2).into_owned(),
            t,
        ]);
        let n = ray / ray.z.abs().max(1e-12);
        let r0 = p.row(0) * n.z - p.row(2) * n.x;
        let r1 = p.row(1) * n.z - p.row(2) * n.y;
        rows.push([r0[0], r0[1], r0[2], r0[3]]);
        rows.push([r1[0], r1[1], r1[2], r1[3]]);
        usable.push((i, xy));
    }
    if usable.len() < 2 {
        return None;
    }
    let a = DMatrix::from_fn(rows.len(), 4, |r, c| rows[r][c]);
    let svd = (a.transpose() * &a).symmetric_eigen();
    let (idx, _) = svd
        .eigenvalues
        .iter()
        .enumerate()
        .min_by(|x, y| x.1.total_cmp(y.1))?;
    let v = svd.eigenvectors.column(idx);
    if v[3].abs() < 1e-12 {
        return None;
    }
    let mut x = Point3::new(v[0] / v[3], v[1] / v[3], v[2] / v[3]);
    for _ in 0..10 {
        let mut h = Matrix3::zeros();
        let mut g = Vector3::zeros();
        for &(i, xy) in &usable {
            let lin = linearize(camera, &images[i], &x, &xy, &[])?;
            let r = nalgebra::Vector2::new(lin.r[0], lin.r[1]);
            h += lin.j_point.transpose() * lin.j_point;
            g += lin.j_point.transpose() * r;
        }
        let step = h.try_inverse()? * -g;
        x += step;
        if step.norm() < 1e-9 {
            break;
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Rotation3;

    fn nadir(center: Point3<f64>, yaw: f64) -> RsImage {
        let r_cw = Rotation3::from_euler_angles(std::f64::consts::PI, 0.0, yaw);
        RsImage {
            rotation: UnitQuaternion::from_rotation_matrix(&r_cw.inverse()),
            center,
            displacement: Vector3::zeros(),
            rotation_rate: Vector3::zeros(),
        }
    }

    #[test]
    fn jacobians_match_finite_differences() {
        let camera =
            Camera::pinhole_radial(1, 1200, 900, 1000.0, 1000.0, 600.0, 450.0, -0.05, 0.01);
        let mut im = nadir(Point3::new(1.0, 2.0, 80.0), 0.3);
        im.displacement = Vector3::new(0.3, -0.1, 0.05);
        im.rotation_rate = Vector3::new(0.01, -0.02, 0.005);
        let x = Point3::new(5.0, -3.0, 1.0);
        let xy = Point2::new(700.0, 300.0);
        let lin = linearize(&camera, &im, &x, &xy, &[0, 4]).unwrap();
        let eps = 1e-6;
        for k in 0..12 {
            let perturb = |s: f64| {
                let mut m = im.clone();
                let mut d = [0.0; 12];
                d[k] = s;
                m.rotation =
                    UnitQuaternion::from_scaled_axis(Vector3::new(d[0], d[1], d[2])) * m.rotation;
                m.center += Vector3::new(d[3], d[4], d[5]);
                m.displacement += Vector3::new(d[6], d[7], d[8]);
                m.rotation_rate += Vector3::new(d[9], d[10], d[11]);
                residual(&camera, &m, &x, &xy).unwrap()
            };
            let (p, m) = (perturb(eps), perturb(-eps));
            for a in 0..2 {
                let fd = (p[a] - m[a]) / (2.0 * eps);
                let an = lin.j_image[(a, k)];
                // ω uses the small-rotation Jacobian: within a few per cent.
                // (Mixing between the components is second order in τω: up to
                // ~1 px/rad on entries of ~170 px/rad here.)
                let tol = if k >= 9 {
                    1.0
                } else {
                    1e-4 * fd.abs().max(1.0)
                };
                assert!(
                    (fd - an).abs() < tol,
                    "param {k} row {a}: fd {fd} analytic {an}"
                );
            }
        }
        for k in 0..3 {
            let mut xp = x;
            xp[k] += eps;
            let mut xm = x;
            xm[k] -= eps;
            let p = residual(&camera, &im, &xp, &xy).unwrap();
            let m = residual(&camera, &im, &xm, &xy).unwrap();
            for a in 0..2 {
                let fd = (p[a] - m[a]) / (2.0 * eps);
                assert!((fd - lin.j_point[(a, k)]).abs() < 1e-4 * fd.abs().max(1.0));
            }
        }
    }

    struct Block {
        camera: Camera,
        truth: Vec<RsImage>,
        points: Vec<Point3<f64>>,
        obs: Vec<RsObservation>,
        control: BTreeSet<usize>,
        check: Vec<usize>,
    }

    /// A serpentine block of 4 strips × 10 images at 60 m, flown at
    /// 8 m/s with a 40 ms readout (0.32 m per image, reversing each strip),
    /// over gently rolling ground; 9 control points, every 7th tie point a
    /// check point. Observations are generated with the exact readout time
    /// of each row (fixed-point iteration), plus `noise` px of
    /// deterministic noise.
    fn block(noise: f64, rotation: bool) -> Block {
        let camera = Camera::pinhole(1, 1500, 1000, 1200.0, 1200.0, 750.0, 500.0);
        let mut truth = Vec::new();
        for s in 0..4 {
            for i in 0..10 {
                let dir = if s % 2 == 0 { 1.0 } else { -1.0 };
                let x = if dir > 0.0 {
                    12.0 * i as f64
                } else {
                    12.0 * (9 - i) as f64
                };
                let mut im = nadir(
                    Point3::new(x, 25.0 * s as f64, 60.0),
                    if dir > 0.0 { 0.0 } else { std::f64::consts::PI },
                );
                im.displacement = Vector3::new(0.32 * dir, 0.0, 0.0);
                if rotation {
                    im.rotation_rate = Vector3::new(0.004 * (i as f64 - 4.5) / 4.5, 0.003, -0.002);
                }
                truth.push(im);
            }
        }
        let ground = |x: f64, y: f64| 2.0 * (x / 30.0).sin() + 1.5 * (y / 25.0).cos();
        let mut points = Vec::new();
        let mut obs = Vec::new();
        let mut seed = 12345u64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for a in 0..36 {
            for b in 0..30 {
                let x = -15.0 + 4.3 * a as f64;
                let y = -15.0 + 3.6 * b as f64;
                let p = Point3::new(x, y, ground(x, y));
                let pi = points.len();
                let mut seen = Vec::new();
                for (ii, im) in truth.iter().enumerate() {
                    // Solve v = proj_y(τ(v)) by fixed-point iteration.
                    let mut v = 500.0;
                    let mut px = None;
                    for _ in 0..20 {
                        let tau = (v - 500.0) / 1000.0;
                        let pc = im.transform(&p, tau);
                        px = camera.project(&pc).filter(|_| pc.z > 0.0);
                        match px {
                            Some(q) => v = q.y,
                            None => break,
                        }
                    }
                    if let Some(q) = px {
                        if (0.0..1500.0).contains(&q.x) && (0.0..1000.0).contains(&q.y) {
                            seen.push((ii, Point2::new(q.x + noise * rnd(), q.y + noise * rnd())));
                        }
                    }
                }
                if seen.len() >= 2 {
                    points.push(p);
                    for (ii, xy) in seen {
                        obs.push(RsObservation {
                            image: ii,
                            point: pi,
                            xy,
                        });
                    }
                }
            }
        }
        let n = points.len();
        let control: BTreeSet<usize> = [
            0,
            n / 8,
            n / 4,
            3 * n / 8,
            n / 2,
            5 * n / 8,
            3 * n / 4,
            7 * n / 8,
            n - 1,
        ]
        .into_iter()
        .collect();
        let check = (3..n).step_by(7).filter(|i| !control.contains(i)).collect();
        Block {
            camera,
            truth,
            points,
            obs,
            control,
            check,
        }
    }

    fn run(b: &Block, rolling: bool) -> (f64, f64, Vec<RsImage>) {
        run_with(b, rolling, None)
    }

    fn run_with(
        b: &Block,
        rolling: bool,
        shared: Option<Vec<Vector3<f64>>>,
    ) -> (f64, f64, Vec<RsImage>) {
        // Start: true poses perturbed, no motion, points perturbed.
        let mut images: Vec<RsImage> = b
            .truth
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mut im = t.clone();
                im.displacement = Vector3::zeros();
                im.rotation_rate = Vector3::zeros();
                im.center += Vector3::new(0.3 * ((i % 3) as f64 - 1.0), 0.2, -0.25);
                im
            })
            .collect();
        let mut points: Vec<Point3<f64>> = b
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if b.control.contains(&i) {
                    *p
                } else {
                    p + Vector3::new(0.1, -0.1, 0.2)
                }
            })
            .collect();
        let check: BTreeSet<usize> = b.check.iter().copied().collect();
        let obs: Vec<RsObservation> = b
            .obs
            .iter()
            .filter(|o| !check.contains(&o.point))
            .copied()
            .collect();
        let mut camera = b.camera.clone();
        let config = RsConfig {
            rolling_shutter: rolling,
            shared_directions: shared,
            ..RsConfig::default()
        };
        let report = adjust(
            &mut camera,
            &mut images,
            &mut points,
            &obs,
            &b.control,
            None,
            &config,
        )
        .unwrap();
        // Check points: triangulated from the solved images.
        let mut sum = 0.0;
        let mut n = 0;
        for &c in &b.check {
            let marks: Vec<(usize, Point2<f64>)> = b
                .obs
                .iter()
                .filter(|o| o.point == c)
                .map(|o| (o.image, o.xy))
                .collect();
            if let Some(x) = triangulate(&camera, &images, &marks) {
                sum += (x - b.points[c]).norm_squared();
                n += 1;
            }
        }
        ((sum / n as f64).sqrt(), report.rms_px, images)
    }

    #[test]
    fn rolling_shutter_model_removes_the_systematic_error() {
        let b = block(0.3, true);
        let (gs_check, gs_rms, _) = run(&b, false);
        let (rs_check, rs_rms, images) = run(&b, true);
        eprintln!("GS check {gs_check} rms {gs_rms}; RS check {rs_check} rms {rs_rms}");
        // Noise alone is 0.12 px RMS. A global-shutter model absorbs most of
        // the shear into a yaw, but not all of it, and the rest bends the block.
        assert!(gs_rms > 2.0 * rs_rms, "reprojection {gs_rms} vs {rs_rms}");
        assert!(rs_rms < 0.15, "rolling shutter reprojection {rs_rms}");
        assert!(rs_check < 0.03, "rolling-shutter check RMSE {rs_check}");
        assert!(gs_check > 4.0 * rs_check, "{gs_check} vs {rs_check}");
        // Displacement and rotation rate are nearly interchangeable over
        // flat ground (both shift the image along the rows); what must be
        // recovered is the image motion during readout: the shift of the
        // ground point under the camera from the first row to the last.
        let motion = |im: &RsImage| {
            let g = Point3::new(im.center.x, im.center.y, 0.0);
            let a = b.camera.project(&im.transform(&g, -0.5)).unwrap();
            let z = b.camera.project(&im.transform(&g, 0.5)).unwrap();
            z - a
        };
        for (im, t) in images.iter().zip(&b.truth) {
            let (e, tr) = (motion(im), motion(t));
            assert!((e - tr).norm() < 0.5, "readout motion {e:?} vs {tr:?}");
        }
    }

    #[test]
    fn static_images_stay_static() {
        // A global-shutter block: the estimated motion stays near zero.
        let mut b = block(0.3, true);
        for im in &mut b.truth {
            im.displacement = Vector3::zeros();
            im.rotation_rate = Vector3::zeros();
        }
        let b2 = {
            // Regenerate observations with the static truth.
            let mut fresh = block(0.3, true);
            fresh.truth = b.truth.clone();
            let mut obs = Vec::new();
            for o in &b.obs {
                let p = b.points[o.point];
                let pc = b.truth[o.image].transform(&p, 0.0);
                if let Some(q) = b.camera.project(&pc) {
                    obs.push(RsObservation {
                        image: o.image,
                        point: o.point,
                        xy: q,
                    });
                }
            }
            fresh.obs = obs;
            fresh
        };
        let (gs_check, _, _) = run(&b2, false);
        let (rs_check, _, images) = run(&b2, true);
        assert!(
            rs_check < gs_check * 1.5 + 0.002,
            "{rs_check} vs {gs_check}"
        );
        for im in &images {
            assert!(im.displacement.norm() < 0.05, "{:?}", im.displacement);
        }
    }

    #[test]
    fn shared_readout_recovers_the_scale() {
        let b = block(0.3, false);
        // The spacing to the neighbouring images in the strip: 12 m along
        // the flight direction, so k = 0.32 / 12.
        let u: Vec<Vector3<f64>> = (0..b.truth.len())
            .map(|i| {
                let dir = if (i / 10) % 2 == 0 { 1.0 } else { -1.0 };
                Vector3::new(12.0 * dir, 0.0, 0.0)
            })
            .collect();
        let (gs_check, _, _) = run(&b, false);
        let (rs_check, rs_rms, images) = run_with(&b, true, Some(u));
        assert!(rs_rms < 0.15, "{rs_rms}");
        assert!(
            rs_check < 0.02 && gs_check > 3.0 * rs_check,
            "{rs_check} vs {gs_check}"
        );
        let k = images[0].displacement.x / 12.0;
        assert!((k - 0.32 / 12.0).abs() < 0.03 * 0.32 / 12.0, "k {k}");
    }
}
