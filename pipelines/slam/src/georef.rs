//! Georeferencing a reconstruction with ground control points (GCPs).
//!
//! The surveying workflow of photogrammetry suites: a finished SfM model
//! (in an arbitrary frame, or GPS-referenced with a receiver's bias), a set
//! of surveyed points with their marks in the images, and the result is a
//! model in the survey's frame whose accuracy is measured on held-out
//! check points.
//!
//! [`georeference`] runs three steps:
//!
//! 1. **Triangulate** every GCP from its marks with the model's poses
//!    (linear N-view triangulation, then Gauss-Newton on the reprojection
//!    error). Marks that disagree with the rest by more than
//!    [`GeorefConfig::max_mark_error_px`] are dropped.
//! 2. **Align** the model to the control points with a robust similarity
//!    (the deterministic RANSAC of
//!    [`crate::incremental_sfm::estimate_robust_similarity`], inlier
//!    threshold [`GeorefConfig::alignment_max_error`]). This removes the
//!    model's frame, scale and any GPS bias.
//! 3. **Bundle-adjust** (unless [`GeorefConfig::bundle_adjust`] is off):
//!    every pose and tie point free, the inlier control points added as
//!    landmarks **held at their surveyed coordinates** with their marks as
//!    ordinary reprojection observations. The control points fix the gauge
//!    (no pose is held), so they can also correct the model's bending,
//!    which no similarity can. Optional camera-centre priors (GNSS) enter
//!    as the usual covariance-weighted position factor.
//!
//! Check points never enter steps 2 and 3; they are triangulated from the
//! final poses and compared with their survey ([`GeorefReport::check`]).
//!
//! Control points are hard constraints: their survey accuracy (millimetres
//! for RTK or a total station) is taken as exact. A soft prior with each
//! point's σ is a possible extension.
//!
//! Internally everything is shifted to the control points' centroid so that
//! projected coordinates (hundreds of kilometres) do not cost the BA its
//! precision; inputs and outputs are in the caller's frame.

use std::collections::BTreeSet;

use nalgebra::{Matrix3, Matrix3x4, Matrix4, Point2, Point3, Vector3};
use visloc_core::geometry::Pose;
use visloc_core::types::Camera;

use crate::bundle::{
    BaConfig, BaError, BaObservation, BundleAdjustment, PositionPrior, PositionPriorObservation,
};
use crate::incremental_sfm::{estimate_robust_similarity, ImagePositionPrior, PriorSimilarity};
use crate::RobustKernel;

/// One image observation of a GCP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GcpObservation {
    /// Index into the reconstruction's `poses`.
    pub image: usize,
    /// Pixel position in the model's camera.
    pub xy: Point2<f64>,
}

/// A surveyed point with its image marks.
#[derive(Debug, Clone, PartialEq)]
pub struct GeorefGcp {
    pub id: String,
    /// Surveyed position in the target frame.
    pub survey: Point3<f64>,
    /// Control point (constrains the model) or check point (held out).
    pub control: bool,
    pub marks: Vec<GcpObservation>,
}

/// One tie-point observation of the reconstruction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TieObservation {
    pub image: usize,
    /// Index into the reconstruction's `points`.
    pub point: usize,
    pub xy: Point2<f64>,
}

/// Options of [`georeference`].
#[derive(Debug, Clone, PartialEq)]
pub struct GeorefConfig {
    /// Inlier threshold of the robust similarity, in target units (metres).
    /// A control point farther than this from its survey after the fit is
    /// reported as an outlier and left out of the BA.
    pub alignment_max_error: f64,
    pub ransac_iterations: usize,
    /// A mark whose reprojection error exceeds this after triangulation is
    /// dropped (the point is then retriangulated without it).
    pub max_mark_error_px: f64,
    /// Run step 3. Off: the result is the similarity alone.
    pub bundle_adjust: bool,
    /// The BA's options (`refine_intrinsics` and friends included).
    pub ba_config: BaConfig,
    /// Optional camera-centre priors in the target frame, indexed like
    /// `poses` (e.g. RTK / PPK camera positions), added to the BA.
    pub camera_priors: Option<Vec<Option<ImagePositionPrior>>>,
}

impl Default for GeorefConfig {
    fn default() -> Self {
        Self {
            alignment_max_error: 1.0,
            ransac_iterations: 2000,
            max_mark_error_px: 4.0,
            bundle_adjust: true,
            ba_config: BaConfig {
                max_iterations: 50,
                robust_kernel: RobustKernel::Huber { delta: 3.0 },
                ..BaConfig::default()
            },
            camera_priors: None,
        }
    }
}

/// Where a GCP lands in a model, against its survey.
#[derive(Debug, Clone, PartialEq)]
pub struct GcpResidual {
    pub id: String,
    pub control: bool,
    /// The point was a control point and an inlier of the alignment (so it
    /// constrained the BA).
    pub used: bool,
    /// Marks on registered images / marks kept after the consistency check.
    pub num_marks: usize,
    pub num_marks_used: usize,
    /// Triangulated position (target frame), `None` with fewer than two
    /// usable marks.
    pub estimated: Option<Point3<f64>>,
    /// `estimated - survey`.
    pub error: Option<Vector3<f64>>,
    /// RMS reprojection error of the kept marks at `estimated`, pixels.
    pub reprojection_rms_px: Option<f64>,
}

/// Root-mean-square errors over a set of GCPs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GcpErrorStats {
    pub count: usize,
    pub rmse_x: f64,
    pub rmse_y: f64,
    pub rmse_z: f64,
    /// Horizontal (XY) RMSE.
    pub rmse_horizontal: f64,
    pub rmse_3d: f64,
    pub mean: Vector3<f64>,
    pub max_3d: f64,
}

impl GcpErrorStats {
    pub fn of<'a>(residuals: impl IntoIterator<Item = &'a GcpResidual>) -> Self {
        let errors: Vec<Vector3<f64>> = residuals.into_iter().filter_map(|r| r.error).collect();
        if errors.is_empty() {
            return Self::default();
        }
        let n = errors.len() as f64;
        let ms = |f: &dyn Fn(&Vector3<f64>) -> f64| errors.iter().map(f).sum::<f64>() / n;
        let mx = ms(&|e| e.x * e.x);
        let my = ms(&|e| e.y * e.y);
        let mz = ms(&|e| e.z * e.z);
        Self {
            count: errors.len(),
            rmse_x: mx.sqrt(),
            rmse_y: my.sqrt(),
            rmse_z: mz.sqrt(),
            rmse_horizontal: (mx + my).sqrt(),
            rmse_3d: (mx + my + mz).sqrt(),
            mean: errors.iter().sum::<Vector3<f64>>() / n,
            max_3d: errors.iter().map(|e| e.norm()).fold(0.0, f64::max),
        }
    }
}

/// Outcome of [`georeference`].
#[derive(Debug, Clone, PartialEq)]
pub struct GeorefReport {
    /// Input model frame → target frame.
    pub similarity: PriorSimilarity,
    /// Control points triangulated in the input model.
    pub num_control_candidates: usize,
    /// Ids of the control points that were inliers of the alignment.
    pub alignment_inliers: Vec<String>,
    /// RMS control-point distance over the inliers after the similarity.
    pub alignment_rmse: f64,
    /// Every GCP after the similarity alone (before the BA).
    pub after_alignment: Vec<GcpResidual>,
    /// Every GCP in the final model (equal to `after_alignment` without BA).
    pub residuals: Vec<GcpResidual>,
    /// The BA ran.
    pub bundle_adjusted: bool,
    pub ba_initial_cost: f64,
    pub ba_final_cost: f64,
    pub ba_iterations: usize,
    /// Camera after the BA (changed only with `refine_intrinsics`).
    pub camera: Camera,
}

impl GeorefReport {
    pub fn control(&self) -> GcpErrorStats {
        GcpErrorStats::of(self.residuals.iter().filter(|r| r.control))
    }

    pub fn check(&self) -> GcpErrorStats {
        GcpErrorStats::of(self.residuals.iter().filter(|r| !r.control))
    }

    pub fn check_after_alignment(&self) -> GcpErrorStats {
        GcpErrorStats::of(self.after_alignment.iter().filter(|r| !r.control))
    }
}

#[derive(Debug)]
pub enum GeorefError {
    /// Fewer than three control points could be triangulated.
    TooFewControlPoints {
        triangulated: usize,
    },
    /// No similarity has three control-point inliers.
    AlignmentFailed,
    Ba(BaError),
}

impl std::fmt::Display for GeorefError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooFewControlPoints { triangulated } => write!(
                f,
                "only {triangulated} control points have two or more usable marks (need 3)"
            ),
            Self::AlignmentFailed => write!(
                f,
                "no similarity puts three control points within the alignment threshold"
            ),
            Self::Ba(error) => write!(f, "bundle adjustment failed: {error:?}"),
        }
    }
}

impl std::error::Error for GeorefError {}

/// Linear (DLT) triangulation from two or more views.
fn triangulate_linear(
    camera: &Camera,
    poses: &[Option<Pose>],
    marks: &[GcpObservation],
) -> Option<Point3<f64>> {
    // Solve around the first camera centre: in a projected frame the raw
    // coordinates (10^6 m) would swamp the normal matrix's precision.
    let origin = poses
        .get(marks.first()?.image)?
        .as_ref()?
        .camera_center_world()
        .coords;
    let mut a = Matrix4::<f64>::zeros();
    let mut rows = 0usize;
    for mark in marks {
        let pose = poses.get(mark.image)?.as_ref()?;
        let ray = camera.unit_ray_from_pixel(&mark.xy)?;
        let r = pose.world_to_camera.rotation.to_rotation_matrix();
        let t = pose.world_to_camera.translation + r * origin;
        let mut p = Matrix3x4::<f64>::zeros();
        p.fixed_view_mut::<3, 3>(0, 0).copy_from(r.matrix());
        p.fixed_view_mut::<3, 1>(0, 3).copy_from(&t);
        // ray × (P X) = 0: two independent rows per view, accumulated as
        // a normal matrix (A^T A) so any number of views fits in 4×4.
        let skew = Matrix3::new(
            0.0, -ray.z, ray.y, //
            ray.z, 0.0, -ray.x, //
            -ray.y, ray.x, 0.0,
        );
        let m = skew * p;
        a += m.transpose() * m;
        rows += 1;
    }
    if rows < 2 {
        return None;
    }
    let eig = a.symmetric_eigen();
    let (min_index, _) = eig
        .eigenvalues
        .iter()
        .enumerate()
        .min_by(|x, y| x.1.total_cmp(y.1))?;
    let h = eig.eigenvectors.column(min_index);
    (h[3].abs() > 1e-12).then(|| Point3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3]) + origin)
}

/// Reprojection residual of one mark, `None` behind the camera.
fn mark_residual(
    camera: &Camera,
    pose: &Pose,
    point: &Point3<f64>,
    mark: &GcpObservation,
) -> Option<f64> {
    let pc = pose.transform_world_point(point);
    if pc.z <= 0.0 && !camera.sees_behind() {
        return None;
    }
    let projected = camera.project(&pc)?;
    Some(camera.pixel_residual(&projected, &mark.xy).norm())
}

/// Gauss-Newton refinement of a triangulated point on its marks'
/// reprojection error.
fn refine_point(
    camera: &Camera,
    poses: &[Option<Pose>],
    marks: &[GcpObservation],
    mut point: Point3<f64>,
) -> Point3<f64> {
    for _ in 0..10 {
        let mut h = Matrix3::<f64>::zeros();
        let mut g = Vector3::<f64>::zeros();
        for mark in marks {
            let Some(pose) = poses[mark.image].as_ref() else {
                continue;
            };
            let pc = pose.transform_world_point(&point);
            let Some((projected, jac)) = camera.project_with_point_jacobian(&pc) else {
                continue;
            };
            let r = camera.pixel_residual(&projected, &mark.xy);
            let j = jac * pose.world_to_camera.rotation.to_rotation_matrix().matrix();
            h += j.transpose() * j;
            g += j.transpose() * r;
        }
        let Some(step) = h.try_inverse().map(|inv| inv * g) else {
            break;
        };
        point -= step;
        if step.norm() < 1e-9 * (1.0 + point.coords.norm()) {
            break;
        }
    }
    point
}

struct Triangulated {
    point: Point3<f64>,
    kept: Vec<GcpObservation>,
    rms_px: f64,
}

/// Triangulate a GCP, dropping marks inconsistent with the rest (greedily,
/// worst first) until all are within `max_error_px`.
fn triangulate_gcp(
    camera: &Camera,
    poses: &[Option<Pose>],
    marks: &[GcpObservation],
    max_error_px: f64,
) -> Option<Triangulated> {
    let mut kept: Vec<GcpObservation> = marks
        .iter()
        .copied()
        .filter(|m| poses.get(m.image).is_some_and(Option::is_some))
        .collect();
    loop {
        if kept.len() < 2 {
            return None;
        }
        let linear = triangulate_linear(camera, poses, &kept)?;
        let point = refine_point(camera, poses, &kept, linear);
        let errors: Vec<Option<f64>> = kept
            .iter()
            .map(|m| mark_residual(camera, poses[m.image].as_ref()?, &point, m))
            .collect();
        let (worst, worst_error) = errors
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.unwrap_or(f64::INFINITY)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        if worst_error <= max_error_px {
            let rms_px = (errors.iter().map(|e| e.unwrap_or(0.0).powi(2)).sum::<f64>()
                / errors.len() as f64)
                .sqrt();
            return Some(Triangulated {
                point,
                kept,
                rms_px,
            });
        }
        kept.remove(worst);
    }
}

fn residuals(
    camera: &Camera,
    poses: &[Option<Pose>],
    gcps: &[GeorefGcp],
    used: &BTreeSet<usize>,
    max_error_px: f64,
    offset: &Vector3<f64>,
) -> Vec<GcpResidual> {
    gcps.iter()
        .enumerate()
        .map(|(index, gcp)| {
            let num_marks = gcp
                .marks
                .iter()
                .filter(|m| poses.get(m.image).is_some_and(Option::is_some))
                .count();
            let tri = triangulate_gcp(camera, poses, &gcp.marks, max_error_px);
            let estimated = tri.as_ref().map(|t| t.point + offset);
            GcpResidual {
                id: gcp.id.clone(),
                control: gcp.control,
                used: used.contains(&index),
                num_marks,
                num_marks_used: tri.as_ref().map_or(0, |t| t.kept.len()),
                estimated,
                error: estimated.map(|e| e - gcp.survey),
                reprojection_rms_px: tri.as_ref().map(|t| t.rms_px),
            }
        })
        .collect()
}

fn shift_pose(pose: &Pose, offset: &Vector3<f64>) -> Pose {
    // X_local = X - offset:  R X + t = R X_local + (t + R offset).
    let rotation = pose.world_to_camera.rotation;
    Pose::from_world_to_camera(
        rotation,
        pose.world_to_camera.translation + rotation * offset,
    )
}

/// Georeference a reconstruction in place with ground control points (see
/// the module docs). `poses` and `points` are rewritten in the target frame;
/// `camera` is updated when the BA refines intrinsics.
pub fn georeference(
    camera: &mut Camera,
    poses: &mut [Option<Pose>],
    points: &mut [Point3<f64>],
    ties: &[TieObservation],
    gcps: &[GeorefGcp],
    config: &GeorefConfig,
) -> Result<GeorefReport, GeorefError> {
    // 1. Triangulate the control points in the input frame.
    let mut control_index = Vec::new();
    let mut source = Vec::new();
    let mut survey = Vec::new();
    for (index, gcp) in gcps.iter().enumerate().filter(|(_, g)| g.control) {
        if let Some(t) = triangulate_gcp(camera, poses, &gcp.marks, config.max_mark_error_px) {
            control_index.push(index);
            source.push(t.point);
            survey.push(gcp.survey);
        }
    }
    if control_index.len() < 3 {
        return Err(GeorefError::TooFewControlPoints {
            triangulated: control_index.len(),
        });
    }

    // Work around the control centroid.
    let offset = survey.iter().map(|p| p.coords).sum::<Vector3<f64>>() / survey.len() as f64;
    let local_survey: Vec<Point3<f64>> = survey.iter().map(|p| p - offset).collect();

    // 2. Robust similarity onto the (shifted) survey.
    let robust = estimate_robust_similarity(
        &source,
        &local_survey,
        config.alignment_max_error,
        config.ransac_iterations,
    )
    .ok_or(GeorefError::AlignmentFailed)?;
    let sim = robust.similarity.clone();
    for pose in poses.iter_mut().flatten() {
        *pose = sim.transform_pose(pose);
    }
    for point in points.iter_mut() {
        *point = sim.transform_point(point);
    }
    let used: BTreeSet<usize> = robust.inliers.iter().map(|&k| control_index[k]).collect();
    let after_alignment = residuals(
        camera,
        poses,
        gcps,
        &used,
        config.max_mark_error_px,
        &offset,
    );

    // 3. Bundle adjustment with the control points held at their survey.
    let mut ba_initial_cost = 0.0;
    let mut ba_final_cost = 0.0;
    let mut ba_iterations = 0;
    if config.bundle_adjust {
        let mut ba = BundleAdjustment::new(camera.clone());
        for (image, pose) in poses.iter().enumerate() {
            if let Some(pose) = pose {
                ba.add_pose(image as u64, pose.clone());
            }
        }
        let mut observed = vec![0usize; points.len()];
        for tie in ties {
            if poses.get(tie.image).is_some_and(Option::is_some) && tie.point < points.len() {
                observed[tie.point] += 1;
            }
        }
        for (index, point) in points.iter().enumerate() {
            if observed[index] >= 2 {
                ba.add_landmark(index as u64, *point);
            }
        }
        for tie in ties {
            if tie.point < points.len()
                && observed[tie.point] >= 2
                && poses.get(tie.image).is_some_and(Option::is_some)
            {
                ba.add_observation(BaObservation {
                    keyframe_id: tie.image as u64,
                    landmark_id: tie.point as u64,
                    xy: tie.xy,
                });
            }
        }
        let gcp_base = points.len() as u64;
        for &index in &used {
            let gcp = &gcps[index];
            let Some(tri) = triangulate_gcp(camera, poses, &gcp.marks, config.max_mark_error_px)
            else {
                continue;
            };
            let id = gcp_base + index as u64;
            ba.add_landmark(id, gcp.survey - offset);
            ba.fix_landmark(id);
            for mark in &tri.kept {
                ba.add_observation(BaObservation {
                    keyframe_id: mark.image as u64,
                    landmark_id: id,
                    xy: mark.xy,
                });
            }
        }
        if let Some(priors) = config.camera_priors.as_ref() {
            let mut factor = PositionPrior::new();
            for (image, prior) in priors.iter().enumerate() {
                let (Some(prior), Some(Some(_))) = (prior, poses.get(image)) else {
                    continue;
                };
                let weights = prior.std_dev.map(|s| {
                    if s.is_finite() && s > 0.0 {
                        1.0 / (s * s)
                    } else {
                        0.0
                    }
                });
                factor.push(PositionPriorObservation {
                    keyframe_id: image as u64,
                    camera_center_world: prior.position - offset,
                    axis_weights: weights,
                });
            }
            if !factor.observations.is_empty() {
                ba.set_position_prior(factor);
            }
        }
        let result = ba.optimize(&config.ba_config).map_err(GeorefError::Ba)?;
        ba_initial_cost = result.initial_cost;
        ba_final_cost = result.final_cost;
        ba_iterations = result.iterations.len();
        for (image, pose) in poses.iter_mut().enumerate() {
            if let (Some(pose), Some(refined)) = (pose.as_mut(), ba.poses.get(&(image as u64))) {
                *pose = refined.clone();
            }
        }
        for (index, point) in points.iter_mut().enumerate() {
            if let Some(refined) = ba.landmarks.get(&(index as u64)) {
                *point = *refined;
            }
        }
        *camera = ba.camera.clone();
    }

    let final_residuals = if config.bundle_adjust {
        residuals(
            camera,
            poses,
            gcps,
            &used,
            config.max_mark_error_px,
            &offset,
        )
    } else {
        after_alignment.clone()
    };

    // Back from the local frame.
    for pose in poses.iter_mut().flatten() {
        *pose = shift_pose(pose, &-offset);
    }
    for point in points.iter_mut() {
        *point += offset;
    }
    let similarity = PriorSimilarity {
        scale: sim.scale,
        rotation: sim.rotation,
        translation: sim.translation + offset,
    };
    Ok(GeorefReport {
        similarity,
        num_control_candidates: control_index.len(),
        alignment_inliers: robust
            .inliers
            .iter()
            .map(|&k| gcps[control_index[k]].id.clone())
            .collect(),
        alignment_rmse: robust.inlier_rmse,
        after_alignment,
        residuals: final_residuals,
        bundle_adjusted: config.bundle_adjust,
        ba_initial_cost,
        ba_final_cost,
        ba_iterations,
        camera: camera.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Rotation3, UnitQuaternion};

    fn look_down_pose(center: Point3<f64>, yaw: f64) -> Pose {
        // Camera z (forward) = world -Z, nadir view.
        let r_cw = Rotation3::from_euler_angles(std::f64::consts::PI, 0.0, yaw);
        let r_wc = r_cw.inverse();
        let q = UnitQuaternion::from_rotation_matrix(&r_wc);
        Pose::from_world_to_camera(q, -(q * center.coords))
    }

    struct Scene {
        camera: Camera,
        poses: Vec<Option<Pose>>,
        points: Vec<Point3<f64>>,
        ties: Vec<TieObservation>,
        gcps: Vec<GeorefGcp>,
    }

    /// A 4×4 nadir block at 60 m over a gently curved surface, with a grid of
    /// tie points and 9 GCPs in a projected frame far from the origin.
    fn scene() -> Scene {
        let camera = Camera::pinhole(1, 1000, 800, 900.0, 900.0, 500.0, 400.0);
        let origin = Vector3::new(500_000.0, 4_000_000.0, 100.0);
        let ground = |x: f64, y: f64| origin.z + 0.002 * (x * x + y * y).sqrt() * 5.0;
        let mut poses = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                let c = Point3::new(
                    origin.x + 25.0 * i as f64,
                    origin.y + 20.0 * j as f64,
                    origin.z + 60.0,
                );
                poses.push(Some(look_down_pose(c, 0.1 * (i + j) as f64)));
            }
        }
        let project_all = |p: &Point3<f64>, poses: &[Option<Pose>]| -> Vec<(usize, Point2<f64>)> {
            poses
                .iter()
                .enumerate()
                .filter_map(|(k, pose)| {
                    let pc = pose.as_ref()?.transform_world_point(p);
                    let px = camera.project(&pc)?;
                    (pc.z > 0.0 && (0.0..1000.0).contains(&px.x) && (0.0..800.0).contains(&px.y))
                        .then_some((k, px))
                })
                .collect()
        };
        let mut points = Vec::new();
        let mut ties = Vec::new();
        for a in -4..20 {
            for b in -4..18 {
                let x = 4.0 * a as f64;
                let y = 4.0 * b as f64;
                let p = Point3::new(origin.x + x, origin.y + y, ground(x, y));
                let obs = project_all(&p, &poses);
                if obs.len() < 2 {
                    continue;
                }
                let index = points.len();
                points.push(p);
                for (image, xy) in obs {
                    ties.push(TieObservation {
                        image,
                        point: index,
                        xy,
                    });
                }
            }
        }
        let mut gcps = Vec::new();
        for (k, (x, y)) in [
            (0.0, 0.0),
            (75.0, 0.0),
            (0.0, 60.0),
            (75.0, 60.0),
            (37.0, 30.0),
            (20.0, 45.0),
            (55.0, 15.0),
            (10.0, 20.0),
            (65.0, 50.0),
        ]
        .iter()
        .enumerate()
        {
            let p = Point3::new(origin.x + x, origin.y + y, ground(*x, *y) + 0.05);
            let marks = project_all(&p, &poses)
                .into_iter()
                .map(|(image, xy)| GcpObservation { image, xy })
                .collect();
            gcps.push(GeorefGcp {
                id: format!("g{k}"),
                survey: p,
                control: k < 5,
                marks,
            });
        }
        Scene {
            camera,
            poses,
            points,
            ties,
            gcps,
        }
    }

    /// Move a model by a similarity (into an arbitrary frame).
    fn distort(scene: &mut Scene, sim: &PriorSimilarity) {
        for pose in scene.poses.iter_mut().flatten() {
            *pose = sim.transform_pose(pose);
        }
        for p in &mut scene.points {
            *p = sim.transform_point(p);
        }
    }

    fn arbitrary_frame() -> PriorSimilarity {
        PriorSimilarity {
            scale: 0.013,
            rotation: Rotation3::from_euler_angles(0.3, -0.2, 1.1),
            translation: Vector3::new(-6_500.0, 52_000.0, 1_000.0),
        }
    }

    #[test]
    fn triangulates_exact_marks() {
        let s = scene();
        for gcp in &s.gcps {
            let t = triangulate_gcp(&s.camera, &s.poses, &gcp.marks, 1.0).unwrap();
            assert!((t.point - gcp.survey).norm() < 1e-6, "{}", gcp.id);
            assert!(t.rms_px < 1e-6);
        }
    }

    #[test]
    fn drops_an_inconsistent_mark() {
        let s = scene();
        let mut marks = s.gcps[4].marks.clone();
        assert!(marks.len() >= 4);
        marks[1].xy.x += 40.0;
        let t = triangulate_gcp(&s.camera, &s.poses, &marks, 2.0).unwrap();
        assert_eq!(t.kept.len(), marks.len() - 1);
        assert!((t.point - s.gcps[4].survey).norm() < 1e-6);
    }

    #[test]
    fn recovers_the_survey_frame_by_similarity() {
        let mut s = scene();
        let truth_poses = s.poses.clone();
        distort(&mut s, &arbitrary_frame());
        let config = GeorefConfig {
            bundle_adjust: false,
            ..GeorefConfig::default()
        };
        let report = georeference(
            &mut s.camera,
            &mut s.poses,
            &mut s.points,
            &s.ties,
            &s.gcps,
            &config,
        )
        .unwrap();
        assert_eq!(report.alignment_inliers.len(), 5);
        assert!(report.check().count == 4);
        assert!(report.check().rmse_3d < 1e-6, "{:?}", report.check());
        for (a, b) in s.poses.iter().zip(&truth_poses) {
            let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
            assert!((a.camera_center_world() - b.camera_center_world()).norm() < 1e-6);
        }
    }

    #[test]
    fn bundle_adjustment_removes_bending_that_a_similarity_cannot() {
        let mut s = scene();
        // Bend the model: a quadratic sag in Z across X (a "bowl" typical of
        // nadir blocks with a slightly wrong radial distortion).
        let cx = 500_000.0 + 37.5;
        let bend = |p: &Point3<f64>| Point3::new(p.x, p.y, p.z + 0.0008 * (p.x - cx).powi(2));
        for pose in s.poses.iter_mut().flatten() {
            let c = bend(&pose.camera_center_world());
            let q = pose.world_to_camera.rotation;
            *pose = Pose::from_world_to_camera(q, -(q * c.coords));
        }
        for p in &mut s.points {
            *p = bend(p);
        }
        distort(&mut s, &arbitrary_frame());

        let aligned_only = {
            let mut t = (s.camera.clone(), s.poses.clone(), s.points.clone());
            let config = GeorefConfig {
                bundle_adjust: false,
                alignment_max_error: 5.0,
                ..GeorefConfig::default()
            };
            georeference(&mut t.0, &mut t.1, &mut t.2, &s.ties, &s.gcps, &config).unwrap()
        };
        let config = GeorefConfig {
            alignment_max_error: 5.0,
            ..GeorefConfig::default()
        };
        let report = georeference(
            &mut s.camera,
            &mut s.poses,
            &mut s.points,
            &s.ties,
            &s.gcps,
            &config,
        )
        .unwrap();
        let before = aligned_only.check().rmse_3d;
        let after = report.check().rmse_3d;
        assert!(
            before > 0.05,
            "bending should show on the check points: {before}"
        );
        assert!(after < 0.2 * before, "BA {after} vs similarity {before}");
        assert!(report.bundle_adjusted && report.ba_final_cost < report.ba_initial_cost);
    }

    #[test]
    fn needs_three_control_points() {
        let mut s = scene();
        for gcp in s.gcps.iter_mut().skip(2) {
            gcp.control = false;
        }
        let err = georeference(
            &mut s.camera,
            &mut s.poses,
            &mut s.points,
            &s.ties,
            &s.gcps,
            &GeorefConfig::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            GeorefError::TooFewControlPoints { triangulated: 2 }
        ));
    }

    #[test]
    fn rejects_a_mislabelled_control_point() {
        let mut s = scene();
        s.gcps[2].survey.x += 3.0; // a typo in the survey file
        let report = georeference(
            &mut s.camera,
            &mut s.poses,
            &mut s.points,
            &s.ties,
            &s.gcps,
            &GeorefConfig::default(),
        )
        .unwrap();
        assert!(!report.alignment_inliers.contains(&"g2".to_string()));
        assert_eq!(report.alignment_inliers.len(), 4);
        assert!(report.check().rmse_3d < 1e-3, "{:?}", report.check());
        let g2 = report.residuals.iter().find(|r| r.id == "g2").unwrap();
        assert!(!g2.used);
        assert!((g2.error.unwrap().x + 3.0).abs() < 1e-3);
    }

    #[test]
    fn error_stats() {
        let r = |e: Vector3<f64>| GcpResidual {
            id: String::new(),
            control: false,
            used: false,
            num_marks: 2,
            num_marks_used: 2,
            estimated: None,
            error: Some(e),
            reprojection_rms_px: None,
        };
        let stats = GcpErrorStats::of(&[
            r(Vector3::new(3.0, 0.0, 0.0)),
            r(Vector3::new(0.0, 4.0, 1.0)),
        ]);
        assert_eq!(stats.count, 2);
        assert!((stats.rmse_x - (4.5f64).sqrt()).abs() < 1e-12);
        assert!((stats.rmse_horizontal - 12.5f64.sqrt()).abs() < 1e-12);
        assert!((stats.max_3d - 17f64.sqrt()).abs() < 1e-12);
    }
}
