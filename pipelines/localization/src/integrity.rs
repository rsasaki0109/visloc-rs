//! Integrity monitoring of a single PnP localization: how well the pose is
//! determined, and whether its inliers are consistent with it.
//!
//! A RANSAC PnP solution is usually accepted on its inlier count alone. That
//! says nothing about how *well* the inliers fix the pose (thirty inliers
//! bunched on a far wall leave the position along the viewing ray almost
//! free), nor whether they agree with it to within the keypoint noise. This
//! module answers both from the inliers' reprojection Jacobians, with the
//! classical tools of navigation integrity:
//!
//! - **Pose covariance** (first-order, Gauss-Newton): `Σ = (Jᵀ J / σ²)⁻¹`,
//!   with `σ` the keypoint noise in pixels. The pose is perturbed in the
//!   world frame, `c' = c + δc`, `R_wc' = Exp(δθ) R_wc`, so the position
//!   block is the camera centre's (or a body point's) covariance in map
//!   coordinates and the rotation block is about fixed map axes, the
//!   convention of ROS `PoseWithCovariance`.
//! - **Degeneracy** (Zhang & Singh, *On Degeneracy of Optimization-based
//!   State Estimation Problems*, ICRA 2016): the eigen-decomposition of the
//!   information matrix, rotation scaled by the median depth so that every
//!   direction is in metres; the smallest eigenvalue's direction is the
//!   pose's least determined motion.
//! - **Fault detection** (the global test of least-squares RAIM, Brown 1992;
//!   Walter & Enge 1995): the weighted sum of squared residuals, `T = Σ |rᵢ|² /
//!   σ²`, is χ² with `2n − 6` degrees of freedom when the pose and every
//!   inlier are right; `T` above its `1 − P_fa` quantile flags the solution.
//! - **Fault identification** (Baarda's data snooping, 1968): each inlier's
//!   normalized residual `wᵢ² = rᵢᵀ Cᵢ⁻¹ rᵢ` (χ² with 2 degrees of freedom),
//!   with `Cᵢ = σ² I − Jᵢ Σ Jᵢᵀ` the covariance of its residual; the largest
//!   names the inlier most likely at fault.
//! - **Protection level** (slope-based RAIM, Brown & Chin 1998, here for
//!   two-dimensional measurements): the horizontal position error a fault on a
//!   single inlier can cause before the global test detects it with
//!   probability `1 − P_md`, or the fault-free bound at that probability,
//!   whichever is larger. It bounds the horizontal error of an accepted fix
//!   under a single faulty inlier (a wrong match RANSAC let through).
//!
//! Every quantity is linearized at the given pose and assumes independent,
//! isotropic Gaussian keypoint noise. Map landmarks are taken as exact:
//! their own error shows up as extra residual and, with
//! [`PoseIntegrityConfig::scale_by_residuals`], as a larger covariance.

use nalgebra::{
    Matrix2, Matrix2x6, Matrix3, Matrix6, Matrix6x2, Point2, Point3, SymmetricEigen, Vector2,
    Vector3, Vector6,
};
use visloc_core::geometry::Pose;
use visloc_core::types::Camera;

/// Noise model and risk budget of [`pose_integrity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseIntegrityConfig {
    /// One-sigma keypoint noise, in pixels, per image axis.
    pub pixel_sigma: f64,
    /// Probability that the global residual test flags a fault-free solution.
    pub false_alarm_probability: f64,
    /// Probability that it misses the smallest fault the protection level
    /// covers, and the tail probability of the fault-free bound.
    pub missed_detection_probability: f64,
    /// Scale the covariance by the residuals' variance factor when it is
    /// above one (`Σ · max(1, T / dof)`): residuals larger than
    /// `pixel_sigma` mean the noise model was optimistic, and the pose is
    /// less certain than it claims.
    pub scale_by_residuals: bool,
    /// One-sigma error (m) of the map itself, added isotropically to the
    /// position covariance (and so to the fault-free protection level). The
    /// keypoint noise alone leaves out the map's own landmark error, which
    /// dominates on real maps: on EuRoC MH_02 in an MH_01 map (SLAM ATE
    /// 1.5 cm) the keypoint-only covariance was ~3x too small, and 1.0-1.2 cm
    /// here made it consistent with ground truth
    /// (`docs/localization_integrity.md`). 0, the default: keypoint noise
    /// only.
    pub map_position_stddev_m: f64,
}

impl Default for PoseIntegrityConfig {
    fn default() -> Self {
        Self {
            pixel_sigma: 1.0,
            false_alarm_probability: 1.0e-3,
            missed_detection_probability: 1.0e-3,
            scale_by_residuals: true,
            map_position_stddev_m: 0.0,
        }
    }
}

/// The integrity of one pose; see the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseIntegrity {
    /// Observations used.
    pub observations: usize,
    /// Degrees of freedom of the residual test, `2n − 6`.
    pub degrees_of_freedom: usize,
    /// Covariance of `[δp; δθ]`: the reference point's map position (m) and
    /// the rotation about fixed map axes (rad), scaled by
    /// [`Self::variance_factor`] when [`PoseIntegrityConfig::scale_by_residuals`].
    pub covariance: Matrix6<f64>,
    /// `T / dof`: about 1 when the residuals match `pixel_sigma`.
    pub variance_factor: f64,
    /// The global test statistic `T = Σ |rᵢ|² / σ²`.
    pub residual_statistic: f64,
    /// Its `1 − P_fa` quantile under χ²(dof).
    pub residual_threshold: f64,
    /// Largest normalized residual `wᵢ²` and the index of its observation.
    pub max_normalized_residual: f64,
    pub worst_observation: usize,
    /// Square root of the largest eigenvalue of the position covariance (m),
    /// and its direction in map coordinates.
    pub position_stddev_m: f64,
    pub weakest_position_axis: Vector3<f64>,
    /// Square root of the largest eigenvalue of the rotation covariance (rad).
    pub rotation_stddev_rad: f64,
    /// Zhang & Singh: the smallest eigenvalue of the information matrix with
    /// rotation scaled by the median depth (1/m²), and its direction
    /// `[δp (m); δθ · depth (m)]`, unit length. Its inverse square root is the
    /// one-sigma motion (m) along that direction.
    pub min_information_eigenvalue: f64,
    pub weakest_direction: Vector6<f64>,
    /// Horizontal (map x, y) protection level, in metres.
    pub horizontal_protection_level_m: f64,
}

impl PoseIntegrity {
    /// Whether the global residual test passes.
    pub fn residual_test_passes(&self) -> bool {
        self.residual_statistic <= self.residual_threshold
    }

    /// One-sigma error (m) along the least determined direction of the
    /// depth-scaled information matrix.
    pub fn weakest_direction_stddev_m(&self) -> f64 {
        if self.min_information_eigenvalue > 0.0 {
            self.min_information_eigenvalue.sqrt().recip()
        } else {
            f64::INFINITY
        }
    }
}

/// Integrity of `pose` (`world_to_camera`) from its inlier observations, each
/// a measured pixel and the map point it matched. `reference_in_camera` is
/// the point whose position the covariance and protection level describe, in
/// camera coordinates (zero: the camera centre; the body origin,
/// `camera_from_body.translation`, for a body pose).
///
/// `None` when fewer than four observations project, or when the pose is
/// unobservable from them (a singular information matrix).
pub fn pose_integrity(
    camera: &Camera,
    pose: &Pose,
    observations: &[(Point2<f64>, Point3<f64>)],
    reference_in_camera: &Vector3<f64>,
    config: &PoseIntegrityConfig,
) -> Option<PoseIntegrity> {
    let sigma = config.pixel_sigma;
    if !(sigma > 0.0 && sigma.is_finite()) {
        return None;
    }
    let inv_var = sigma.powi(-2);
    let rotation_cw = pose
        .world_to_camera
        .rotation
        .to_rotation_matrix()
        .into_inner();
    let rotation_wc = rotation_cw.transpose();
    let centre = pose.camera_center_world().coords;

    let mut jacobians: Vec<Matrix2x6<f64>> = Vec::with_capacity(observations.len());
    let mut residuals: Vec<Vector2<f64>> = Vec::with_capacity(observations.len());
    let mut depths = Vec::with_capacity(observations.len());
    for (pixel, point) in observations {
        let point_camera = pose.transform_world_point(point);
        let Some((predicted, projection)) = camera.project_with_point_jacobian(&point_camera)
        else {
            continue;
        };
        let offset = point.coords - centre;
        let mut pose_jacobian = Matrix3x6::zeros();
        pose_jacobian
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(-rotation_cw));
        pose_jacobian
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(rotation_cw * offset.cross_matrix()));
        jacobians.push(projection * pose_jacobian);
        residuals.push(pixel - predicted);
        depths.push(point_camera.z.abs());
    }
    let n = jacobians.len();
    if n < 4 {
        return None;
    }
    let dof = 2 * n - 6;

    let mut information = Matrix6::zeros();
    let mut statistic = 0.0;
    for (jacobian, residual) in jacobians.iter().zip(&residuals) {
        information += jacobian.transpose() * jacobian * inv_var;
        statistic += residual.norm_squared() * inv_var;
    }
    let information = symmetrize(&information);
    let covariance_unit = information.cholesky()?.inverse();
    let variance_factor = statistic / dof as f64;
    let scale = if config.scale_by_residuals {
        variance_factor.max(1.0)
    } else {
        1.0
    };

    // The reference point moves with the rotation: δp = δc − [R_wc a]× δθ.
    let lever = rotation_wc * reference_in_camera;
    let mut to_reference = Matrix6::identity();
    to_reference
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&(-lever.cross_matrix()));
    let covariance = symmetrize(&(to_reference * covariance_unit * to_reference.transpose()));
    let mut covariance_scaled = covariance * scale;
    let map_variance = config.map_position_stddev_m.powi(2);
    if map_variance.is_finite() && map_variance > 0.0 {
        for axis in 0..3 {
            covariance_scaled[(axis, axis)] += map_variance;
        }
    }

    let (position_stddev_m, weakest_position_axis) =
        largest_axis(&covariance_scaled.fixed_view::<3, 3>(0, 0).into_owned());
    let (rotation_stddev_rad, _) =
        largest_axis(&covariance_scaled.fixed_view::<3, 3>(3, 3).into_owned());

    // Zhang & Singh on the information, every direction in metres.
    let depth = median(&mut depths).max(f64::EPSILON);
    let mut depth_scale = Matrix6::identity();
    for axis in 3..6 {
        depth_scale[(axis, axis)] = depth.recip();
    }
    let scaled_information = symmetrize(&(depth_scale * information * depth_scale)) / scale;
    let eigen = SymmetricEigen::new(scaled_information);
    let (min_index, min_information_eigenvalue) = eigen
        .eigenvalues
        .iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    let weakest_direction = eigen.eigenvectors.column(min_index).into_owned();

    // Data snooping and the slope of each observation.
    let threshold = chi_square_quantile(1.0 - config.false_alarm_probability, dof as f64);
    let fault_free_k = normal_quantile(1.0 - config.missed_detection_probability / 2.0);
    let detection_bias =
        threshold.sqrt() + normal_quantile(1.0 - config.missed_detection_probability);
    let mut max_normalized_residual = 0.0_f64;
    let mut worst_observation = 0;
    let mut max_slope = 0.0_f64;
    for (index, (jacobian, residual)) in jacobians.iter().zip(&residuals).enumerate() {
        let leverage = jacobian * covariance_unit * jacobian.transpose();
        // Residual covariance over σ²: the redundancy of this observation.
        let redundancy = symmetrize2(&(Matrix2::identity() - leverage * inv_var));
        if let Some(redundancy_inv) = redundancy.cholesky().map(|c| c.inverse()) {
            let normalized = (residual.transpose() * redundancy_inv * residual)[0] * inv_var;
            if normalized > max_normalized_residual {
                max_normalized_residual = normalized;
                worst_observation = index;
            }
        }
        // Horizontal error per unit fault b on this observation, against the
        // test's non-centrality bᵀ redundancy b / σ².
        let gain: Matrix6x2<f64> = to_reference * covariance_unit * jacobian.transpose() * inv_var;
        let horizontal = gain.fixed_view::<2, 2>(0, 0).into_owned();
        max_slope = max_slope.max(slope(&horizontal, &(redundancy * inv_var)));
    }
    let horizontal_covariance = covariance_scaled.fixed_view::<2, 2>(0, 0).into_owned();
    let horizontal_stddev = SymmetricEigen::new(symmetrize2(&horizontal_covariance))
        .eigenvalues
        .max()
        .max(0.0)
        .sqrt();
    let horizontal_protection_level_m =
        (fault_free_k * horizontal_stddev).max(max_slope * scale.sqrt() * detection_bias);

    Some(PoseIntegrity {
        observations: n,
        degrees_of_freedom: dof,
        covariance: covariance_scaled,
        variance_factor,
        residual_statistic: statistic,
        residual_threshold: threshold,
        max_normalized_residual,
        worst_observation,
        position_stddev_m,
        weakest_position_axis,
        rotation_stddev_rad,
        min_information_eigenvalue,
        weakest_direction,
        horizontal_protection_level_m,
    })
}

type Matrix3x6 = nalgebra::Matrix3x6<f64>;

/// Largest slope `max_b |G b| / sqrt(bᵀ M b)`; infinite when a fault is
/// undetectable (`M` singular) yet moves the position.
fn slope(gain: &Matrix2<f64>, detectability: &Matrix2<f64>) -> f64 {
    let Some(cholesky) = detectability.cholesky() else {
        return if gain.norm() > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
    };
    let l_inv = match cholesky.l().try_inverse() {
        Some(l_inv) => l_inv,
        None => return f64::INFINITY,
    };
    let whitened = gain * l_inv.transpose();
    SymmetricEigen::new(symmetrize2(&(whitened.transpose() * whitened)))
        .eigenvalues
        .max()
        .max(0.0)
        .sqrt()
}

fn largest_axis(covariance: &Matrix3<f64>) -> (f64, Vector3<f64>) {
    let eigen = SymmetricEigen::new(symmetrize3(covariance));
    let (index, value) = eigen
        .eigenvalues
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0));
    (
        value.max(0.0).sqrt(),
        eigen.eigenvectors.column(index).into_owned(),
    )
}

fn symmetrize(matrix: &Matrix6<f64>) -> Matrix6<f64> {
    (matrix + matrix.transpose()) * 0.5
}

fn symmetrize3(matrix: &Matrix3<f64>) -> Matrix3<f64> {
    (matrix + matrix.transpose()) * 0.5
}

fn symmetrize2(matrix: &Matrix2<f64>) -> Matrix2<f64> {
    (matrix + matrix.transpose()) * 0.5
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

/// Thresholds a [`PoseIntegrity`] must meet; each 0 (or `false`) is off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IntegrityGate {
    /// Reject a fix whose global residual test fails.
    pub residual_test: bool,
    /// Largest one-sigma position error (m) along any axis.
    pub max_position_stddev_m: f64,
    /// Largest one-sigma rotation error (degrees) about any axis.
    pub max_rotation_stddev_deg: f64,
    /// Largest horizontal protection level (m).
    pub max_protection_level_m: f64,
}

/// Why [`IntegrityGate::check`] turned a pose down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IntegrityFault {
    /// The pose is unobservable from its inliers, or too few project.
    Unobservable,
    /// The residuals are larger than the noise model allows.
    ResidualTest {
        statistic: f64,
        threshold: f64,
    },
    /// The position is poorly determined along `axis` (map frame).
    PositionUncertain {
        stddev_m: f64,
        axis: Vector3<f64>,
    },
    RotationUncertain {
        stddev_deg: f64,
    },
    ProtectionLevel {
        level_m: f64,
    },
}

impl std::fmt::Display for IntegrityFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unobservable => write!(f, "pose unobservable from its inliers"),
            Self::ResidualTest {
                statistic,
                threshold,
            } => write!(
                f,
                "residual test failed: chi2 {statistic:.1} > {threshold:.1}"
            ),
            Self::PositionUncertain { stddev_m, axis } => write!(
                f,
                "position stddev {stddev_m:.3} m along ({:.2}, {:.2}, {:.2})",
                axis.x, axis.y, axis.z
            ),
            Self::RotationUncertain { stddev_deg } => {
                write!(f, "rotation stddev {stddev_deg:.2} deg")
            }
            Self::ProtectionLevel { level_m } => {
                write!(f, "horizontal protection level {level_m:.3} m")
            }
        }
    }
}

impl IntegrityGate {
    /// Whether any check is on.
    pub fn enabled(&self) -> bool {
        self.residual_test
            || self.max_position_stddev_m > 0.0
            || self.max_rotation_stddev_deg > 0.0
            || self.max_protection_level_m > 0.0
    }

    /// The first check `integrity` fails, in the order fault detection,
    /// position, rotation, protection level; `None` integrity is
    /// [`IntegrityFault::Unobservable`] when any check is on.
    pub fn check(&self, integrity: Option<&PoseIntegrity>) -> Result<(), IntegrityFault> {
        if !self.enabled() {
            return Ok(());
        }
        let Some(integrity) = integrity else {
            return Err(IntegrityFault::Unobservable);
        };
        if self.residual_test && !integrity.residual_test_passes() {
            return Err(IntegrityFault::ResidualTest {
                statistic: integrity.residual_statistic,
                threshold: integrity.residual_threshold,
            });
        }
        if exceeds(integrity.position_stddev_m, self.max_position_stddev_m) {
            return Err(IntegrityFault::PositionUncertain {
                stddev_m: integrity.position_stddev_m,
                axis: integrity.weakest_position_axis,
            });
        }
        let rotation_deg = integrity.rotation_stddev_rad.to_degrees();
        if exceeds(rotation_deg, self.max_rotation_stddev_deg) {
            return Err(IntegrityFault::RotationUncertain {
                stddev_deg: rotation_deg,
            });
        }
        if exceeds(
            integrity.horizontal_protection_level_m,
            self.max_protection_level_m,
        ) {
            return Err(IntegrityFault::ProtectionLevel {
                level_m: integrity.horizontal_protection_level_m,
            });
        }
        Ok(())
    }
}

/// Whether `value` breaks a bound `max` that is on (positive); NaN breaks it.
fn exceeds(value: f64, max: f64) -> bool {
    max > 0.0 && (value.is_nan() || value > max)
}

/// Mahalanobis consistency (normalized innovation squared, Bar-Shalom) of a
/// measured position against a predicted one: `NIS = dᵀ (Σ_m + Σ_p)⁻¹ d`,
/// χ² with 3 degrees of freedom when both are right. `None` when the summed
/// covariance is singular.
pub fn position_nis(
    measured: &Vector3<f64>,
    measured_covariance: &Matrix3<f64>,
    predicted: &Vector3<f64>,
    predicted_covariance: &Matrix3<f64>,
) -> Option<f64> {
    let innovation = measured - predicted;
    let covariance = symmetrize3(&(measured_covariance + predicted_covariance));
    let inverse = covariance.cholesky()?.inverse();
    Some((innovation.transpose() * inverse * innovation)[0])
}

/// Quantile of the standard normal distribution (Acklam's rational
/// approximation, relative error below 1.2e-9). `p` outside (0, 1) gives
/// ±infinity.
pub fn normal_quantile(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const LOW: f64 = 0.024_25;
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - LOW {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

/// Quantile of the χ² distribution with `dof` degrees of freedom: the
/// Wilson-Hilferty approximation, refined by Newton steps on the regularized
/// incomplete gamma function.
pub fn chi_square_quantile(p: f64, dof: f64) -> f64 {
    if dof.is_nan() || dof <= 0.0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if (dof - 2.0).abs() < f64::EPSILON {
        return -2.0 * (1.0 - p).ln();
    }
    let h = 2.0 / (9.0 * dof);
    let mut x = dof * (1.0 - h + normal_quantile(p) * h.sqrt()).powi(3);
    if x.is_nan() || x <= 0.0 {
        x = dof.max(1.0) * 0.5;
    }
    let a = 0.5 * dof;
    let log_gamma_a = ln_gamma(a);
    for _ in 0..8 {
        let cdf = regularized_gamma_p(a, 0.5 * x);
        // χ² density at x.
        let log_density =
            (a - 1.0) * (0.5 * x).ln() - 0.5 * x - log_gamma_a - std::f64::consts::LN_2;
        let density = log_density.exp();
        if density.is_nan() || density <= 0.0 {
            break;
        }
        let step = (cdf - p) / density;
        let next = (x - step).max(0.5 * x);
        if (next - x).abs() <= 1e-12 * x.max(1.0) {
            x = next;
            break;
        }
        x = next;
    }
    x
}

/// `ln Γ(x)` for `x > 0` (Lanczos, g = 7).
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut sum = G[0];
    for (i, g) in G.iter().enumerate().skip(1) {
        sum += g / (x + i as f64);
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// Regularized lower incomplete gamma `P(a, x)` (series below `a + 1`,
/// continued fraction above; Numerical Recipes §6.2).
fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let log_prefix = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut n = a;
        for _ in 0..500 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        (sum * log_prefix.exp()).clamp(0.0, 1.0)
    } else {
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..500 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }
        (1.0 - log_prefix.exp() * h).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    fn camera() -> Camera {
        Camera::pinhole(1, 640, 480, 500.0, 500.0, 320.0, 240.0)
    }

    /// Camera at the origin looking along +z, world = camera frame rotated a
    /// little so the rotation terms are exercised.
    fn pose() -> Pose {
        let rotation = UnitQuaternion::from_euler_angles(0.05, -0.1, 0.2);
        let centre = Vector3::new(0.3, -0.2, 0.1);
        Pose::from_world_to_camera(rotation, -(rotation * centre))
    }

    /// Deterministic pseudo-random numbers (xorshift), Gaussian by
    /// Box-Muller.
    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn gaussian(&mut self) -> f64 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
    }

    /// Map points spread over the image at depths `near..far`, in the world.
    fn scene(
        pose: &Pose,
        rng: &mut Rng,
        count: usize,
        spread: f64,
        near: f64,
        far: f64,
    ) -> Vec<Point3<f64>> {
        let camera_to_world = pose.camera_to_world();
        (0..count)
            .map(|_| {
                let depth = near + (far - near) * rng.uniform();
                let x = (rng.uniform() - 0.5) * spread * depth;
                let y = (rng.uniform() - 0.5) * spread * depth * 0.75;
                camera_to_world.transform_point(&Point3::new(x, y, depth))
            })
            .collect()
    }

    fn observe(
        camera: &Camera,
        pose: &Pose,
        points: &[Point3<f64>],
        rng: &mut Rng,
        sigma: f64,
    ) -> Vec<(Point2<f64>, Point3<f64>)> {
        points
            .iter()
            .map(|point| {
                let pixel = camera.project(&pose.transform_world_point(point)).unwrap();
                (
                    Point2::new(
                        pixel.x + sigma * rng.gaussian(),
                        pixel.y + sigma * rng.gaussian(),
                    ),
                    *point,
                )
            })
            .collect()
    }

    #[test]
    fn chi_square_quantiles_match_tables() {
        // (p, dof, quantile) from standard tables.
        for (p, dof, expected) in [
            (0.95, 1.0, 3.841_459),
            (0.999, 2.0, 13.815_51),
            (0.95, 3.0, 7.814_728),
            (0.999, 4.0, 18.466_83),
            (0.99, 10.0, 23.209_25),
            (0.999, 60.0, 99.607_25),
            (0.999, 400.0, 493.131_8),
        ] {
            let quantile = chi_square_quantile(p, dof);
            assert!(
                (quantile - expected).abs() < 1e-4 * expected,
                "chi2({p}, {dof}) = {quantile}, expected {expected}"
            );
        }
        assert!((normal_quantile(0.975) - 1.959_964).abs() < 1e-6);
        assert!((normal_quantile(1e-7) + 5.199_338).abs() < 1e-5);
    }

    #[test]
    fn covariance_matches_monte_carlo_and_the_test_passes_at_its_rate() {
        let camera = camera();
        let truth = pose();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let points = scene(&truth, &mut rng, 60, 1.0, 2.0, 8.0);
        let config = PoseIntegrityConfig {
            scale_by_residuals: false,
            ..PoseIntegrityConfig::default()
        };
        let noiseless: Vec<_> = observe(&camera, &truth, &points, &mut rng, 0.0);
        let predicted =
            pose_integrity(&camera, &truth, &noiseless, &Vector3::zeros(), &config).unwrap();
        assert!(predicted.residual_statistic < 1e-12);

        // Refit the pose to noisy pixels; the spread of the camera centre
        // must match the predicted covariance.
        let refiner = visloc_vision::pnp::GaussNewtonPoseRefiner {
            iterations: 20,
            ..Default::default()
        };
        use visloc_vision::pnp::PoseRefiner;
        let trials = 400;
        let mut sum = Matrix3::zeros();
        let mut failures = 0;
        for _ in 0..trials {
            let noisy = observe(&camera, &truth, &points, &mut rng, 1.0);
            let correspondences: Vec<_> = noisy
                .iter()
                .map(|(pixel, point)| visloc_vision::pnp::Correspondence2D3D {
                    point2d: *pixel,
                    point3d: *point,
                    confidence: None,
                })
                .collect();
            let refined = refiner
                .refine_pose(&truth, &correspondences, &camera)
                .unwrap();
            let error = refined.camera_center_world().coords - truth.camera_center_world().coords;
            sum += error * error.transpose();
            let integrity =
                pose_integrity(&camera, &refined, &noisy, &Vector3::zeros(), &config).unwrap();
            if !integrity.residual_test_passes() {
                failures += 1;
            }
        }
        let empirical = sum / trials as f64;
        let predicted_position = predicted.covariance.fixed_view::<3, 3>(0, 0).into_owned();
        for axis in 0..3 {
            let ratio = empirical[(axis, axis)] / predicted_position[(axis, axis)];
            assert!(
                (0.8..1.25).contains(&ratio),
                "axis {axis}: empirical / predicted variance {ratio}"
            );
        }
        // P_fa = 1e-3: at most a couple of the 400 fault-free fits fail.
        assert!(failures <= 3, "{failures} false alarms");
    }

    #[test]
    fn a_wrong_pose_fails_the_residual_test() {
        let camera = camera();
        let truth = pose();
        let mut rng = Rng(42);
        let points = scene(&truth, &mut rng, 50, 1.0, 2.0, 8.0);
        let observations = observe(&camera, &truth, &points, &mut rng, 1.0);
        let config = PoseIntegrityConfig::default();
        let good =
            pose_integrity(&camera, &truth, &observations, &Vector3::zeros(), &config).unwrap();
        assert!(good.residual_test_passes(), "{good:?}");
        let gate = IntegrityGate {
            residual_test: true,
            ..IntegrityGate::default()
        };
        assert_eq!(gate.check(Some(&good)), Ok(()));

        let shift = SE3Like::translate(&truth, Vector3::new(0.03, 0.0, 0.0));
        let bad =
            pose_integrity(&camera, &shift, &observations, &Vector3::zeros(), &config).unwrap();
        assert!(!bad.residual_test_passes());
        assert!(matches!(
            gate.check(Some(&bad)),
            Err(IntegrityFault::ResidualTest { .. })
        ));
    }

    struct SE3Like;
    impl SE3Like {
        /// `pose` with its camera centre moved by `delta` (world frame).
        fn translate(pose: &Pose, delta: Vector3<f64>) -> Pose {
            let rotation = pose.world_to_camera.rotation;
            let centre = pose.camera_center_world().coords + delta;
            Pose::from_world_to_camera(rotation, -(rotation * centre))
        }
    }

    #[test]
    fn data_snooping_names_the_faulty_inlier() {
        let camera = camera();
        let truth = pose();
        let mut rng = Rng(7);
        let points = scene(&truth, &mut rng, 40, 1.0, 2.0, 8.0);
        let mut observations = observe(&camera, &truth, &points, &mut rng, 0.5);
        observations[17].0 += Vector2::new(6.0, -5.0);
        let integrity = pose_integrity(
            &camera,
            &truth,
            &observations,
            &Vector3::zeros(),
            &PoseIntegrityConfig {
                pixel_sigma: 0.5,
                ..PoseIntegrityConfig::default()
            },
        )
        .unwrap();
        assert_eq!(integrity.worst_observation, 17);
        assert!(!integrity.residual_test_passes());
    }

    #[test]
    fn a_distant_bunched_view_is_poorly_determined() {
        let camera = camera();
        let truth = pose();
        let mut rng = Rng(11);
        let config = PoseIntegrityConfig::default();
        let spread = scene(&truth, &mut rng, 40, 1.0, 2.0, 8.0);
        let spread = observe(&camera, &truth, &spread, &mut rng, 0.0);
        let bunched = scene(&truth, &mut rng, 40, 0.05, 30.0, 31.0);
        let bunched = observe(&camera, &truth, &bunched, &mut rng, 0.0);
        let good = pose_integrity(&camera, &truth, &spread, &Vector3::zeros(), &config).unwrap();
        let weak = pose_integrity(&camera, &truth, &bunched, &Vector3::zeros(), &config).unwrap();
        assert!(good.position_stddev_m < 0.02, "{}", good.position_stddev_m);
        assert!(weak.position_stddev_m > 0.5, "{}", weak.position_stddev_m);
        assert!(weak.weakest_direction_stddev_m() > 10.0 * good.weakest_direction_stddev_m());
        // The weakly determined axis is mostly along the viewing direction,
        // traded against rotation (the classic narrow-view ambiguity).
        assert!(weak.horizontal_protection_level_m > good.horizontal_protection_level_m);
        let gate = IntegrityGate {
            max_position_stddev_m: 0.25,
            ..IntegrityGate::default()
        };
        assert_eq!(gate.check(Some(&good)), Ok(()));
        assert!(matches!(
            gate.check(Some(&weak)),
            Err(IntegrityFault::PositionUncertain { .. })
        ));
        assert_eq!(gate.check(None), Err(IntegrityFault::Unobservable));
        assert_eq!(IntegrityGate::default().check(None), Ok(()));
    }

    #[test]
    fn the_protection_level_bounds_single_inlier_faults() {
        // Inject the worst undetected bias on each inlier in turn: the
        // horizontal error stays below the protection level whenever the
        // test does not fire.
        let camera = camera();
        let truth = pose();
        let mut rng = Rng(5);
        let points = scene(&truth, &mut rng, 30, 1.0, 2.0, 10.0);
        let clean = observe(&camera, &truth, &points, &mut rng, 0.0);
        let config = PoseIntegrityConfig {
            scale_by_residuals: false,
            ..PoseIntegrityConfig::default()
        };
        let integrity =
            pose_integrity(&camera, &truth, &clean, &Vector3::zeros(), &config).unwrap();
        let refiner = visloc_vision::pnp::GaussNewtonPoseRefiner {
            iterations: 20,
            ..Default::default()
        };
        use visloc_vision::pnp::PoseRefiner;
        for index in 0..points.len() {
            for angle in [0.0_f64, 1.0, 2.0, 3.0] {
                for magnitude in [2.0, 4.0, 8.0, 16.0] {
                    let mut faulty = clean.clone();
                    faulty[index].0 += Vector2::new(angle.cos(), angle.sin()) * magnitude;
                    let correspondences: Vec<_> = faulty
                        .iter()
                        .map(|(pixel, point)| visloc_vision::pnp::Correspondence2D3D {
                            point2d: *pixel,
                            point3d: *point,
                            confidence: None,
                        })
                        .collect();
                    let refined = refiner
                        .refine_pose(&truth, &correspondences, &camera)
                        .unwrap();
                    let check =
                        pose_integrity(&camera, &refined, &faulty, &Vector3::zeros(), &config)
                            .unwrap();
                    let error =
                        refined.camera_center_world().coords - truth.camera_center_world().coords;
                    if check.residual_test_passes() {
                        assert!(
                            error.xy().norm() <= integrity.horizontal_protection_level_m,
                            "inlier {index}: error {} above PL {}",
                            error.xy().norm(),
                            integrity.horizontal_protection_level_m
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_body_reference_adds_the_lever_arm() {
        let camera = camera();
        let truth = pose();
        let mut rng = Rng(3);
        let points = scene(&truth, &mut rng, 30, 0.3, 5.0, 10.0);
        let observations = observe(&camera, &truth, &points, &mut rng, 0.0);
        let config = PoseIntegrityConfig::default();
        let at_camera =
            pose_integrity(&camera, &truth, &observations, &Vector3::zeros(), &config).unwrap();
        let lever = pose_integrity(
            &camera,
            &truth,
            &observations,
            &Vector3::new(0.0, 0.0, -2.0),
            &config,
        )
        .unwrap();
        // Rotation is unchanged, the position covariance differs.
        let rot = |i: &PoseIntegrity| i.covariance.fixed_view::<3, 3>(3, 3).into_owned();
        assert!((rot(&at_camera) - rot(&lever)).norm() < 1e-12);
        assert!((at_camera.position_stddev_m - lever.position_stddev_m).abs() > 1e-4);
    }

    #[test]
    fn the_map_error_floors_the_position_covariance() {
        let camera = camera();
        let truth = pose();
        let mut rng = Rng(21);
        let points = scene(&truth, &mut rng, 60, 1.0, 2.0, 8.0);
        let observations = observe(&camera, &truth, &points, &mut rng, 0.0);
        let plain = PoseIntegrityConfig::default();
        let with_map = PoseIntegrityConfig {
            map_position_stddev_m: 0.012,
            ..plain
        };
        let a = pose_integrity(&camera, &truth, &observations, &Vector3::zeros(), &plain).unwrap();
        let b =
            pose_integrity(&camera, &truth, &observations, &Vector3::zeros(), &with_map).unwrap();
        for axis in 0..3 {
            let added = b.covariance[(axis, axis)] - a.covariance[(axis, axis)];
            assert!((added - 0.012f64.powi(2)).abs() < 1e-12);
        }
        // Rotation, the residual test and the information are unchanged.
        assert_eq!(
            a.covariance.fixed_view::<3, 3>(3, 3),
            b.covariance.fixed_view::<3, 3>(3, 3)
        );
        assert_eq!(a.residual_statistic, b.residual_statistic);
        assert_eq!(a.min_information_eigenvalue, b.min_information_eigenvalue);
        assert!(b.position_stddev_m >= 0.012);
        assert!(b.horizontal_protection_level_m >= normal_quantile(1.0 - 5e-4) * 0.012);
    }

    #[test]
    fn nis_is_chi_square_scaled() {
        let identity = Matrix3::identity() * 0.01;
        let nis = position_nis(
            &Vector3::new(0.1, 0.0, 0.0),
            &identity,
            &Vector3::zeros(),
            &identity,
        )
        .unwrap();
        assert!((nis - 0.5).abs() < 1e-12);
    }
}
