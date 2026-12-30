//! Degeneracy of a visual-inertial odometry's newest frame: which motion its
//! current view of the landmarks pins down least.
//!
//! [`crate::integrity::pose_integrity`] answers this for a PnP map fix. A VIO
//! needs the same answer for itself: in a corridor, on a staircase, facing a
//! wall or a distant scene, the images stop constraining some direction and
//! the estimate along it rests on the IMU alone, which drifts quadratically.
//! The analysis follows Zhang & Singh (*On Degeneracy of Optimization-based
//! State Estimation Problems*, ICRA 2016): the eigen-decomposition of the
//! information matrix the newest frame's observations give its pose, with
//! rotation scaled by the median landmark range so every direction is in
//! metres.
//!
//! The measurement is the unit bearing to each landmark, which suits any
//! central camera model (the double-sphere fisheyes of Basalt included): its
//! Jacobian with respect to the landmark in camera coordinates `X` is
//! `(I − b bᵀ) / |X|` and its noise is `σ_θ = σ_px / f` radians, isotropic in
//! the plane normal to `b`. The pose is perturbed in the body (IMU) frame,
//! `R' = R Exp(δθ)`, `p' = p + R δp`, so the weakest direction comes out in
//! body axes (forward, left, up of the platform) whatever its heading.
//!
//! Landmarks are taken as exact and the IMU is left out: this is the
//! information the *images* give the newest pose, the part of the estimate
//! that keeps the IMU's drift in check. A small value says the VIO is
//! coasting on the IMU along that direction, not that it has already
//! drifted.

use nalgebra::{Matrix3, Matrix3x6, Matrix6, SymmetricEigen, Vector3, Vector6};

/// A camera's pose in the body (IMU) frame: `X_body = rotation · X_cam +
/// translation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraInBody {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
}

/// Noise model of [`vio_degeneracy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VioDegeneracyConfig {
    /// One-sigma bearing noise (rad): the keypoint noise over the focal
    /// length, e.g. 1 px / 350 px.
    pub bearing_sigma_rad: f64,
    /// Landmarks nearer than this (m) to the camera are skipped.
    pub min_range_m: f64,
}

impl Default for VioDegeneracyConfig {
    fn default() -> Self {
        Self {
            bearing_sigma_rad: 1.0 / 350.0,
            min_range_m: 0.05,
        }
    }
}

/// The degeneracy of one pose; see the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct VioDegeneracy {
    /// Observations used (a landmark seen by both cameras counts twice).
    pub observations: usize,
    /// Median camera-to-landmark range (m), the rotation scale.
    pub median_range_m: f64,
    /// Zhang & Singh: smallest eigenvalue of the range-scaled information
    /// (1/m²) and its direction `[δp (m); δθ · range (m)]` in body axes, unit
    /// length.
    pub min_information_eigenvalue: f64,
    pub weakest_direction: Vector6<f64>,
    /// Square roots of the largest and smallest eigenvalues of the position
    /// covariance (m), with rotation marginalized, and the largest's axis in
    /// body coordinates (unit, sign arbitrary).
    pub position_stddev_m: f64,
    pub position_min_stddev_m: f64,
    pub weakest_position_axis: Vector3<f64>,
    /// Square root of the largest eigenvalue of the rotation covariance (rad).
    pub rotation_stddev_rad: f64,
    /// The position's largest one-sigma (m) and its body axis with the
    /// rotation held fixed: the inverse of the position block of the
    /// information. Over a few seconds the gyroscope pins the attitude, so
    /// this is the axis a VIO drifts along when the images go weak, where
    /// [`Self::weakest_position_axis`] lets the rotation absorb part of the
    /// motion (a sideways shift traded for a turn).
    pub translation_stddev_m: f64,
    pub weakest_translation_axis: Vector3<f64>,
}

impl VioDegeneracy {
    /// The one-sigma motion (m) along [`Self::weakest_direction`].
    pub fn weakest_direction_stddev_m(&self) -> f64 {
        if self.min_information_eigenvalue > 0.0 {
            self.min_information_eigenvalue.sqrt().recip()
        } else {
            f64::INFINITY
        }
    }

    /// `position_stddev_m / position_min_stddev_m`: 1 when every direction is
    /// as well determined as the others, large when one is nearly free.
    pub fn position_anisotropy(&self) -> f64 {
        if self.position_min_stddev_m > 0.0 {
            self.position_stddev_m / self.position_min_stddev_m
        } else {
            f64::INFINITY
        }
    }
}

/// The degeneracy of the body pose `(body_to_world_rotation, body_position)`
/// given `observations`: each a camera index into `cameras` and the
/// landmark's world position. `None` with fewer than four usable
/// observations or a singular information matrix (the pose is not
/// determined by the images at all).
pub fn vio_degeneracy(
    body_to_world_rotation: &Matrix3<f64>,
    body_position: &Vector3<f64>,
    cameras: &[CameraInBody],
    observations: &[(usize, Vector3<f64>)],
    config: &VioDegeneracyConfig,
) -> Option<VioDegeneracy> {
    let sigma = config.bearing_sigma_rad;
    if !(sigma > 0.0 && sigma.is_finite()) {
        return None;
    }
    let inv_var = sigma.powi(-2);
    let world_to_body = body_to_world_rotation.transpose();
    let mut information = Matrix6::zeros();
    let mut ranges = Vec::with_capacity(observations.len());
    for (camera_index, point_world) in observations {
        let Some(camera) = cameras.get(*camera_index) else {
            continue;
        };
        let point_body = world_to_body * (point_world - body_position);
        let body_to_camera = camera.rotation.transpose();
        let point_camera = body_to_camera * (point_body - camera.translation);
        let range = point_camera.norm();
        if !(range >= config.min_range_m && range.is_finite()) {
            continue;
        }
        let bearing = point_camera / range;
        let bearing_jacobian = (Matrix3::identity() - bearing * bearing.transpose()) / range;
        let mut pose_jacobian = Matrix3x6::zeros();
        pose_jacobian
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(-body_to_camera));
        pose_jacobian
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(body_to_camera * point_body.cross_matrix()));
        let jacobian = bearing_jacobian * pose_jacobian;
        information += jacobian.transpose() * jacobian * inv_var;
        ranges.push(range);
    }
    let n = ranges.len();
    if n < 4 {
        return None;
    }
    let information = (information + information.transpose()) * 0.5;
    let covariance = information.cholesky()?.inverse();
    let covariance = (covariance + covariance.transpose()) * 0.5;

    let position = SymmetricEigen::new(covariance.fixed_view::<3, 3>(0, 0).into_owned());
    let (max_index, max_value) = extreme(position.eigenvalues.iter().copied(), true)?;
    let (_, min_value) = extreme(position.eigenvalues.iter().copied(), false)?;
    let weakest_position_axis = position.eigenvectors.column(max_index).into_owned();
    let translation = SymmetricEigen::new(information.fixed_view::<3, 3>(0, 0).into_owned());
    let (min_translation_index, min_translation_information) =
        extreme(translation.eigenvalues.iter().copied(), false)?;
    let rotation = SymmetricEigen::new(covariance.fixed_view::<3, 3>(3, 3).into_owned());
    let (_, rotation_value) = extreme(rotation.eigenvalues.iter().copied(), true)?;

    ranges.sort_by(f64::total_cmp);
    let mid = n / 2;
    let median_range_m = if n.is_multiple_of(2) {
        0.5 * (ranges[mid - 1] + ranges[mid])
    } else {
        ranges[mid]
    };
    let mut range_scale = Matrix6::identity();
    for axis in 3..6 {
        range_scale[(axis, axis)] = median_range_m.recip();
    }
    let scaled = range_scale * information * range_scale;
    let eigen = SymmetricEigen::new((scaled + scaled.transpose()) * 0.5);
    let (min_index, min_information_eigenvalue) =
        extreme(eigen.eigenvalues.iter().copied(), false)?;

    Some(VioDegeneracy {
        observations: n,
        median_range_m,
        min_information_eigenvalue,
        weakest_direction: eigen.eigenvectors.column(min_index).into_owned(),
        position_stddev_m: max_value.max(0.0).sqrt(),
        position_min_stddev_m: min_value.max(0.0).sqrt(),
        weakest_position_axis,
        rotation_stddev_rad: rotation_value.max(0.0).sqrt(),
        translation_stddev_m: if min_translation_information > 0.0 {
            min_translation_information.sqrt().recip()
        } else {
            f64::INFINITY
        },
        weakest_translation_axis: translation
            .eigenvectors
            .column(min_translation_index)
            .into_owned(),
    })
}

fn extreme(values: impl Iterator<Item = f64>, largest: bool) -> Option<(usize, f64)> {
    let ordered = values.enumerate();
    if largest {
        ordered.max_by(|a, b| a.1.total_cmp(&b.1))
    } else {
        ordered.min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Rotation3, Vector3};

    fn forward_camera() -> CameraInBody {
        // Camera z along body x (forward), camera x along body −y.
        let rotation = Matrix3::new(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0);
        CameraInBody {
            rotation,
            translation: Vector3::new(0.1, 0.0, 0.0),
        }
    }

    fn wall(distance: f64, spread: f64) -> Vec<(usize, Vector3<f64>)> {
        let mut points = Vec::new();
        for i in -4..=4 {
            for j in -3..=3 {
                points.push((
                    0,
                    Vector3::new(distance, f64::from(i) * spread, f64::from(j) * spread),
                ));
            }
        }
        points
    }

    #[test]
    fn a_textured_scene_in_depth_determines_every_direction() {
        let mut points = wall(3.0, 0.5);
        points.extend(
            wall(8.0, 1.5)
                .into_iter()
                .map(|(c, p)| (c, p + Vector3::new(0.0, 0.3, 0.2))),
        );
        let result = vio_degeneracy(
            &Matrix3::identity(),
            &Vector3::zeros(),
            &[forward_camera()],
            &points,
            &VioDegeneracyConfig::default(),
        )
        .unwrap();
        assert_eq!(result.observations, 126);
        assert!(result.position_stddev_m < 0.05, "{result:?}");
        assert!(result.position_anisotropy() < 20.0, "{result:?}");
    }

    #[test]
    fn a_distant_scene_leaves_the_position_along_the_view_free() {
        let near = vio_degeneracy(
            &Matrix3::identity(),
            &Vector3::zeros(),
            &[forward_camera()],
            &wall(3.0, 0.5),
            &VioDegeneracyConfig::default(),
        )
        .unwrap();
        let far = vio_degeneracy(
            &Matrix3::identity(),
            &Vector3::zeros(),
            &[forward_camera()],
            &wall(60.0, 0.5),
            &VioDegeneracyConfig::default(),
        )
        .unwrap();
        assert!(far.position_stddev_m > 20.0 * near.position_stddev_m);
        assert!(far.weakest_direction_stddev_m() > near.weakest_direction_stddev_m());
        // A distant planar patch confuses a sideways shift with a turn: the
        // weakest direction mixes translation and rotation.
        let translation = far.weakest_direction.fixed_rows::<3>(0).norm();
        assert!(translation > 0.3 && translation < 0.95, "{far:?}");
        // With the rotation held, the free motion is along the view: forward.
        assert!(far.weakest_translation_axis.x.abs() > 0.99, "{far:?}");
        assert!(far.translation_stddev_m > 20.0 * near.translation_stddev_m);
    }

    #[test]
    fn the_weakest_axis_is_reported_in_body_coordinates() {
        let heading = Rotation3::from_axis_angle(&Vector3::z_axis(), 0.7).into_inner();
        let position = Vector3::new(5.0, -2.0, 1.0);
        let level = vio_degeneracy(
            &Matrix3::identity(),
            &Vector3::zeros(),
            &[forward_camera()],
            &wall(20.0, 0.5),
            &VioDegeneracyConfig::default(),
        )
        .unwrap();
        let points: Vec<_> = wall(20.0, 0.5)
            .into_iter()
            .map(|(c, p)| (c, heading * p + position))
            .collect();
        let turned = vio_degeneracy(
            &heading,
            &position,
            &[forward_camera()],
            &points,
            &VioDegeneracyConfig::default(),
        )
        .unwrap();
        // The same view from a turned, shifted body: the same answer in body axes.
        assert!((level.position_stddev_m - turned.position_stddev_m).abs() < 1e-6);
        assert!(
            level
                .weakest_position_axis
                .dot(&turned.weakest_position_axis)
                .abs()
                > 1.0 - 1e-9,
            "{level:?} {turned:?}"
        );
    }

    #[test]
    fn too_few_observations_give_none() {
        let points = vec![(0, Vector3::new(3.0, 0.0, 0.0)); 3];
        assert!(vio_degeneracy(
            &Matrix3::identity(),
            &Vector3::zeros(),
            &[forward_camera()],
            &points,
            &VioDegeneracyConfig::default(),
        )
        .is_none());
    }
}
