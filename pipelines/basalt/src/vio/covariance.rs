//! Covariance of the newest state from the window's own information matrix.
//!
//! The matrix is the one the solver minimizes over: the marginal prior, the
//! IMU links, the bias random walk and every landmark, linearized at the
//! solved states with the landmarks eliminated. It is rebuilt here in `f64`
//! after the step, so the solver's arithmetic is untouched.

use super::aom::WhitenedFactorRowStack;
use nalgebra::{DMatrix, Matrix3, SMatrix, Vector3};
use visloc_core::geometry::SE3;

/// Covariance of the newest navigation state, as the estimator believes it.
///
/// Every noise the configuration states is taken at its word, so a wrong
/// match or an unmodelled motion is not in it; compare it with ground truth
/// before trusting its scale.
#[derive(Debug, Clone, PartialEq)]
pub struct VioStateCovariance {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    /// Of `[δp, δθ, δv, δb_gyro, δb_accel]`: position and velocity in the
    /// odometry frame, rotation about that frame's fixed axes. Relative to
    /// where the odometry started, so it grows with all the drift since.
    pub state: SMatrix<f64, 15, 15>,
    /// The motion since the oldest frame still in the window; `None` while
    /// the newest frame is the only one.
    pub since_oldest: Option<VioMotionCovariance>,
}

impl VioStateCovariance {
    pub fn position(&self) -> Matrix3<f64> {
        self.state.fixed_view::<3, 3>(0, 0).into_owned()
    }

    /// The largest one-sigma of the position (m).
    pub fn position_stddev_m(&self) -> f64 {
        largest_stddev(&self.position())
    }

    /// The largest one-sigma of the velocity (m/s).
    pub fn velocity_stddev_m_s(&self) -> f64 {
        largest_stddev(&self.state.fixed_view::<3, 3>(6, 6).into_owned())
    }
}

/// The newest frame's position seen from an older frame of the window.
#[derive(Debug, Clone, PartialEq)]
pub struct VioMotionCovariance {
    pub reference_frame_id: u64,
    pub reference_timestamp_ns: i64,
    /// The newest body position in the reference frame's body axes (m), with
    /// the reference pose as the window has it now.
    pub translation: Vector3<f64>,
    /// Its covariance, in the same axes (m²).
    pub covariance: Matrix3<f64>,
}

impl VioMotionCovariance {
    /// The largest one-sigma of the translation (m).
    pub fn stddev_m(&self) -> f64 {
        largest_stddev(&self.covariance)
    }
}

fn largest_stddev(covariance: &Matrix3<f64>) -> f64 {
    covariance.symmetric_eigenvalues().max().max(0.0).sqrt()
}

/// `Σ JᵀJ` over the factors, each landmark eliminated from its own rows.
pub(super) fn state_information(factors: &[WhitenedFactorRowStack], dof: usize) -> DMatrix<f64> {
    let mut information = DMatrix::zeros(dof, dof);
    for factor in factors {
        let jacobian = &factor.state_jacobian;
        if jacobian.ncols() != dof {
            continue;
        }
        // Only the columns the factor touches: a landmark sees a few poses.
        let columns: Vec<usize> = (0..dof)
            .filter(|&column| jacobian.column(column).iter().any(|&value| value != 0.0))
            .collect();
        let mut rows = jacobian.select_columns(&columns);
        let landmark = &factor.landmark_jacobian;
        if landmark.ncols() > 0 && landmark.nrows() == rows.nrows() {
            // Project out the landmark's own directions. A direction the
            // observations do not determine (one view's distance) is zero
            // up to rounding and takes nothing with it.
            let svd = landmark.clone().svd(true, false);
            let largest = svd.singular_values.max();
            if let Some(basis) = svd.u {
                for (index, &value) in svd.singular_values.iter().enumerate() {
                    if value > 1e-6 * largest {
                        let direction = basis.column(index);
                        let along = direction.transpose() * &rows;
                        rows -= direction * along;
                    }
                }
            }
        }
        let block = rows.tr_mul(&rows);
        for (i, &row) in columns.iter().enumerate() {
            for (j, &column) in columns.iter().enumerate() {
                information[(row, column)] += block[(i, j)];
            }
        }
    }
    information
}

/// The covariance's columns for the state columns `wanted`, restricted to
/// their rows. `None` when the information matrix is not positive definite.
pub(super) fn marginal_covariance(
    information: &DMatrix<f64>,
    wanted: &[usize],
) -> Option<DMatrix<f64>> {
    let dof = information.nrows();
    // Positions, angles and biases differ by many orders of magnitude.
    let scale: Vec<f64> = (0..dof)
        .map(|index| information[(index, index)].sqrt().recip())
        .collect();
    if scale.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let scaled = DMatrix::from_fn(dof, dof, |row, column| {
        information[(row, column)] * scale[row] * scale[column]
    });
    let mut unit = DMatrix::zeros(dof, wanted.len());
    for (column, &row) in wanted.iter().enumerate() {
        unit[(row, column)] = scale[row];
    }
    let solved = scaled.cholesky()?.solve(&unit);
    let covariance = DMatrix::from_fn(wanted.len(), wanted.len(), |row, column| {
        solved[(wanted[row], column)] * scale[wanted[row]]
    });
    covariance
        .iter()
        .all(|value| value.is_finite())
        .then_some(covariance)
}

/// The translation from `reference` to `newest` in the reference's axes and
/// its covariance, from the joint covariance of `[δp, δθ]` of the newest and
/// then of the reference pose (Basalt's chart: `p + δp`, `Exp(δθ) R`).
pub(super) fn motion_covariance(
    newest: &SE3,
    reference: &SE3,
    joint: &SMatrix<f64, 12, 12>,
) -> (Vector3<f64>, Matrix3<f64>) {
    let to_reference = reference
        .rotation
        .to_rotation_matrix()
        .into_inner()
        .transpose();
    let offset = newest.translation - reference.translation;
    let mut jacobian = SMatrix::<f64, 3, 12>::zeros();
    jacobian
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&to_reference);
    jacobian
        .fixed_view_mut::<3, 3>(0, 6)
        .copy_from(&-to_reference);
    jacobian
        .fixed_view_mut::<3, 3>(0, 9)
        .copy_from(&(to_reference * offset.cross_matrix()));
    let covariance = jacobian * joint * jacobian.transpose();
    (
        to_reference * offset,
        (covariance + covariance.transpose()) * 0.5,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DVector, UnitQuaternion};

    fn factor(state: DMatrix<f64>, landmark: DMatrix<f64>) -> WhitenedFactorRowStack {
        let rows = state.nrows();
        WhitenedFactorRowStack::new(state, landmark, DVector::zeros(rows)).expect("rows match")
    }

    #[test]
    fn eliminating_landmarks_matches_the_full_inverse() {
        // Not a sine of a sum, whose matrix has rank two.
        let value = |row: usize, column: usize, seed: f64| {
            let phase = (row * 7 + column * 13) as f64 * 0.37 + seed;
            (phase * phase).sin()
        };
        let states: Vec<_> = (0..3)
            .map(|k| DMatrix::from_fn(8, 4, |r, c| value(r, c, k as f64)))
            .collect();
        let landmarks: Vec<_> = (0..3)
            .map(|k| DMatrix::from_fn(8, 3, |r, c| value(r, c, 10.0 + k as f64 * 1.7)))
            .collect();
        let factors: Vec<_> = states
            .iter()
            .zip(&landmarks)
            .map(|(s, l)| factor(s.clone(), l.clone()))
            .collect();
        let mut full = DMatrix::zeros(24, 4 + 9);
        for k in 0..3 {
            full.view_mut((8 * k, 0), (8, 4)).copy_from(&states[k]);
            full.view_mut((8 * k, 4 + 3 * k), (8, 3))
                .copy_from(&landmarks[k]);
        }
        let expected = full.tr_mul(&full).try_inverse().expect("invertible");
        let information = state_information(&factors, 4);
        let covariance = marginal_covariance(&information, &[1, 3]).expect("definite");
        for (i, a) in [1, 3].into_iter().enumerate() {
            for (j, b) in [1, 3].into_iter().enumerate() {
                let want = expected[(a, b)];
                assert!((covariance[(i, j)] - want).abs() < 1e-8 * expected[(a, a)].max(1.0));
            }
        }
    }

    #[test]
    fn an_undetermined_state_has_no_covariance() {
        let rows = DMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
        let information = state_information(&[factor(rows, DMatrix::zeros(1, 0))], 2);
        assert!(marginal_covariance(&information, &[0]).is_none());
    }

    #[test]
    fn motion_covariance_matches_perturbed_poses() {
        let reference = SE3::new(
            UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1),
            Vector3::new(1.0, 2.0, -0.5),
        );
        let newest = SE3::new(
            UnitQuaternion::from_euler_angles(-0.1, 0.4, 0.2),
            Vector3::new(3.0, 1.0, 0.7),
        );
        let motion = |d: &SMatrix<f64, 12, 1>| {
            let block = |i: usize| Vector3::new(d[i], d[i + 1], d[i + 2]);
            let rotation = UnitQuaternion::from_scaled_axis(block(9)) * reference.rotation;
            rotation.inverse() * (newest.translation + block(0) - reference.translation - block(6))
        };
        for axis in 0..12 {
            let mut step = SMatrix::<f64, 12, 1>::zeros();
            step[axis] = 1e-6;
            let slope = (motion(&step) - motion(&-step)) / 2e-6;
            let mut joint = SMatrix::<f64, 12, 12>::zeros();
            joint[(axis, axis)] = 1.0;
            let (translation, covariance) = motion_covariance(&newest, &reference, &joint);
            assert!((translation - motion(&SMatrix::zeros())).norm() < 1e-12);
            assert!((covariance - slope * slope.transpose()).norm() < 1e-6);
        }
    }
}
