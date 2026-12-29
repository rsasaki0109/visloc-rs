//! Camera-pose refinement during training, from the gaussians' mean
//! gradients.
//!
//! A render depends on a gaussian's mean only through its camera-space
//! position `p = R mu + t`. Nudging the world-to-camera pose by a small
//! `(rho, phi)` on the left (`p' = Exp(phi) p + rho`) moves every `p` the
//! same way moving each mean by `R^T (phi x p + rho)` would. So, with
//! `g_i = dL/dmu_i` from the backward pass and `h_i = R g_i`,
//!
//! ```text
//! dL/drho = sum_i h_i        dL/dphi = sum_i p_i x h_i
//! ```
//!
//! This is the pose gradient through the means. A covariance also turns
//! with the camera, and SH colours depend on the view direction; this
//! gradient leaves those out, as several pose-refining 3DGS trainers do.
//!
//! Each training view keeps its own Adam state. A step moves at most about
//! `lr` radians and `lr * extent` in translation.

use nalgebra::{Matrix3, Rotation3, Vector3};
use visloc_gsplat_core::camera::CameraView;

/// The pose gradient `(dL/drho, dL/dphi)` of `view` from the packed
/// transforms (`stride` floats per gaussian, the mean first) and their
/// gradients.
pub fn pose_gradient(
    view: &CameraView,
    transforms: &[f32],
    grads: &[f32],
    stride: usize,
) -> (Vector3<f64>, Vector3<f64>) {
    let r = view.rotation.cast::<f64>();
    let t = view.translation.cast::<f64>();
    let (mut g_rho, mut g_phi) = (Vector3::zeros(), Vector3::zeros());
    for (m, g) in transforms
        .chunks_exact(stride)
        .zip(grads.chunks_exact(stride))
    {
        if g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0 {
            continue;
        }
        let mu = Vector3::new(m[0] as f64, m[1] as f64, m[2] as f64);
        let h = r * Vector3::new(g[0] as f64, g[1] as f64, g[2] as f64);
        let p = r * mu + t;
        g_rho += h;
        g_phi += p.cross(&h);
    }
    (g_rho, g_phi)
}

/// `view` moved by `(rho, phi)` on the left: `p' = Exp(phi) p + rho`.
pub fn apply_delta(view: &CameraView, rho: Vector3<f64>, phi: Vector3<f64>) -> CameraView {
    let d: Matrix3<f64> = *Rotation3::new(phi).matrix();
    let r = d * view.rotation.cast::<f64>();
    let t = d * view.translation.cast::<f64>() + rho;
    // Keep R orthonormal in f32.
    let r = Rotation3::from_matrix(&r).into_inner();
    CameraView::new(r.cast(), t.cast(), view.camera)
}

/// Adam on one view's 6-vector `(rho, phi)`.
#[derive(Debug, Clone, Default)]
pub struct PoseAdam {
    m: [f64; 6],
    v: [f64; 6],
    steps: u32,
}

impl PoseAdam {
    /// One Adam step for gradient `(g_rho, g_phi)`; returns the update
    /// `(rho, phi)` to apply (already negated), with learning rates
    /// `lr_t` (translation) and `lr_r` (rotation).
    pub fn step(
        &mut self,
        g_rho: Vector3<f64>,
        g_phi: Vector3<f64>,
        lr_t: f64,
        lr_r: f64,
    ) -> (Vector3<f64>, Vector3<f64>) {
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-12f64);
        self.steps += 1;
        let k = self.steps as i32;
        let g = [g_rho.x, g_rho.y, g_rho.z, g_phi.x, g_phi.y, g_phi.z];
        let mut d = [0.0f64; 6];
        for i in 0..6 {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = self.m[i] / (1.0 - b1.powi(k));
            let vh = self.v[i] / (1.0 - b2.powi(k));
            let lr = if i < 3 { lr_t } else { lr_r };
            d[i] = -lr * mh / (vh.sqrt() + eps);
        }
        (
            Vector3::new(d[0], d[1], d[2]),
            Vector3::new(d[3], d[4], d[5]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use visloc_gsplat_core::camera::PinholeCamera;

    /// A loss through the camera-space means only: `L = sum_i w_i . p_i`.
    fn loss(view: &CameraView, means: &[Vector3<f64>], w: &[Vector3<f64>]) -> f64 {
        let r = view.rotation.cast::<f64>();
        let t = view.translation.cast::<f64>();
        means.iter().zip(w).map(|(m, w)| w.dot(&(r * m + t))).sum()
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let view = CameraView::new(
            *Rotation3::from_euler_angles(0.2, -0.4, 0.9).matrix(),
            Vector3::new(0.5, -1.0, 2.0),
            PinholeCamera::new(64, 48, 50.0, 50.0, 32.0, 24.0),
        );
        let means: Vec<Vector3<f64>> = (0..7)
            .map(|i| {
                let f = i as f64;
                Vector3::new(f.sin() * 3.0, f * 0.5 - 1.0, 4.0 + f.cos())
            })
            .collect();
        let w: Vec<Vector3<f64>> = (0..7)
            .map(|i| {
                let f = i as f64;
                Vector3::new(0.3 * f - 1.0, (2.0 * f).cos(), 0.1 * f)
            })
            .collect();
        // dL/dmu_i = R^T w_i, packed with stride 10 like the trainer's.
        let r = view.rotation.cast::<f64>();
        let mut transforms = Vec::new();
        let mut grads = Vec::new();
        for (m, wi) in means.iter().zip(&w) {
            let g = r.transpose() * wi;
            transforms.extend([m.x as f32, m.y as f32, m.z as f32]);
            transforms.extend([0.0f32; 7]);
            grads.extend([g.x as f32, g.y as f32, g.z as f32]);
            grads.extend([0.0f32; 7]);
        }
        let (g_rho, g_phi) = pose_gradient(&view, &transforms, &grads, 10);
        let h = 1e-3;
        for k in 0..6 {
            let mut e = [0.0f64; 6];
            e[k] = h;
            let plus = apply_delta(
                &view,
                Vector3::new(e[0], e[1], e[2]),
                Vector3::new(e[3], e[4], e[5]),
            );
            e[k] = -h;
            let minus = apply_delta(
                &view,
                Vector3::new(e[0], e[1], e[2]),
                Vector3::new(e[3], e[4], e[5]),
            );
            let fd = (loss(&plus, &means, &w) - loss(&minus, &means, &w)) / (2.0 * h);
            let an = if k < 3 { g_rho[k] } else { g_phi[k - 3] };
            assert!(
                (fd - an).abs() < 1e-2 * (1.0 + an.abs()),
                "k {k}: fd {fd} an {an}"
            );
        }
    }

    #[test]
    fn adam_steps_against_the_gradient() {
        let mut a = PoseAdam::default();
        let (rho, phi) = a.step(
            Vector3::new(2.0, -1.0, 0.0),
            Vector3::new(0.0, 0.0, 5.0),
            0.1,
            0.01,
        );
        assert!(rho.x < 0.0 && rho.y > 0.0 && rho.z == 0.0);
        assert!((rho.x + 0.1).abs() < 1e-6);
        assert!((phi.z + 0.01).abs() < 1e-6);
    }
}
