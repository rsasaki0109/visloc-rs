//! Held-out views at reference poses: what a robot or simulator sees.
//!
//! A splat's usual score renders each held-out view at the pose the same
//! pose source gave it. The trainer fits the scene to those poses, errors and
//! all, so that score barely depends on how good the poses are: in a KITTI
//! test the splats trained on LiDAR-inertial, visual-inertial and
//! camera-only SfM poses all scored about 19 dB this way, while their
//! trajectories were 0.23 m to 23 m off.
//!
//! A robot localizing in the map, or a simulator rendering where the robot
//! really is, asks for the view at the *true* pose. [`map_reference_views`]
//! takes reference poses for the same images (GNSS/INS, motion capture, ...;
//! any frame and scale), fits one similarity transform from the reference
//! frame to the splat's frame on the camera centres of the **training**
//! views only, and moves every held-out view to its reference pose in the
//! splat's frame. Rendering those scores the map as it will be used.

use std::collections::HashMap;

use nalgebra::{Matrix3, Vector3};
use visloc_gsplat_core::camera::CameraView;

use crate::dataset::View;

/// A similarity transform `x -> scale * rotation * x + translation`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sim3 {
    pub scale: f64,
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
}

impl Sim3 {
    pub fn apply(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.scale * (self.rotation * p) + self.translation
    }
}

/// Umeyama's least-squares similarity from `src` onto `dst`; `None` for
/// fewer than three pairs or a source with no spread.
pub fn umeyama_sim3(src: &[Vector3<f64>], dst: &[Vector3<f64>]) -> Option<Sim3> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    let mu_s = src.iter().sum::<Vector3<f64>>() / n as f64;
    let mu_d = dst.iter().sum::<Vector3<f64>>() / n as f64;
    let mut cov = Matrix3::<f64>::zeros();
    let mut var_s = 0.0;
    for (s, d) in src.iter().zip(dst) {
        let (ds, dd) = (s - mu_s, d - mu_d);
        cov += dd * ds.transpose();
        var_s += ds.norm_squared();
    }
    cov /= n as f64;
    var_s /= n as f64;
    if var_s <= f64::EPSILON {
        return None;
    }
    let svd = cov.svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let mut d = Matrix3::<f64>::identity();
    if (u * vt).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let rotation = u * d * vt;
    let scale = (svd.singular_values.component_mul(&d.diagonal())).sum() / var_s;
    let translation = mu_d - scale * (rotation * mu_s);
    Some(Sim3 {
        scale,
        rotation,
        translation,
    })
}

/// A camera's centre in the world, `-R^T t`.
pub fn camera_centre(view: &CameraView) -> Vector3<f64> {
    let r = view.rotation.cast::<f64>();
    -(r.transpose() * view.translation.cast::<f64>())
}

/// `reference` (a world-to-camera pose in the reference frame) moved into
/// the splat's frame by `sim`, with `intrinsics`' camera.
pub fn map_view(sim: &Sim3, reference: &CameraView, intrinsics: &CameraView) -> CameraView {
    let r_ref = reference.rotation.cast::<f64>();
    let centre = sim.apply(&camera_centre(reference));
    // camera-to-world turns with the frame; world-to-camera is its transpose.
    let rotation = r_ref * sim.rotation.transpose();
    let translation = -(rotation * centre);
    CameraView::new(
        rotation.cast::<f32>(),
        translation.cast::<f32>(),
        intrinsics.camera,
    )
}

/// What [`map_reference_views`] fitted.
#[derive(Debug, Clone)]
pub struct ReferenceFit {
    /// Reference frame -> splat frame.
    pub sim: Sim3,
    /// Training views used for the fit.
    pub fitted: usize,
    /// RMSE of the training camera centres after the fit, in reference
    /// units (metres for GNSS/INS): how far the pose source's trajectory is
    /// from the reference beyond one global similarity.
    pub train_rmse: f64,
    /// Each held-out view at its reference pose, in the splat's frame and
    /// order of `eval`; `None` where the reference has no such image.
    pub eval: Vec<Option<View>>,
}

/// Fit reference -> splat on `train`'s camera centres (names matched in
/// `reference`) and move every `eval` view to its reference pose. `None`
/// when fewer than three training views are in the reference.
pub fn map_reference_views(
    train: &[View],
    eval: &[View],
    reference: &[View],
) -> Option<ReferenceFit> {
    let by_name: HashMap<&str, &View> = reference.iter().map(|v| (v.name.as_str(), v)).collect();
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    for v in train {
        if let Some(r) = by_name.get(v.name.as_str()) {
            src.push(camera_centre(&r.camera));
            dst.push(camera_centre(&v.camera));
        }
    }
    let sim = umeyama_sim3(&src, &dst)?;
    let sq: f64 = src
        .iter()
        .zip(&dst)
        .map(|(s, d)| (sim.apply(s) - d).norm_squared())
        .sum();
    // Residuals are in the splat's units; divide by the scale for the
    // reference's.
    let train_rmse = (sq / src.len() as f64).sqrt() / sim.scale;
    let eval = eval
        .iter()
        .map(|v| {
            by_name.get(v.name.as_str()).map(|r| View {
                name: v.name.clone(),
                image_path: v.image_path.clone(),
                camera: map_view(&sim, &r.camera, &v.camera),
            })
        })
        .collect();
    Some(ReferenceFit {
        sim,
        fitted: src.len(),
        train_rmse,
        eval,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Rotation3;
    use visloc_gsplat_core::camera::PinholeCamera;

    fn view(name: &str, rot: Matrix3<f64>, centre: Vector3<f64>) -> View {
        let t = -(rot * centre);
        View {
            name: name.into(),
            image_path: name.into(),
            camera: CameraView::new(
                rot.cast(),
                t.cast(),
                PinholeCamera::new(64, 48, 50.0, 50.0, 32.0, 24.0),
            ),
        }
    }

    #[test]
    fn umeyama_recovers_a_similarity() {
        let rot = *Rotation3::from_euler_angles(0.3, -0.2, 1.1).matrix();
        let sim = Sim3 {
            scale: 0.07,
            rotation: rot,
            translation: Vector3::new(4.0, -2.0, 0.5),
        };
        let src: Vec<_> = (0..20)
            .map(|i| {
                let f = i as f64;
                Vector3::new(f, (f * 0.7).sin() * 5.0, (f * 0.3).cos())
            })
            .collect();
        let dst: Vec<_> = src.iter().map(|p| sim.apply(p)).collect();
        let fit = umeyama_sim3(&src, &dst).unwrap();
        assert!((fit.scale - 0.07).abs() < 1e-9);
        assert!((fit.rotation - rot).norm() < 1e-9);
        assert!((fit.translation - sim.translation).norm() < 1e-9);
    }

    #[test]
    fn reference_views_land_on_the_splat_frame_poses() {
        // The splat frame is the reference frame scaled, turned and moved:
        // mapped reference poses must equal the splat-frame poses exactly.
        let frame_rot = *Rotation3::from_euler_angles(0.1, 0.2, -0.7).matrix();
        let to_splat = Sim3 {
            scale: 3.0,
            rotation: frame_rot,
            translation: Vector3::new(1.0, 2.0, 3.0),
        };
        let (mut splat, mut reference) = (Vec::new(), Vec::new());
        for i in 0..12 {
            let f = i as f64;
            let r_ref = *Rotation3::from_euler_angles(0.0, 0.1 * f, 0.05 * f).matrix();
            let c_ref = Vector3::new(f, 0.3 * f * f, (f * 0.5).sin());
            reference.push(view(&format!("{i:02}.png"), r_ref, c_ref));
            // camera-to-world turns with the frame.
            let r_splat = r_ref * frame_rot.transpose();
            splat.push(view(
                &format!("{i:02}.png"),
                r_splat,
                to_splat.apply(&c_ref),
            ));
        }
        let eval: Vec<View> = splat.iter().step_by(4).cloned().collect();
        let train: Vec<View> = splat
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 4 != 0)
            .map(|(_, v)| v.clone())
            .collect();
        let fit = map_reference_views(&train, &eval, &reference).unwrap();
        assert_eq!(fit.fitted, train.len());
        assert!(fit.train_rmse < 1e-4);
        assert!((fit.sim.scale - 3.0).abs() < 1e-5);
        for (want, got) in eval.iter().zip(&fit.eval) {
            let got = got.as_ref().unwrap();
            assert!((got.camera.rotation - want.camera.rotation).norm() < 1e-4);
            assert!((got.camera.translation - want.camera.translation).norm() < 1e-3);
        }
    }

    #[test]
    fn missing_reference_images_are_none() {
        let r = Matrix3::identity();
        let train: Vec<View> = (0..4)
            .map(|i| {
                view(
                    &format!("{i}.png"),
                    r,
                    Vector3::new(i as f64, (i * i) as f64, 0.0),
                )
            })
            .collect();
        let eval = vec![view("x.png", r, Vector3::zeros())];
        let fit = map_reference_views(&train, &eval, &train).unwrap();
        assert!(fit.eval[0].is_none());
        assert!(map_reference_views(&train[..2], &eval, &train).is_none());
    }
}
