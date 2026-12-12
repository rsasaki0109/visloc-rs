//! Editing a trained splat: crop, floater removal, rigid/similarity
//! transforms, merging and statistics.
//!
//! These are the operations a splat editor needs once training is done:
//! cut the scene down to the region of interest, drop the low-opacity or
//! oversized gaussians that float in front of the cameras ("floaters"),
//! put the scene into a chosen frame, and join several scenes into one.
//! Desktop splat studios offer them interactively; here they are plain
//! functions over a [`Scene`] (and the `gsplat_edit` example chains them
//! from the command line), so a pipeline can apply the same edit every time.
//!
//! Everything is written from the 3DGS maths in this crate. A transform
//! moves the means and the covariances, and rotates the spherical-harmonics
//! colour so a view-dependent highlight turns with the scene (see
//! [`rotate_sh`]); a uniform scale also shifts the log-scales.

use nalgebra::{DMatrix, Matrix3, UnitQuaternion, Vector3};

use crate::gaussian::{sh_rest_coeffs_per_channel, Gaussian, Scene};
use crate::sh::eval_sh_basis;

/// A region of space: an oriented box or a sphere.
#[derive(Debug, Clone, PartialEq)]
pub enum Region {
    /// A box with the given centre and half extents along its own axes;
    /// `rotation` takes the box's axes into the world frame.
    Box {
        center: Vector3<f32>,
        half_extents: Vector3<f32>,
        rotation: UnitQuaternion<f32>,
    },
    /// A ball with the given centre and radius.
    Sphere { center: Vector3<f32>, radius: f32 },
}

impl Region {
    /// An axis-aligned box from its corners (in any order).
    pub fn aabb(a: Vector3<f32>, b: Vector3<f32>) -> Self {
        Region::Box {
            center: (a + b) * 0.5,
            half_extents: (a - b).abs() * 0.5,
            rotation: UnitQuaternion::identity(),
        }
    }

    /// Whether the point lies inside (the boundary counts as inside).
    pub fn contains(&self, p: &Vector3<f32>) -> bool {
        match self {
            Region::Box {
                center,
                half_extents,
                rotation,
            } => {
                let local = rotation.inverse_transform_vector(&(p - center));
                local.x.abs() <= half_extents.x
                    && local.y.abs() <= half_extents.y
                    && local.z.abs() <= half_extents.z
            }
            Region::Sphere { center, radius } => (p - center).norm_squared() <= radius * radius,
        }
    }
}

/// Keep the gaussians whose mean is inside `region` (`keep_inside`) or
/// outside it. Returns how many were removed. The order of the rest is kept.
pub fn retain_region(scene: &mut Scene, region: &Region, keep_inside: bool) -> usize {
    let before = scene.len();
    scene
        .gaussians
        .retain(|g| region.contains(&g.mean) == keep_inside);
    before - scene.len()
}

/// Thresholds that mark a gaussian as a floater. `None` disables a test.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FloaterFilter {
    /// Remove gaussians with linear opacity below this.
    pub min_opacity: Option<f32>,
    /// Remove gaussians whose largest linear scale (one sigma) exceeds this,
    /// in the scene's units.
    pub max_scale: Option<f32>,
    /// Remove gaussians whose largest over smallest scale exceeds this: the
    /// long needles training leaves at the edge of the captured volume.
    pub max_aspect: Option<f32>,
}

impl FloaterFilter {
    /// Whether the gaussian passes every enabled test. Non-finite values
    /// never pass.
    pub fn keeps(&self, g: &Gaussian) -> bool {
        let s = g.scale();
        let o = g.opacity();
        if !(o.is_finite()
            && s.iter().all(|v| v.is_finite())
            && g.mean.iter().all(|v| v.is_finite()))
        {
            return false;
        }
        if self.min_opacity.is_some_and(|t| o < t) {
            return false;
        }
        let (lo, hi) = (s.min(), s.max());
        if self.max_scale.is_some_and(|t| hi > t) {
            return false;
        }
        if self
            .max_aspect
            .is_some_and(|t| hi > t * lo.max(f32::MIN_POSITIVE))
        {
            return false;
        }
        true
    }
}

/// Remove the gaussians that fail `filter`. Returns how many were removed.
pub fn remove_floaters(scene: &mut Scene, filter: &FloaterFilter) -> usize {
    let before = scene.len();
    scene.gaussians.retain(|g| filter.keeps(g));
    before - scene.len()
}

/// A similarity transform `x -> s R x + t` applied to a whole scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity {
    pub scale: f32,
    pub rotation: UnitQuaternion<f32>,
    pub translation: Vector3<f32>,
}

impl Default for Similarity {
    fn default() -> Self {
        Self {
            scale: 1.0,
            rotation: UnitQuaternion::identity(),
            translation: Vector3::zeros(),
        }
    }
}

impl Similarity {
    /// `other` applied after `self`.
    pub fn then(&self, other: &Similarity) -> Similarity {
        Similarity {
            scale: other.scale * self.scale,
            rotation: other.rotation * self.rotation,
            translation: other.scale * (other.rotation * self.translation) + other.translation,
        }
    }

    /// Where a point goes.
    pub fn apply_point(&self, p: &Vector3<f32>) -> Vector3<f32> {
        self.scale * (self.rotation * p) + self.translation
    }
}

/// Apply a similarity transform to every gaussian: the means move, each
/// gaussian's rotation is pre-multiplied by `R`, the log-scales shift by
/// `ln s`, and the SH colour is rotated with [`rotate_sh`].
///
/// # Panics
///
/// If the scale is not finite and positive (a mirror is not a rotation and
/// would need the gaussians' handedness flipped).
pub fn transform(scene: &mut Scene, sim: &Similarity) {
    assert!(
        sim.scale.is_finite() && sim.scale > 0.0,
        "similarity scale must be finite and positive, got {}",
        sim.scale
    );
    let ln_s = sim.scale.ln();
    let sh_rot = ShRotation::new(scene.sh_degree, &sim.rotation);
    for g in &mut scene.gaussians {
        g.mean = sim.apply_point(&g.mean);
        g.scale_log.add_scalar_mut(ln_s);
        let q = sim.rotation.into_inner() * g.unit_rotation();
        g.rotation = q;
        sh_rot.apply(g);
    }
}

/// Per-band rotation matrices for real spherical-harmonics coefficients.
///
/// A view-dependent colour `c(d) = sum_k f_k Y_k(d)` seen after the scene is
/// rotated by `R` must equal the old colour in the old direction:
/// `c'(d) = c(R^T d)`. Each band `l` is closed under rotation, so the new
/// coefficients are `f'_l = D_l f_l` with a `(2l+1)`-square matrix `D_l`.
/// It is found here by least squares from the basis itself: at sample
/// directions `d_i`, `Y_l(d_i) . f'_l = Y_l(R^T d_i) . f_l`, so with
/// `A = [Y_l(d_i)]` and `B = [Y_l(R^T d_i)]`, `D_l = A^+ B` (exact up to
/// rounding, since both sides lie in the band's span). This needs no
/// Wigner-D recurrences and matches [`eval_sh_basis`]'s sign and order
/// conventions by construction.
#[derive(Debug, Clone)]
pub struct ShRotation {
    degree: u32,
    /// `bands[l - 1]` is `D_l`, `(2l+1)` square.
    bands: Vec<DMatrix<f64>>,
}

impl ShRotation {
    /// The matrices for `rotation` up to `degree` (0..=3).
    pub fn new(degree: u32, rotation: &UnitQuaternion<f32>) -> Self {
        let r_inv: Matrix3<f32> = rotation.inverse().to_rotation_matrix().into_inner();
        let dirs = sample_directions(32);
        let mut bands = Vec::new();
        for l in 1..=degree {
            let lo = (l * l) as usize;
            let n = (2 * l + 1) as usize;
            let mut a = DMatrix::<f64>::zeros(dirs.len(), n);
            let mut b = DMatrix::<f64>::zeros(dirs.len(), n);
            for (i, d) in dirs.iter().enumerate() {
                let ya = eval_sh_basis(l, *d);
                let yb = eval_sh_basis(l, r_inv * d);
                for k in 0..n {
                    a[(i, k)] = ya[lo + k] as f64;
                    b[(i, k)] = yb[lo + k] as f64;
                }
            }
            // a * D = b  =>  D = a^+ b.
            let d = a
                .svd(true, true)
                .solve(&b, 1e-12)
                .expect("SVD of the SH basis samples");
            bands.push(d);
        }
        Self { degree, bands }
    }

    /// Rotate one gaussian's `sh_rest` in place. Coefficients above this
    /// rotation's degree are left as they are.
    pub fn apply(&self, g: &mut Gaussian) {
        let per = sh_rest_coeffs_per_channel(g.sh_degree);
        if per == 0 || g.sh_rest.len() != 3 * per {
            return;
        }
        let degree = self.degree.min(g.sh_degree);
        for c in 0..3 {
            let ch = &mut g.sh_rest[c * per..(c + 1) * per];
            for l in 1..=degree {
                // Band l occupies rest indices l^2 - 1 .. (l+1)^2 - 1.
                let lo = (l * l - 1) as usize;
                let n = (2 * l + 1) as usize;
                let d = &self.bands[(l - 1) as usize];
                let old: Vec<f64> = ch[lo..lo + n].iter().map(|&v| v as f64).collect();
                for (r, out) in ch[lo..lo + n].iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (k, o) in old.iter().enumerate() {
                        acc += d[(r, k)] * o;
                    }
                    *out = acc as f32;
                }
            }
        }
    }
}

/// Rotate one gaussian's SH colour by `rotation` (see [`ShRotation`]).
/// For many gaussians build one [`ShRotation`] and reuse it.
pub fn rotate_sh(g: &mut Gaussian, rotation: &UnitQuaternion<f32>) {
    ShRotation::new(g.sh_degree, rotation).apply(g);
}

/// Deterministic, well-spread unit directions (a Fibonacci sphere).
fn sample_directions(n: usize) -> Vec<Vector3<f32>> {
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = golden * i as f32;
            Vector3::new(r * phi.cos(), r * phi.sin(), z)
        })
        .collect()
}

/// Change every gaussian's SH degree: dropping bands truncates, adding
/// bands pads them with zeros (the colour is unchanged).
pub fn set_sh_degree(scene: &mut Scene, degree: u32) {
    let new_per = sh_rest_coeffs_per_channel(degree);
    for g in &mut scene.gaussians {
        let old_per = sh_rest_coeffs_per_channel(g.sh_degree);
        let mut rest = vec![0.0f32; 3 * new_per];
        if g.sh_rest.len() == 3 * old_per {
            for c in 0..3 {
                let k = old_per.min(new_per);
                rest[c * new_per..c * new_per + k]
                    .copy_from_slice(&g.sh_rest[c * old_per..c * old_per + k]);
            }
        }
        g.sh_rest = rest;
        g.sh_degree = degree;
    }
    scene.sh_degree = degree;
}

/// Join scenes into one. Gaussians keep their order, scene by scene; scenes
/// with a lower SH degree are padded with zero bands to the highest one, so
/// no colour changes.
pub fn merge(scenes: impl IntoIterator<Item = Scene>) -> Scene {
    let scenes: Vec<Scene> = scenes.into_iter().collect();
    let degree = scenes.iter().map(|s| s.sh_degree).max().unwrap_or(0);
    let mut out = Scene::new(Vec::new(), degree);
    for mut s in scenes {
        if s.sh_degree != degree {
            set_sh_degree(&mut s, degree);
        }
        out.gaussians.append(&mut s.gaussians);
    }
    out
}

/// A histogram over `[lo, hi]` with equal-width bins; values outside are
/// counted in the first or last bin.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub lo: f32,
    pub hi: f32,
    pub counts: Vec<usize>,
}

impl Histogram {
    fn of(values: &[f32], lo: f32, hi: f32, bins: usize) -> Self {
        let mut counts = vec![0usize; bins.max(1)];
        let n = counts.len();
        let width = (hi - lo).max(f32::MIN_POSITIVE);
        for &v in values.iter().filter(|v| v.is_finite()) {
            let b = (((v - lo) / width) * n as f32).floor();
            counts[(b.max(0.0) as usize).min(n - 1)] += 1;
        }
        Self { lo, hi, counts }
    }
}

/// What a scene holds, for choosing crop and floater thresholds.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneStats {
    pub count: usize,
    pub sh_degree: u32,
    /// Axis-aligned bounds of the means.
    pub bounds: Option<(Vector3<f32>, Vector3<f32>)>,
    /// The 1st and 99th percentile of the means per axis: the bounds
    /// without the far floaters, a starting crop box.
    pub robust_bounds: Option<(Vector3<f32>, Vector3<f32>)>,
    /// Linear opacity in ten bins over `[0, 1]`.
    pub opacity: Histogram,
    /// log10 of the largest linear scale, ten bins between its 1st and
    /// 99.9th percentile.
    pub log10_max_scale: Histogram,
    /// Opacity percentiles 1, 10, 50, 90, 99.
    pub opacity_percentiles: [f32; 5],
    /// Largest-scale percentiles 1, 10, 50, 90, 99.
    pub max_scale_percentiles: [f32; 5],
}

const PERCENTILES: [f32; 5] = [0.01, 0.10, 0.50, 0.90, 0.99];

/// Statistics of a scene (see [`SceneStats`]).
pub fn stats(scene: &Scene) -> SceneStats {
    let finite: Vec<&Gaussian> = scene
        .gaussians
        .iter()
        .filter(|g| g.mean.iter().all(|v| v.is_finite()))
        .collect();
    let mut opacity: Vec<f32> = finite.iter().map(|g| g.opacity()).collect();
    let mut max_scale: Vec<f32> = finite.iter().map(|g| g.scale().max()).collect();
    opacity.sort_by(f32::total_cmp);
    max_scale.sort_by(f32::total_cmp);
    let pct = |v: &[f32], q: f32| -> f32 {
        if v.is_empty() {
            f32::NAN
        } else {
            v[((v.len() - 1) as f32 * q).round() as usize]
        }
    };
    let robust_bounds = if finite.is_empty() {
        None
    } else {
        let mut lo = Vector3::zeros();
        let mut hi = Vector3::zeros();
        for axis in 0..3 {
            let mut v: Vec<f32> = finite.iter().map(|g| g.mean[axis]).collect();
            v.sort_by(f32::total_cmp);
            lo[axis] = pct(&v, 0.01);
            hi[axis] = pct(&v, 0.99);
        }
        Some((lo, hi))
    };
    let log_scale: Vec<f32> = max_scale.iter().map(|s| s.max(1e-30).log10()).collect();
    let (ls_lo, ls_hi) = if log_scale.is_empty() {
        (0.0, 1.0)
    } else {
        (pct(&log_scale, 0.01), pct(&log_scale, 0.999))
    };
    SceneStats {
        count: scene.len(),
        sh_degree: scene.sh_degree,
        bounds: scene.bounds(),
        robust_bounds,
        opacity: Histogram::of(&opacity, 0.0, 1.0, 10),
        log10_max_scale: Histogram::of(&log_scale, ls_lo, ls_hi, 10),
        opacity_percentiles: PERCENTILES.map(|q| pct(&opacity, q)),
        max_scale_percentiles: PERCENTILES.map(|q| pct(&max_scale, q)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sh::eval_sh_color;
    use nalgebra::Quaternion;

    fn gaussian(mean: [f32; 3], scale: [f32; 3], opacity: f32, degree: u32) -> Gaussian {
        let per = sh_rest_coeffs_per_channel(degree);
        Gaussian {
            mean: Vector3::from(mean),
            scale_log: Vector3::from(scale).map(f32::ln),
            rotation: Quaternion::new(0.9, 0.1, -0.3, 0.2),
            opacity_logit: (opacity / (1.0 - opacity)).ln(),
            sh_dc: [0.3, -0.2, 0.1],
            sh_rest: (0..3 * per)
                .map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.07)
                .collect(),
            sh_degree: degree,
        }
    }

    #[test]
    fn box_and_sphere_regions() {
        let mut scene = Scene::new(
            vec![
                gaussian([0.0, 0.0, 0.0], [0.1; 3], 0.9, 0),
                gaussian([2.0, 0.0, 0.0], [0.1; 3], 0.9, 0),
                gaussian([0.0, 0.9, 0.0], [0.1; 3], 0.9, 0),
            ],
            0,
        );
        let sphere = Region::Sphere {
            center: Vector3::zeros(),
            radius: 1.0,
        };
        assert_eq!(retain_region(&mut scene.clone(), &sphere, false), 2);
        // A box 2 long in x, 0.5 in y, turned 90° about z: now long in y.
        let turned = Region::Box {
            center: Vector3::zeros(),
            half_extents: Vector3::new(1.0, 0.25, 0.25),
            rotation: UnitQuaternion::from_axis_angle(
                &Vector3::z_axis(),
                std::f32::consts::FRAC_PI_2,
            ),
        };
        assert_eq!(retain_region(&mut scene, &turned, true), 1);
        assert_eq!(scene.len(), 2);
        assert_eq!(scene.gaussians[1].mean.y, 0.9);
        let aabb = Region::aabb(Vector3::new(3.0, 1.0, 1.0), Vector3::new(1.0, -1.0, -1.0));
        assert!(aabb.contains(&Vector3::new(2.0, 0.0, 0.0)));
        assert!(!aabb.contains(&Vector3::new(0.5, 0.0, 0.0)));
    }

    #[test]
    fn floater_filter_thresholds() {
        let mut scene = Scene::new(
            vec![
                gaussian([0.0; 3], [0.1; 3], 0.9, 0),
                gaussian([0.0; 3], [0.1; 3], 0.01, 0),
                gaussian([0.0; 3], [5.0, 0.1, 0.1], 0.9, 0),
                gaussian([0.0; 3], [0.5, 0.001, 0.4], 0.9, 0),
                gaussian([f32::NAN, 0.0, 0.0], [0.1; 3], 0.9, 0),
            ],
            0,
        );
        let f = FloaterFilter {
            min_opacity: Some(0.05),
            max_scale: Some(1.0),
            max_aspect: Some(100.0),
        };
        assert_eq!(remove_floaters(&mut scene, &f), 4);
        assert_eq!(scene.len(), 1);
        assert!((scene.gaussians[0].scale().x - 0.1).abs() < 1e-6);
        // With every test off only the non-finite one goes.
        let mut all = Scene::new(vec![gaussian([f32::NAN, 0.0, 0.0], [0.1; 3], 0.9, 0)], 0);
        assert_eq!(remove_floaters(&mut all, &FloaterFilter::default()), 1);
    }

    /// The SH colour seen along `R d` after the rotation equals the colour
    /// seen along `d` before, for every degree.
    #[test]
    fn sh_rotation_turns_the_colour_with_the_scene() {
        let rotation = UnitQuaternion::from_euler_angles(0.4, -1.1, 2.3);
        for degree in 0..=3 {
            let g = gaussian([0.0; 3], [0.1; 3], 0.5, degree);
            let mut turned = g.clone();
            rotate_sh(&mut turned, &rotation);
            for d in sample_directions(50) {
                let mut before = [0.0; 3];
                let mut after = [0.0; 3];
                eval_sh_color(degree, d, &g.sh_dc, &g.sh_rest, &mut before);
                eval_sh_color(
                    degree,
                    rotation * d,
                    &turned.sh_dc,
                    &turned.sh_rest,
                    &mut after,
                );
                for c in 0..3 {
                    assert!(
                        (before[c] - after[c]).abs() < 1e-4,
                        "degree {degree}: {before:?} vs {after:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn transform_moves_means_covariances_and_composes() {
        let mut scene = Scene::new(vec![gaussian([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], 0.5, 3)], 3);
        let a = Similarity {
            scale: 2.0,
            rotation: UnitQuaternion::from_euler_angles(0.3, 0.2, 0.1),
            translation: Vector3::new(1.0, 0.0, -1.0),
        };
        let b = Similarity {
            scale: 0.5,
            rotation: UnitQuaternion::from_euler_angles(-0.7, 0.0, 1.2),
            translation: Vector3::new(0.0, 4.0, 0.0),
        };
        let g0 = scene.gaussians[0].clone();
        let cov = |g: &Gaussian| {
            let r = UnitQuaternion::from_quaternion(g.unit_rotation()).to_rotation_matrix();
            let s = Matrix3::from_diagonal(&g.scale().map(|v| v * v));
            r.matrix() * s * r.matrix().transpose()
        };
        let mut once = scene.clone();
        transform(&mut once, &a.then(&b));
        transform(&mut scene, &a);
        transform(&mut scene, &b);
        let (g1, g2) = (&scene.gaussians[0], &once.gaussians[0]);
        assert!((g1.mean - g2.mean).norm() < 1e-4);
        assert!((g1.mean - a.then(&b).apply_point(&g0.mean)).norm() < 1e-4);
        // Σ' = s² R Σ Rᵀ.
        let r = a.then(&b).rotation.to_rotation_matrix();
        let expected = r.matrix() * cov(&g0) * r.matrix().transpose();
        assert!((cov(g1) - expected).norm() < 1e-5);
        for (x, y) in g1.sh_rest.iter().zip(&g2.sh_rest) {
            assert!((x - y).abs() < 1e-4);
        }
    }

    #[test]
    fn merge_pads_sh_and_keeps_order() {
        let a = Scene::new(vec![gaussian([0.0; 3], [0.1; 3], 0.5, 0)], 0);
        let b = Scene::new(vec![gaussian([1.0; 3], [0.1; 3], 0.5, 2)], 2);
        let m = merge([a.clone(), b]);
        assert_eq!(m.sh_degree, 2);
        assert_eq!(m.len(), 2);
        assert!(m.gaussians.iter().all(|g| g.sh_is_consistent()));
        assert_eq!(m.gaussians[0].mean, a.gaussians[0].mean);
        assert!(m.gaussians[0].sh_rest.iter().all(|&v| v == 0.0));
        let mut t = m.clone();
        set_sh_degree(&mut t, 1);
        assert_eq!(t.gaussians[1].sh_rest.len(), 9);
        assert_eq!(t.gaussians[1].sh_rest[3], m.gaussians[1].sh_rest[8]);
    }

    #[test]
    fn stats_percentiles_and_histograms() {
        let gs: Vec<Gaussian> = (0..100)
            .map(|i| {
                gaussian(
                    [i as f32, 0.0, 0.0],
                    [0.01 * (i + 1) as f32; 3],
                    (i as f32 + 0.5) / 100.0,
                    0,
                )
            })
            .collect();
        let s = stats(&Scene::new(gs, 0));
        assert_eq!(s.count, 100);
        assert_eq!(s.opacity.counts.iter().sum::<usize>(), 100);
        assert!(s.opacity.counts.iter().all(|&c| c == 10));
        let (lo, hi) = s.robust_bounds.unwrap();
        assert_eq!((lo.x, hi.x), (1.0, 98.0));
        assert!((s.opacity_percentiles[2] - 0.505).abs() < 0.02);
        assert!((s.max_scale_percentiles[4] - 0.99).abs() < 0.02);
    }
}
