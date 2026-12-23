//! Training configuration and the host-side helpers shared by the trainers
//! (the wgpu `trainer` module and the CUDA one in `visloc-gsplat-cuda`).
//! Needs no GPU feature.

use visloc_gsplat_core::gaussian::{Gaussian, Scene};

use crate::densify::{BrushRefineConfig, DensifyConfig, Population};

/// Training hyper-parameters.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    /// Mean learning rate at the start / end, times the scene extent.
    pub lr_mean: f32,
    pub lr_mean_final: f32,
    pub lr_quat: f32,
    pub lr_scale: f32,
    pub lr_opacity: f32,
    pub lr_sh_dc: f32,
    pub lr_sh_rest: f32,
    pub background: [f32; 3],
    pub seed: u64,
    /// Weight of the D-SSIM term (0 = pure L1).
    pub ssim_weight: f32,
    /// Compute the D-SSIM term only every this many steps (1 = every step);
    /// the other steps train on pure L1. A CPU-time knob (lavapipe).
    pub ssim_every: usize,
    /// `None` keeps the initial gaussians fixed in number.
    pub densify: Option<DensifyConfig>,
    /// brush's refine strategy instead of the Inria rule (`densify` is then
    /// ignored); see [`BrushRefineConfig`]. In this mode `lr_mean` scales
    /// with the splats' bound size (brush) rather than the camera extent.
    pub brush_refine: Option<BrushRefineConfig>,
    /// Exponential decay target of the scale learning rate (`None` keeps
    /// `lr_scale` constant, the Inria schedule).
    pub lr_scale_final: Option<f32>,
    /// Raise the evaluated SH degree by one every this many steps (Inria /
    /// brush schedule; early steps skip the higher bands). 0 evaluates the
    /// scene's full degree from the start.
    pub sh_degree_interval: usize,
    /// Weight of the depth-normal consistency loss (2DGS / PGSR style) on
    /// the renderer's geometry channels; 0 = off. Active from
    /// `normal_start` on.
    pub normal_weight: f32,
    pub normal_start: usize,
    /// Weight of the depth-prior loss `mean |D - P| / P` (relative L1 of the
    /// rendered depth channel against a per-view prior depth, e.g. LiDAR; see
    /// `shaders/depth_prior.wgsl` and `Trainer::load_depth_priors`);
    /// 0 = off. Applied on every `depth_every`-th step: the geometry
    /// channels take the device rasterizer, slower than the host one on a
    /// CPU adapter.
    pub depth_weight: f32,
    pub depth_every: usize,
    /// Weight of the depth-prior loss on LiDAR views (see
    /// `Trainer::add_lidar_views`): cameras placed at the LiDAR, with the
    /// scan as their prior and no photo. Every `lidar_every`-th step is such
    /// a step in place of a photo step (0 = never).
    pub lidar_weight: f32,
    pub lidar_every: usize,
    /// brush's auxiliary losses (see `shaders/aux_loss.wgsl`): opacity-logit
    /// and scale weights, applied with weight `aux_loss_time - t` (t = step /
    /// steps, clamped to [0, 1]). 0 = off.
    pub opac_loss_weight: f32,
    pub scale_loss_weight: f32,
    pub aux_loss_time: f32,
    /// Per-training-image affine colour transform (3x4) applied to the
    /// render before the loss (see `shaders/appearance.wgsl`); held-out
    /// views render without it.
    pub appearance: bool,
    pub appearance_lr: f32,
    /// Pull of the transforms towards identity.
    pub appearance_reg: f32,
    /// Leave out of the loss the pixels whose image alpha is below 128
    /// (masked-out content, e.g. people and cars a dataset blacked out).
    /// Images without alpha train every pixel. Off: alpha is ignored.
    pub alpha_mask: bool,
    /// Refine the training views' camera poses with the scene (see
    /// `pose_opt`): Adam on each view's pose, at most about this many
    /// radians and this times the scene extent per step. 0 = off.
    pub pose_lr: f32,
    /// Start refining poses at this step.
    pub pose_start: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 7000,
            lr_mean: 1.6e-4,
            lr_mean_final: 1.6e-6,
            lr_quat: 1e-3,
            lr_scale: 5e-3,
            lr_opacity: 5e-2,
            lr_sh_dc: 2.5e-3,
            lr_sh_rest: 2.5e-3 / 20.0,
            background: [0.0; 3],
            seed: 42,
            ssim_weight: 0.2,
            ssim_every: 1,
            densify: Some(DensifyConfig::default()),
            sh_degree_interval: 1000,
            brush_refine: None,
            lr_scale_final: None,
            normal_weight: 0.0,
            normal_start: 7000,
            depth_weight: 0.0,
            depth_every: 1,
            lidar_weight: 0.0,
            lidar_every: 0,
            opac_loss_weight: 0.0,
            scale_loss_weight: 0.0,
            aux_loss_time: 0.9,
            appearance: false,
            appearance_lr: 2e-3,
            appearance_reg: 1e-2,
            alpha_mask: false,
            pose_lr: 0.0,
            pose_start: 0,
        }
    }
}

impl TrainConfig {
    /// brush 0.3's defaults: its refine strategy, mean noise and learning
    /// rates (mean 2e-5 -> 1e-6 times the bound size, scale 1e-2 -> 6e-3,
    /// opacity 1e-2, SH DC 2e-3 with the rest / 20).
    pub fn brush_preset() -> Self {
        Self {
            lr_mean: 2e-5,
            lr_mean_final: 1e-6,
            lr_quat: 1e-3,
            lr_scale: 1e-2,
            lr_scale_final: Some(6e-3),
            lr_opacity: 1e-2,
            lr_sh_dc: 2e-3,
            lr_sh_rest: 2e-3 / 20.0,
            densify: None,
            brush_refine: Some(BrushRefineConfig::default()),
            opac_loss_weight: 1e-9,
            scale_loss_weight: 1e-8,
            ..Self::default()
        }
    }

    /// [`brush_preset`](Self::brush_preset) compressed into a short run on a
    /// small GPU (a phone's browser): `steps` in the hundreds or low
    /// thousands, at most `max_gaussians`. The population grows about ten
    /// times faster and only in the first half, in refines at every twelfth
    /// of that schedule; the learning rates are higher to match, and the mean
    /// noise is off. Tuned on one scene (ETH3D courtyard, 33 photos at 400 px,
    /// 600 steps, every 8th photo held out): 22.8 dB, against 20.1 dB for
    /// brush's own rates and growth with only its end moved.
    pub fn quick_preset(steps: usize, max_gaussians: usize) -> Self {
        Self {
            steps,
            sh_degree_interval: (steps / 4).max(1),
            lr_mean: 4e-4,
            lr_scale: 2e-2,
            lr_opacity: 5e-2,
            lr_sh_dc: 1e-2,
            lr_sh_rest: 1e-2 / 20.0,
            brush_refine: Some(BrushRefineConfig {
                refine_every: (steps / 12).max(1),
                growth_grad_threshold: 1e-5,
                growth_select_fraction: 0.5,
                growth_stop: steps / 2,
                max_gaussians,
                mean_noise_weight: 0.0,
                ..BrushRefineConfig::default()
            }),
            ..Self::brush_preset()
        }
    }

    /// Change the length of the run, the rest of the schedule in proportion:
    /// refines, the end of growth and the SH degrees (the learning rates
    /// follow `steps` themselves).
    pub fn stretch(&mut self, steps: usize) {
        let scale = steps as f64 / self.steps.max(1) as f64;
        let to = |v: usize| ((v as f64 * scale).round() as usize).max(1);
        if self.sh_degree_interval > 0 {
            self.sh_degree_interval = to(self.sh_degree_interval);
        }
        if let Some(b) = self.brush_refine.as_mut() {
            b.refine_every = to(b.refine_every);
            b.growth_stop = to(b.growth_stop);
        }
        self.steps = steps;
    }

    /// [`brush_preset`](Self::brush_preset) growing more, for the best
    /// quality on a large GPU: half the growth threshold (2e-5) and a 10M
    /// cap. On the outdoor Mip-NeRF 360 scenes (RTX 4090, three runs
    /// against two) LPIPS 0.020 lower, SSIM 0.005 higher and PSNR +0.07 dB
    /// (+0.36 dB on room), with about twice the gaussians (4-5M outdoors)
    /// and 1.5-2x the training time; see `docs/gsplat_cuda.md`.
    pub fn brush_high_quality_preset() -> Self {
        let mut cfg = Self::brush_preset();
        if let Some(b) = cfg.brush_refine.as_mut() {
            b.growth_grad_threshold = 2e-5;
            b.max_gaussians = 10_000_000;
        }
        cfg
    }
}

/// Pack RGB as RGBA8 (R in the low byte); alpha 0 marks a pixel the loss
/// leaves out (`valid` false), 255 one it trains.
pub fn pack_rgba8(rgb: &[[f32; 3]], valid: Option<&[bool]>) -> Vec<u32> {
    rgb.iter()
        .enumerate()
        .map(|(i, p)| {
            let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
            let a = if valid.is_none_or(|v| v[i]) { 255 } else { 0 };
            c(p[0]) | (c(p[1]) << 8) | (c(p[2]) << 16) | (a << 24)
        })
        .collect()
}

/// brush's bounds: the per-axis central `percentile` box of `points`;
/// returns (centre, median axis length).
pub fn central_bounds(points: &[[f32; 3]], percentile: f32) -> Option<([f32; 3], f32)> {
    if points.is_empty() {
        return None;
    }
    let mut center = [0.0f32; 3];
    let mut sizes = [0.0f32; 3];
    for k in 0..3 {
        let mut v: Vec<f32> = points
            .iter()
            .map(|p| p[k])
            .filter(|x| x.is_finite())
            .collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let lo = ((1.0 - percentile) / 2.0 * v.len() as f32) as usize;
        let hi = (((1.0 + percentile) / 2.0 * v.len() as f32) as usize).min(v.len() - 1);
        center[k] = 0.5 * (v[lo] + v[hi]);
        sizes[k] = v[hi] - v[lo];
    }
    sizes.sort_by(|a, b| a.total_cmp(b));
    Some((center, sizes[1].max(1e-6)))
}

pub fn central_bound_size(points: &[[f32; 3]], percentile: f32) -> Option<f32> {
    central_bounds(points, percentile).map(|(_, s)| s)
}

/// Gaussians from a population (the device parameter layouts).
pub fn population_to_scene(pop: &Population, degree: u32) -> Scene {
    let cpc2 = ((degree + 1) * (degree + 1)) as usize;
    let (t, o, sh) = (&pop.transforms.values, &pop.opacity.values, &pop.sh.values);
    let gaussians = (0..o.len())
        .map(|i| {
            let r = &t[i * 10..i * 10 + 10];
            let s = &sh[i * 3 * cpc2..(i + 1) * 3 * cpc2];
            Gaussian {
                mean: nalgebra::Vector3::new(r[0], r[1], r[2]),
                rotation: nalgebra::Quaternion::new(r[3], r[4], r[5], r[6]),
                scale_log: nalgebra::Vector3::new(r[7], r[8], r[9]),
                opacity_logit: o[i],
                sh_dc: [s[0], s[1], s[2]],
                sh_rest: s[3..].to_vec(),
                sh_degree: degree,
            }
        })
        .collect();
    Scene::new(gaussians, degree)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_preset_stretches_to_itself() {
        let mut cfg = TrainConfig::quick_preset(600, 60_000);
        cfg.stretch(1800);
        let want = TrainConfig::quick_preset(1800, 60_000);
        let (b, w) = (cfg.brush_refine.unwrap(), want.brush_refine.unwrap());
        assert_eq!((b.refine_every, b.growth_stop), (150, 900));
        assert_eq!(
            (b.refine_every, b.growth_stop),
            (w.refine_every, w.growth_stop)
        );
        assert_eq!(cfg.sh_degree_interval, want.sh_degree_interval);
        assert_eq!(cfg.steps, 1800);
    }

    #[test]
    fn high_quality_preset_only_grows_more() {
        let base = TrainConfig::brush_preset();
        let hq = TrainConfig::brush_high_quality_preset();
        let (b, h) = (
            base.brush_refine.as_ref().unwrap(),
            hq.brush_refine.as_ref().unwrap(),
        );
        assert_eq!(h.growth_grad_threshold, 2e-5);
        assert_eq!(h.max_gaussians, 10_000_000);
        assert_eq!(h.growth_select_fraction, b.growth_select_fraction);
        assert_eq!(h.growth_stop, b.growth_stop);
        assert_eq!(hq.lr_mean, base.lr_mean);
        assert_eq!(hq.steps, base.steps);
    }
}
