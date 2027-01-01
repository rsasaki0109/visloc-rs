//! GPU trainer: render -> loss gradient -> backward -> Adam, all on the
//! device, with no per-step image transfer, plus Inria-style adaptive density
//! control every `densify.interval` steps (on the host, see [`crate::densify`]).
//!
//! Loss is `(1 - ssim_weight) * L1 + ssim_weight * (1 - SSIM)` (the Inria
//! loss); per-group Adam learning rates follow the Inria defaults (the mean's
//! rate is scaled by the scene extent and decays exponentially).

use visloc_gsplat_core::camera::{CameraView, PinholeCamera};
use visloc_gsplat_core::cpu_render::Image;
use visloc_gsplat_core::gaussian::Scene;
use visloc_gsplat_render::{
    read_many_async, GpuContext, GpuError, GpuScene, OwnedBuffer, PackedScene, PrefixScanner,
    Renderer,
};

pub use crate::config::TrainConfig;
use crate::config::{central_bound_size, central_bounds, pack_rgba8, population_to_scene};
use crate::dataset::{load_view_rgb, load_view_rgb_mask, Dataset, DatasetError, View};
use crate::densify::{BrushRefineConfig, DensifyConfig, DensifyReport, Group, Population};
use crate::loss::{SsimBinds, SsimKernels};

/// Errors from the trainer.
#[derive(Debug, thiserror::Error)]
pub enum TrainError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Dataset(#[from] DatasetError),
    #[error("dataset has no training views")]
    NoViews,
    #[error("all views must share one resolution ({0}x{1} vs {2}x{3})")]
    MixedResolution(u32, u32, u32, u32),
    #[error("the trainer needs {0} images of {1}x{2} pixels, one per view")]
    Images(usize, u32, u32),
    #[error("views cannot be added to a run with appearance transforms or depth priors")]
    FixedViews,
}

struct AdamGroup {
    uniforms: OwnedBuffer,
    bind: wgpu::BindGroup,
    m1: OwnedBuffer,
    m2: OwnedBuffer,
    n: u32,
    stride: u32,
    split_a: u32,
    split_b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AdamUniforms {
    n: u32,
    stride: u32,
    split_a: u32,
    split_b: u32,
    lr_a: f32,
    lr_b: f32,
    lr_c: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    aux_kind: u32,
    aux_coef: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StatsUniforms {
    num_visible: u32,
    half_w: f32,
    half_h: f32,
    /// 0 Inria (sum of NDC xy grad norms), 1 brush (max refine weight).
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AppUniforms {
    npix: u32,
    view: u32,
    lr: f32,
    reg: f32,
}

/// Per-view appearance transforms and their pipelines (`appearance.wgsl`).
struct Appearance {
    apply: wgpu::ComputePipeline,
    backward: wgpu::ComputePipeline,
    adam: wgpu::ComputePipeline,
    uniforms: OwnedBuffer,
    params: OwnedBuffer,
    corr: OwnedBuffer,
    grad: OwnedBuffer,
    m1: OwnedBuffer,
    m2: OwnedBuffer,
    steps: OwnedBuffer,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PriorUniforms {
    npix: u32,
    coef: f32,
    accumulate: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NormalUniforms {
    w: u32,
    h: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    coef: f32,
    lensed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NoiseUniforms {
    n: u32,
    seed: u32,
    scale: f32,
    max_noise: f32,
}

/// Everything sized by the gaussian count; rebuilt after densification.
struct SceneState {
    renderer: Renderer,
    loss_bind: wgpu::BindGroup,
    ssim_bind: SsimBinds,
    adam: [AdamGroup; 3],
    grad_accum: OwnedBuffer,
    grad_count: OwnedBuffer,
    stats_bind: wgpu::BindGroup,
    noise_bind: wgpu::BindGroup,
}

struct NormalLoss {
    normal_grad: wgpu::ComputePipeline,
    depth_grad: wgpu::ComputePipeline,
    uniforms: OwnedBuffer,
    gab: OwnedBuffer,
    /// Bound for a pinhole, which computes its rays.
    no_rays: OwnedBuffer,
    /// Each lens camera's pixel rays (normal_loss.wgsl's `rays`), made on
    /// the host once per camera: a rig has a few.
    rays: Vec<(PinholeCamera, OwnedBuffer)>,
}

/// Depth-prior loss: depth_prior.wgsl, its uniforms and the current view's
/// prior (the host keeps one per training view and uploads it per step, as
/// the ground truth).
struct DepthPrior {
    pipeline: wgpu::ComputePipeline,
    uniforms: OwnedBuffer,
    prior: OwnedBuffer,
}

/// The pixel rays of a lens camera as normal_loss.wgsl reads them, one
/// vec4 per pixel ([`visloc_gsplat_core::lens::unproject`] at the pixel
/// centre; 0 where it fails).
fn lens_rays(cam: &PinholeCamera) -> Vec<[f32; 4]> {
    use rayon::prelude::*;
    let w = cam.width as usize;
    (0..w * cam.height as usize)
        .into_par_iter()
        .map(|i| {
            let m = [
                ((i % w) as f64 + 0.5 - f64::from(cam.cx)) / f64::from(cam.fx),
                ((i / w) as f64 + 0.5 - f64::from(cam.cy)) / f64::from(cam.fy),
            ];
            visloc_gsplat_core::lens::unproject(&cam.lens, m)
                .map_or([0.0; 4], |r| [r[0] as f32, r[1] as f32, r[2] as f32, 0.0])
        })
        .collect()
}

/// The trainer. Owns the renderer (and so the scene on the GPU).
pub struct Trainer {
    state: Option<SceneState>,
    cfg: TrainConfig,
    views: Vec<View>,
    width: u32,
    height: u32,
    extent: f32,
    /// brush's bound size: the median axis length of the central 75% box of
    /// the splat centres (updated at every brush refine).
    bound_size: f32,
    noise_pipeline: wgpu::ComputePipeline,
    noise_uniforms: OwnedBuffer,
    /// Depth-normal loss: the two passes of normal_loss.wgsl, their
    /// uniforms and per-pixel scratch (built on first use).
    normal: Option<NormalLoss>,
    /// Per training view, its prior depth (camera z per pixel, 0 = none);
    /// empty until [`Trainer::load_depth_priors`].
    depth_host: Vec<Option<Vec<f32>>>,
    depth_prior: Option<DepthPrior>,
    /// LiDAR views ([`Trainer::add_lidar_views`]): a camera at the LiDAR and
    /// its prior depth (camera z per pixel, 0 = none), trained depth-only.
    lidar_views: Vec<(CameraView, Vec<f32>)>,
    /// The next LiDAR view to train (round robin).
    lidar_next: usize,
    /// Per training view, the Adam state of its pose refinement
    /// (`TrainConfig::pose_lr`).
    pose_adam: Vec<crate::pose_opt::PoseAdam>,
    appearance: Option<Appearance>,
    sh_degree: u32,
    /// Ground truth of the current view (the host keeps every view packed
    /// as RGBA8 and uploads one per step: ~3 MB instead of ~300 MB resident).
    gt: OwnedBuffer,
    gt_host: Vec<Vec<u32>>,
    loss_pipeline: wgpu::ComputePipeline,
    loss_uniforms: OwnedBuffer,
    loss_acc: OwnedBuffer,
    loss_steps: usize,
    ssim: SsimKernels,
    /// Host SSIM scratch (CPU adapters), made on first use.
    ssim_host: Option<crate::loss::SsimHost>,
    /// The L1 log of host-computed losses (fixed point, as `loss_acc`).
    host_loss_acc: u64,
    adam_pipeline: wgpu::ComputePipeline,
    stats_pipeline: wgpu::ComputePipeline,
    stats_uniforms: OwnedBuffer,
    classify_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
    /// Prefix scanner for the densify row counts, with its capacity.
    scanner: Option<(PrefixScanner, usize)>,
    step: usize,
    order: Vec<usize>,
    /// [`Trainer::set_recent`]; 0 for off.
    recent: usize,
    rng: u64,
    last_densify: Option<DensifyReport>,
    /// Per-stage wall time (ms) and count, when `GSPLAT_TRAIN_PROFILE` is set.
    profile: Option<StageTimes>,
}

/// Accumulated per-stage wall time of [`Trainer::step`] (profiling only: each
/// mark waits for the GPU, so stages are serialised).
#[derive(Debug, Default, Clone)]
pub struct StageTimes {
    last: Option<std::time::Instant>,
    pub stages: Vec<(&'static str, f64, usize)>,
}

impl StageTimes {
    fn start(&mut self) {
        self.last = Some(std::time::Instant::now());
    }
    fn mark(&mut self, dev: &wgpu::Device, name: &'static str) {
        dev.poll(wgpu::PollType::wait_indefinitely()).ok();
        let now = std::time::Instant::now();
        let ms = self
            .last
            .map(|t| (now - t).as_secs_f64() * 1e3)
            .unwrap_or(0.0);
        self.last = Some(now);
        match self.stages.iter_mut().find(|s| s.0 == name) {
            Some(s) => {
                s.1 += ms;
                s.2 += 1;
            }
            None => self.stages.push((name, ms, 1)),
        }
    }
}

fn storage(dev: &wgpu::Device, label: &str, bytes: u64) -> OwnedBuffer {
    OwnedBuffer::new(
        dev,
        &wgpu::BufferDescriptor {
            label: Some(label),
            // 16-byte multiple: the Adam moments are bound as `array<vec4<f32>>`.
            size: bytes.max(4).next_multiple_of(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        },
    )
}

fn uniform(dev: &wgpu::Device, label: &str, bytes: u64) -> OwnedBuffer {
    OwnedBuffer::new(
        dev,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

/// A compute pipeline with an auto-derived layout for `entry` in `source`.
fn pipeline(dev: &wgpu::Device, label: &str, source: &str, entry: &str) -> wgpu::ComputePipeline {
    let _watch = visloc_gsplat_render::KernelWatch::new(dev, label);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// Like [`bind`] with explicit binding slots.
fn bind_slots(
    dev: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    label: &str,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: *i,
            resource: b.as_entire_binding(),
        })
        .collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn bind(
    dev: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    label: &str,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// One `views.txt` line of [`Trainer::load_lidar_views`]: `name qw qx qy qz
/// tx ty tz fx fy cx cy` as a camera of `w` x `h` pixels; `None` for a blank
/// or `#` line.
fn parse_lidar_view(line: &str, w: u32, h: u32) -> Result<Option<(String, CameraView)>, String> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return Ok(None);
    }
    let fields: Vec<&str> = line.split_whitespace().collect();
    let nums: Vec<f32> = fields
        .iter()
        .skip(1)
        .map(|x| x.parse::<f32>())
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    if nums.len() != 11 {
        return Err("want name qw qx qy qz tx ty tz fx fy cx cy".into());
    }
    let q = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        nums[0], nums[1], nums[2], nums[3],
    ));
    let camera = PinholeCamera::new(w, h, nums[7], nums[8], nums[9], nums[10]);
    Ok(Some((
        fields[0].to_string(),
        CameraView::new(
            q.to_rotation_matrix().into_inner(),
            nalgebra::Vector3::new(nums[4], nums[5], nums[6]),
            camera,
        ),
    )))
}

/// A depth map file (see [`Trainer::load_depth_priors`]) resampled to
/// `w` x `h` by nearest neighbour; `None` if missing or malformed.
fn read_depth_map(path: &std::path::Path, w: u32, h: u32) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    let word = |i: usize| -> Option<[u8; 4]> { bytes.get(i * 4..i * 4 + 4)?.try_into().ok() };
    let (mw, mh) = (
        u32::from_le_bytes(word(0)?) as usize,
        u32::from_le_bytes(word(1)?) as usize,
    );
    if mw == 0 || mh == 0 || bytes.len() != 8 + mw * mh * 4 {
        return None;
    }
    let depth = |x: usize, y: usize| f32::from_le_bytes(word(2 + y * mw + x).expect("sized"));
    let (w, h) = (w as usize, h as usize);
    Some(
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) * mw / w, (i / w) * mh / h);
                let d = depth(x, y);
                if d.is_finite() && d > 0.0 {
                    d
                } else {
                    0.0
                }
            })
            .collect(),
    )
}

/// 2D workgroup count for `threads` 256-wide invocations (see the kernels).
fn groups_2d(threads: u32) -> (u32, u32) {
    let g = threads.div_ceil(256).max(1);
    let x = g.min(65535);
    (x, g.div_ceil(x))
}

impl NormalLoss {
    /// The kernels and scratch for images of `npix` pixels.
    fn new(dev: &wgpu::Device, npix: u32) -> Self {
        Self {
            normal_grad: pipeline(
                dev,
                "normal_grad",
                include_str!("shaders/normal_loss.wgsl"),
                "normal_grad",
            ),
            depth_grad: pipeline(
                dev,
                "depth_grad",
                include_str!("shaders/normal_loss.wgsl"),
                "depth_grad",
            ),
            uniforms: uniform(dev, "normal_uniforms", 32),
            gab: storage(dev, "normal_gab", npix as u64 * 32),
            no_rays: storage(dev, "normal_no_rays", 16),
            rays: Vec::new(),
        }
    }

    /// Encode both passes for a render from `cam`: the gradient of
    /// `coef * sum (1 - N . n_d)` with respect to the geometry channels
    /// `out_geo` (N, D) into `d_geo`, given the transmittance `final_t`.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::ComputePass<'_>,
        cam: &PinholeCamera,
        coef: f32,
        out_geo: &wgpu::Buffer,
        final_t: &wgpu::Buffer,
        d_geo: &wgpu::Buffer,
    ) {
        let npix = cam.width * cam.height;
        let lensed = !cam.lens.is_pinhole();
        let rays = if !lensed {
            &self.no_rays
        } else {
            let at = match self.rays.iter().position(|(c, _)| c == cam) {
                Some(at) => at,
                None => {
                    let buf = storage(dev, "normal_rays", npix as u64 * 16);
                    queue.write_buffer(&buf, 0, bytemuck::cast_slice(&lens_rays(cam)));
                    self.rays.push((*cam, buf));
                    self.rays.len() - 1
                }
            };
            &self.rays[at].1
        };
        let nu = NormalUniforms {
            w: cam.width,
            h: cam.height,
            fx: cam.fx,
            fy: cam.fy,
            cx: cam.cx,
            cy: cam.cy,
            coef,
            lensed: lensed as u32,
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&nu));
        let bg_n = bind(
            dev,
            &self.normal_grad,
            "normal_grad",
            &[&self.uniforms, out_geo, final_t, d_geo, &self.gab, rays],
        );
        let bg_d = bind_slots(
            dev,
            &self.depth_grad,
            "depth_grad",
            &[
                (0, &self.uniforms),
                (2, final_t),
                (3, d_geo),
                (4, &self.gab),
                (5, rays),
            ],
        );
        let (x, y) = groups_2d(npix);
        pass.set_pipeline(&self.normal_grad);
        pass.set_bind_group(0, &bg_n, &[]);
        pass.dispatch_workgroups(x, y, 1);
        pass.set_pipeline(&self.depth_grad);
        pass.set_bind_group(0, &bg_d, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
}

/// The first `len` f32 values of a device buffer.
async fn read_f32(
    dev: &wgpu::Device,
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<f32>, GpuError> {
    let words = read_many_async(dev, queue, &[(buf, len * 4)]).await?;
    Ok(bytemuck::pod_collect_to_vec(&words[0]))
}

impl Trainer {
    /// Upload `init` and the dataset's training images and build the kernels.
    pub fn new(
        ctx: GpuContext,
        dataset: &Dataset,
        init: &Scene,
        cfg: TrainConfig,
    ) -> Result<Self, TrainError> {
        let mut images = Vec::with_capacity(dataset.train.len());
        for v in &dataset.train {
            images.push(if cfg.alpha_mask {
                let (rgb, valid) = load_view_rgb_mask(v)?;
                pack_rgba8(&rgb, valid.as_deref())
            } else {
                pack_rgba8(&load_view_rgb(v)?, None)
            });
        }
        if let (Some(a), Some(b)) = (dataset.train.first(), dataset.eval.first()) {
            let size = |v: &View| (v.camera.camera.width, v.camera.camera.height);
            let ((w, h), (ew, eh)) = (size(a), size(b));
            if (w, h) != (ew, eh) {
                return Err(TrainError::MixedResolution(w, h, ew, eh));
            }
        }
        Self::from_images(ctx, dataset.train.clone(), images, init, cfg)
    }

    /// [`Trainer::new`] with the training images in memory, for a host
    /// without files (a browser): `images[i]` is `views[i]`'s, row-major
    /// RGBA8 with R in the low byte, a pixel of alpha 0 left out of the loss
    /// (see [`pack_rgba8`]). The views' `image_path` is not read.
    pub fn from_images(
        ctx: GpuContext,
        views: Vec<View>,
        images: Vec<Vec<u32>>,
        init: &Scene,
        cfg: TrainConfig,
    ) -> Result<Self, TrainError> {
        let first = views.first().ok_or(TrainError::NoViews)?;
        let (width, height) = (first.camera.camera.width, first.camera.camera.height);
        let pixels = width as usize * height as usize;
        if images.len() != views.len() || images.iter().any(|i| i.len() != pixels) {
            return Err(TrainError::Images(views.len(), width, height));
        }
        for v in &views {
            let (w, h) = (v.camera.camera.width, v.camera.camera.height);
            if (w, h) != (width, height) {
                return Err(TrainError::MixedResolution(width, height, w, h));
            }
        }
        // Scene extent: 1.1x the largest camera distance from their centroid.
        let centers: Vec<_> = views.iter().map(|v| v.camera.camera_center()).collect();
        let centroid = centers
            .iter()
            .fold(nalgebra::Vector3::zeros(), |a, c| a + c)
            / centers.len() as f32;
        let extent = 1.1
            * centers
                .iter()
                .map(|c| (c - centroid).norm())
                .fold(0.0f32, f32::max)
                .max(1e-3);

        let dev = ctx.device.clone();
        let queue = ctx.queue.clone();
        let npix = (width * height) as u64;
        let gt = storage(&dev, "gt", npix * 4);
        let loss_pipeline = pipeline(
            &dev,
            "loss_l1",
            include_str!("shaders/loss_l1.wgsl"),
            "loss_l1",
        );
        let loss_uniforms = uniform(&dev, "loss_uniforms", 16);
        let l1_weight = 1.0 - cfg.ssim_weight;
        queue.write_buffer(
            &loss_uniforms,
            0,
            bytemuck::cast_slice(&[npix as u32, l1_weight.to_bits(), 0, 0]),
        );
        let loss_acc = storage(&dev, "loss_acc", 4);
        let ssim = SsimKernels::new(&dev, width, height);
        ssim.set_weight(&queue, cfg.ssim_weight);
        let adam_pipeline = pipeline(&dev, "adam", include_str!("shaders/adam.wgsl"), "adam");
        let stats_pipeline = pipeline(
            &dev,
            "densify_stats",
            include_str!("shaders/densify_stats.wgsl"),
            "densify_stats",
        );
        let stats_uniforms = uniform(&dev, "stats_uniforms", 16);
        let noise_pipeline = pipeline(
            &dev,
            "mean_noise",
            include_str!("shaders/mean_noise.wgsl"),
            "mean_noise",
        );
        let noise_uniforms = uniform(&dev, "noise_uniforms", 16);
        let appearance = cfg.appearance.then(|| {
            let src = include_str!("shaders/appearance.wgsl");
            let nv = views.len();
            let identity: Vec<f32> = (0..nv)
                .flat_map(|_| [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
                .collect();
            let params = storage(&dev, "app_params", nv as u64 * 48);
            queue.write_buffer(&params, 0, bytemuck::cast_slice(&identity));
            Appearance {
                apply: pipeline(&dev, "app_apply", src, "app_apply"),
                backward: pipeline(&dev, "app_backward", src, "app_backward"),
                adam: pipeline(&dev, "app_adam", src, "app_adam"),
                uniforms: uniform(&dev, "app_uniforms", 16),
                params,
                corr: storage(&dev, "app_corr", npix * 12),
                grad: storage(&dev, "app_grad", 48),
                m1: storage(&dev, "app_m1", nv as u64 * 48),
                m2: storage(&dev, "app_m2", nv as u64 * 48),
                steps: storage(&dev, "app_steps", nv as u64 * 4),
            }
        });
        let init_means: Vec<[f32; 3]> = init
            .gaussians
            .iter()
            .map(|g| [g.mean.x, g.mean.y, g.mean.z])
            .collect();
        let bound_size = central_bound_size(&init_means, 0.75).unwrap_or(extent);
        let classify_pipeline = pipeline(
            &dev,
            "densify_classify",
            include_str!("shaders/densify_classify.wgsl"),
            "densify_classify",
        );
        let scatter_pipeline = pipeline(
            &dev,
            "densify_scatter",
            include_str!("shaders/densify_scatter.wgsl"),
            "densify_scatter",
        );

        let mut trainer = Self {
            state: None,
            views,
            width,
            height,
            extent,
            bound_size,
            noise_pipeline,
            noise_uniforms,
            normal: None,
            depth_host: Vec::new(),
            lidar_views: Vec::new(),
            lidar_next: 0,
            pose_adam: Vec::new(),
            depth_prior: None,
            appearance,
            sh_degree: init.sh_degree,
            gt,
            gt_host: images,
            loss_pipeline,
            loss_uniforms,
            loss_acc,
            loss_steps: 0,
            ssim,
            ssim_host: None,
            host_loss_acc: 0,
            adam_pipeline,
            stats_pipeline,
            stats_uniforms,
            classify_pipeline,
            scatter_pipeline,
            scanner: None,
            step: 0,
            order: Vec::new(),
            recent: 0,
            rng: cfg.seed.max(1),
            cfg,
            last_densify: None,
            profile: std::env::var("GSPLAT_TRAIN_PROFILE")
                .is_ok()
                .then(StageTimes::default),
        };
        trainer.order = (0..trainer.views.len()).collect();
        let renderer = Renderer::from_packed(ctx, PackedScene::from_scene(init), width, height)?;
        trainer.build_state(renderer, None)?;
        trainer.pose_adam = vec![Default::default(); trainer.views.len()];
        Ok(trainer)
    }

    /// (Re)build everything sized by the gaussian count around `renderer`.
    /// `moments` carries the Adam state (m1, m2 per group, already on the
    /// device) across densification; `None` starts from zero.
    fn build_state(
        &mut self,
        mut renderer: Renderer,
        moments: Option<[(OwnedBuffer, OwnedBuffer); 3]>,
    ) -> Result<(), TrainError> {
        let n = renderer.num_gaussians() as u32;
        let cpc2 = (self.sh_degree + 1) * (self.sh_degree + 1);
        renderer.set_skip_readback(true);
        // Adam zeroes each gradient after reading it.
        renderer.set_grads_zeroed_by_caller(true);
        let dev = renderer.ctx.device.clone();

        // The loss sees the appearance-corrected render when enabled.
        let out_img = match &self.appearance {
            Some(a) => a.corr.clone(),
            None => renderer.output_buffer().clone(),
        };
        let d_image = renderer.d_image_buffer()?.clone();
        let loss_bind = bind(
            &dev,
            &self.loss_pipeline,
            "loss",
            &[
                &self.loss_uniforms,
                &out_img,
                &self.gt,
                &d_image,
                &self.loss_acc,
            ],
        );
        let ssim_bind = self.ssim.bind(&dev, &out_img, &self.gt, &d_image);

        let params = renderer.param_buffers();
        let (pt, po, ps) = (
            params.transforms.clone(),
            params.opacity.clone(),
            params.sh.clone(),
        );
        let grads = renderer.grad_buffers()?;
        let (gt, go, gs) = (
            grads.transforms.clone(),
            grads.opacity.clone(),
            grads.sh.clone(),
        );
        let counts = renderer.intersect_counts_buffer().clone();
        let mk_group = |label: &str,
                        p: &wgpu::Buffer,
                        g: &wgpu::Buffer,
                        stride: u32,
                        a: u32,
                        b: u32,
                        init: Option<(OwnedBuffer, OwnedBuffer)>| {
            let len = n * stride;
            let (m1, m2) = init.unwrap_or_else(|| {
                (
                    storage(&dev, label, len as u64 * 4),
                    storage(&dev, label, len as u64 * 4),
                )
            });
            let u = uniform(&dev, label, std::mem::size_of::<AdamUniforms>() as u64);
            let bg = bind(
                &dev,
                &self.adam_pipeline,
                label,
                &[&u, p, g, &m1, &m2, &counts],
            );
            AdamGroup {
                uniforms: u,
                bind: bg,
                m1,
                m2,
                n: len,
                stride,
                split_a: a,
                split_b: b,
            }
        };
        let [mt, mo, ms] = match moments {
            Some([a, b, c]) => [Some(a), Some(b), Some(c)],
            None => [None, None, None],
        };
        let adam = [
            // mean | quat | log-scale
            mk_group("adam_t", &pt, &gt, 10, 3, 7, mt),
            mk_group("adam_o", &po, &go, 1, 1, 1, mo),
            // DC | rest
            mk_group("adam_sh", &ps, &gs, 3 * cpc2, 3, 3 * cpc2, ms),
        ];

        let grad_accum = storage(&dev, "grad_accum", n as u64 * 4);
        let grad_count = storage(&dev, "grad_count", n as u64 * 4);
        let (gfc, screen, _) = renderer.screen_grad_buffers()?;
        let stats_bind = bind(
            &dev,
            &self.stats_pipeline,
            "stats",
            &[&self.stats_uniforms, gfc, screen, &grad_accum, &grad_count],
        );
        let noise_bind = bind(
            &dev,
            &self.noise_pipeline,
            "mean_noise",
            &[&self.noise_uniforms, &pt, &po],
        );
        self.state = Some(SceneState {
            renderer,
            loss_bind,
            ssim_bind,
            adam,
            grad_accum,
            grad_count,
            stats_bind,
            noise_bind,
        });
        Ok(())
    }

    fn st(&self) -> &SceneState {
        self.state.as_ref().expect("trainer state")
    }

    /// Per-stage times accumulated so far (`GSPLAT_TRAIN_PROFILE` only), and
    /// reset them.
    pub fn take_profile(&mut self) -> Option<StageTimes> {
        self.profile.as_mut().map(std::mem::take)
    }

    /// Steps taken so far.
    pub fn steps_done(&self) -> usize {
        self.step
    }

    /// Load a prior depth per training view from `dir/<image name>.bin`
    /// (width and height `u32`, then camera-z `f32` depths row by row, 0
    /// where there is none; `visloc-mvs --save-fused-depth`'s layout, which
    /// gsplat-cuda's trainer reads too). A map of another size is resampled
    /// to the view's by nearest neighbour, and a fisheye view's is turned
    /// into distances, its depth channel
    /// ([`PinholeCamera::depth_z_to_render`]); a view without a
    /// readable file gets no prior. Train them with
    /// [`TrainConfig::depth_weight`]. Returns
    /// the number of views with one.
    pub fn load_depth_priors(&mut self, dir: &std::path::Path) -> usize {
        let (w, h) = (self.width, self.height);
        self.depth_host = self
            .views
            .iter()
            .map(|v| {
                // Camera z on file; a fisheye view renders distances.
                let mut map = read_depth_map(&dir.join(format!("{}.bin", v.name)), w, h)?;
                v.camera.camera.depth_z_to_render(&mut map, w, h);
                Some(map)
            })
            .collect();
        self.depth_host.iter().filter(|d| d.is_some()).count()
    }

    /// Add LiDAR views: cameras with no photo, each with a prior depth map
    /// (camera z per pixel, row by row, 0 where there is none) at the
    /// training image size, typically a LiDAR scan projected into pinhole
    /// faces around the sensor. Every [`TrainConfig::lidar_every`]-th step
    /// trains one of them (round robin) with the depth-prior loss at
    /// [`TrainConfig::lidar_weight`] and no photometric term, so the depth
    /// is supervised where the LiDAR sees, also outside every photo; such a
    /// step gathers no densification statistics. A view of another size, or
    /// whose map has the wrong length, is an error.
    pub fn add_lidar_views(&mut self, views: Vec<(CameraView, Vec<f32>)>) -> Result<usize, String> {
        let npix = self.width as usize * self.height as usize;
        for (k, (v, map)) in views.iter().enumerate() {
            if v.camera.width != self.width || v.camera.height != self.height || map.len() != npix {
                return Err(format!(
                    "LiDAR view {k}: {}x{} with {} depths, the training views are {}x{}",
                    v.camera.width,
                    v.camera.height,
                    map.len(),
                    self.width,
                    self.height
                ));
            }
        }
        self.lidar_views.extend(views);
        Ok(self.lidar_views.len())
    }

    /// [`Self::add_lidar_views`] from `dir/views.txt`: one view per line,
    /// `name qw qx qy qz tx ty tz fx fy cx cy` (the world-to-camera rotation
    /// and translation in COLMAP's convention, and pinhole intrinsics at the
    /// training image size; `#` starts a comment), with its prior depth map
    /// in `dir/<name>.bin` (the `--depth-prior` format). Returns how many
    /// were added.
    pub fn load_lidar_views(&mut self, dir: &std::path::Path) -> Result<usize, String> {
        let list = std::fs::read_to_string(dir.join("views.txt"))
            .map_err(|e| format!("{}: {e}", dir.join("views.txt").display()))?;
        let (w, h) = (self.width, self.height);
        let mut views = Vec::new();
        for (number, line) in list.lines().enumerate() {
            let Some((name, view)) = parse_lidar_view(line, w, h)
                .map_err(|e| format!("views.txt line {}: {e}", number + 1))?
            else {
                continue;
            };
            let path = dir.join(format!("{name}.bin"));
            let map = read_depth_map(&path, w, h)
                .ok_or_else(|| format!("{}: missing or malformed", path.display()))?;
            views.push((view, map));
        }
        self.add_lidar_views(views)
    }

    /// Current number of gaussians.
    pub fn num_gaussians(&self) -> usize {
        self.st().renderer.num_gaussians()
    }

    /// Scene extent used to scale the mean learning rate.
    pub fn extent(&self) -> f32 {
        self.extent
    }

    /// The report of the densification run by the last [`Trainer::step`], if any.
    pub fn take_densify_report(&mut self) -> Option<DensifyReport> {
        self.last_densify.take()
    }

    fn next_view(&mut self) -> usize {
        if self.recent > 0 && self.step % 2 == 1 {
            let n = self.views.len();
            return n - 1 - (self.step / 2) % self.recent.min(n);
        }
        // Reshuffle every epoch (xorshift, deterministic from the seed).
        let k = self.step % self.order.len();
        if k == 0 {
            for i in (1..self.order.len()).rev() {
                self.rng ^= self.rng << 13;
                self.rng ^= self.rng >> 7;
                self.rng ^= self.rng << 17;
                let j = (self.rng % (i as u64 + 1)) as usize;
                self.order.swap(i, j);
            }
        }
        self.order[k]
    }

    /// One optimisation step on the next training view.
    pub fn step(&mut self) -> Result<(), TrainError> {
        // Natively every readback is ready when first polled.
        pollster::block_on(self.step_async())
    }

    /// [`Trainer::step`] without blocking on the GPU, for a browser. A
    /// failed readback (a lost device) is an error; await each step before
    /// the next.
    pub async fn step_async(&mut self) -> Result<(), TrainError> {
        // A LiDAR step (see `add_lidar_views`): depth only, no photo.
        let lidar = self.cfg.lidar_weight > 0.0
            && self.cfg.lidar_every > 0
            && !self.lidar_views.is_empty()
            && (self.step + 1).is_multiple_of(self.cfg.lidar_every);
        let li = self.lidar_next % self.lidar_views.len().max(1);
        let vi = if lidar {
            self.lidar_next += 1;
            0
        } else {
            self.next_view()
        };
        let view = if lidar {
            self.lidar_views[li].0
        } else {
            self.views[vi].camera
        };
        let bg = self.cfg.background;
        let brush = self.cfg.brush_refine.is_some();
        // brush gathers refine statistics for the whole run (pruning never
        // stops); the Inria rule only until densification stops. A LiDAR
        // step gathers none: its gradients come from the depth alone.
        let densifying = !lidar
            && (brush
                || self
                    .cfg
                    .densify
                    .as_ref()
                    .is_some_and(|d| self.step < d.stop));
        let npix = self.width * self.height;
        let (half_w, half_h) = (self.width as f32 * 0.5, self.height as f32 * 0.5);

        let st = self.state.as_mut().expect("trainer state");
        let dev = st.renderer.ctx.device.clone();
        if let Some(p) = self.profile.as_mut() {
            dev.poll(wgpu::PollType::wait_indefinitely()).ok();
            p.start();
        }
        let active_sh = (self.cfg.sh_degree_interval > 0)
            .then(|| (self.step / self.cfg.sh_degree_interval) as u32);
        st.renderer.set_active_sh_degree(active_sh);
        let normal_on =
            !lidar && self.cfg.normal_weight > 0.0 && self.step >= self.cfg.normal_start;
        let depth_on = lidar
            || (self.cfg.depth_weight > 0.0
                && self.step.is_multiple_of(self.cfg.depth_every.max(1))
                && self.depth_host.get(vi).is_some_and(Option::is_some));
        st.renderer.set_geometry(normal_on || depth_on);
        st.renderer.render_async(&view, bg).await?;
        if let Some(p) = self.profile.as_mut() {
            p.mark(&dev, "forward");
        }
        let queue = st.renderer.ctx.queue.clone();
        // Ordered after the previous step's loss work, before this one's.
        if !lidar {
            queue.write_buffer(&self.gt, 0, bytemuck::cast_slice(&self.gt_host[vi]));
        }
        let ssim_on = !lidar
            && self.cfg.ssim_weight > 0.0
            && self.step.is_multiple_of(self.cfg.ssim_every.max(1));
        if self.cfg.ssim_every > 1 {
            // Pure L1 on the steps without SSIM.
            let w = if ssim_on {
                1.0 - self.cfg.ssim_weight
            } else {
                1.0f32
            };
            queue.write_buffer(&self.loss_uniforms, 4, bytemuck::bytes_of(&w.to_bits()));
        }
        // On a CPU adapter with the host rasterizer, the SSIM term is computed
        // on the host from the image the rasterizer kept (the kernels' barriers
        // are slow there). Not with the appearance model, whose backward reads
        // d_image within the same pass.
        // The L1 term too, so d_image is written once from the host.
        let host_loss = !lidar && self.appearance.is_none() && st.renderer.host_image().is_some();
        let host_ssim = ssim_on && host_loss;
        {
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loss"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                let app_binds = self.appearance.as_ref().filter(|_| !lidar).map(|a| {
                    let au = AppUniforms {
                        npix,
                        view: vi as u32,
                        lr: self.cfg.appearance_lr,
                        reg: self.cfg.appearance_reg,
                    };
                    queue.write_buffer(&a.uniforms, 0, bytemuck::bytes_of(&au));
                    let render = st.renderer.output_buffer().clone();
                    let d_image = st
                        .renderer
                        .d_image_buffer()
                        .expect("backward state")
                        .clone();
                    let b_apply = bind_slots(
                        &dev,
                        &a.apply,
                        "app_apply",
                        &[(0, &a.uniforms), (1, &a.params), (2, &render), (3, &a.corr)],
                    );
                    let b_bwd = bind_slots(
                        &dev,
                        &a.backward,
                        "app_backward",
                        &[
                            (0, &a.uniforms),
                            (1, &a.params),
                            (2, &render),
                            (4, &d_image),
                            (5, &a.grad),
                        ],
                    );
                    let b_adam = bind_slots(
                        &dev,
                        &a.adam,
                        "app_adam",
                        &[
                            (0, &a.uniforms),
                            (1, &a.params),
                            (5, &a.grad),
                            (6, &a.m1),
                            (7, &a.m2),
                            (8, &a.steps),
                        ],
                    );
                    (b_apply, b_bwd, b_adam)
                });
                if let (Some(a), Some((b_apply, _, _))) = (&self.appearance, &app_binds) {
                    let (x, y) = groups_2d(npix);
                    pass.set_pipeline(&a.apply);
                    pass.set_bind_group(0, b_apply, &[]);
                    pass.dispatch_workgroups(x, y, 1);
                }
                if !host_loss && !lidar {
                    pass.set_pipeline(&self.loss_pipeline);
                    pass.set_bind_group(0, &st.loss_bind, &[]);
                    let (x, y) = groups_2d(npix);
                    pass.dispatch_workgroups(x, y, 1);
                }
                if ssim_on && !host_ssim {
                    self.ssim.encode(&mut pass, &st.ssim_bind);
                }
                if let (Some(a), Some((_, b_bwd, b_adam))) = (&self.appearance, &app_binds) {
                    let (x, y) = groups_2d(npix);
                    pass.set_pipeline(&a.backward);
                    pass.set_bind_group(0, b_bwd, &[]);
                    pass.dispatch_workgroups(x, y, 1);
                    pass.set_pipeline(&a.adam);
                    pass.set_bind_group(0, b_adam, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                if normal_on {
                    let nl = self
                        .normal
                        .get_or_insert_with(|| NormalLoss::new(&dev, npix));
                    let (out_geo, d_geo, final_t) =
                        st.renderer.geo_buffers().expect("geometry enabled above");
                    nl.encode(
                        &dev,
                        &queue,
                        &mut pass,
                        &view.camera,
                        self.cfg.normal_weight / npix as f32,
                        out_geo,
                        final_t,
                        d_geo,
                    );
                }
                if depth_on {
                    let dp = self.depth_prior.get_or_insert_with(|| DepthPrior {
                        pipeline: pipeline(
                            &dev,
                            "depth_prior",
                            include_str!("shaders/depth_prior.wgsl"),
                            "depth_prior",
                        ),
                        uniforms: uniform(&dev, "depth_prior_uniforms", 16),
                        prior: storage(&dev, "depth_prior", npix as u64 * 4),
                    });
                    let (prior, weight) = if lidar {
                        (&self.lidar_views[li].1, self.cfg.lidar_weight)
                    } else {
                        (
                            self.depth_host[vi].as_ref().expect("checked above"),
                            self.cfg.depth_weight,
                        )
                    };
                    queue.write_buffer(&dp.prior, 0, bytemuck::cast_slice(prior));
                    let pu = PriorUniforms {
                        npix,
                        coef: weight / npix as f32,
                        accumulate: normal_on as u32,
                        _pad: 0,
                    };
                    queue.write_buffer(&dp.uniforms, 0, bytemuck::bytes_of(&pu));
                    let (out_geo, d_geo, _) =
                        st.renderer.geo_buffers().expect("geometry enabled above");
                    let bg = bind(
                        &dev,
                        &dp.pipeline,
                        "depth_prior",
                        &[&dp.uniforms, out_geo, &dp.prior, d_geo],
                    );
                    let (x, y) = groups_2d(npix);
                    pass.set_pipeline(&dp.pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(x, y, 1);
                }
            }
            queue.submit(Some(enc.finish()));
        }
        if lidar {
            // No photo: the image gradient is zero, the depth one is in d_geo.
            let d_buf = st.renderer.d_image_buffer()?.clone();
            let zeros = vec![0.0f32; npix as usize * 3];
            queue.write_buffer(&d_buf, 0, bytemuck::cast_slice(&zeros));
        } else if host_loss {
            // The weighted L1 gradient (the weight the loss uniforms hold),
            // then the SSIM term, into d_image.
            let d_buf = st.renderer.d_image_buffer()?.clone();
            let (w, h) = (self.width as usize, self.height as usize);
            let image = st.renderer.host_image().expect("checked above");
            let l1_weight = if ssim_on || self.cfg.ssim_every <= 1 {
                1.0 - self.cfg.ssim_weight
            } else {
                1.0
            };
            let mut d = vec![0.0f32; w * h * 3];
            self.host_loss_acc +=
                crate::loss::l1_grad_host(image, &self.gt_host[vi], l1_weight, &mut d);
            if host_ssim {
                self.ssim_host
                    .get_or_insert_with(|| crate::loss::SsimHost::new(w, h))
                    .add_grad(image, &self.gt_host[vi], self.cfg.ssim_weight, &mut d);
            }
            queue.write_buffer(&d_buf, 0, bytemuck::cast_slice(&d));
        }
        if !lidar {
            self.loss_steps += 1;
        }
        if let Some(p) = self.profile.as_mut() {
            p.mark(&dev, "loss");
        }

        st.renderer.backward_on_device()?;
        if let Some(p) = self.profile.as_mut() {
            p.mark(&dev, "backward");
        }

        // Pose refinement from this step's mean gradients (see `pose_opt`).
        if !lidar && self.cfg.pose_lr > 0.0 && self.step >= self.cfg.pose_start {
            let (t, g) = st.renderer.read_transform_grads()?;
            let view = &mut self.views[vi].camera;
            let (g_rho, g_phi) = crate::pose_opt::pose_gradient(
                view,
                &t,
                &g,
                visloc_gsplat_render::TRANSFORM_FLOATS,
            );
            let lr_r = self.cfg.pose_lr as f64;
            let lr_t = lr_r * self.extent as f64;
            let (rho, phi) = self.pose_adam[vi].step(g_rho, g_phi, lr_t, lr_r);
            *view = crate::pose_opt::apply_delta(view, rho, phi);
        }

        // Densification statistics, then Adam (bias-corrected, mean-LR decay).
        let t = (self.step + 1) as f32;
        let (beta1, beta2) = (0.9f32, 0.999f32);
        let frac = (self.step as f32 / self.cfg.steps.max(1) as f32).min(1.0);
        let lr_mean = (self.cfg.lr_mean.ln() * (1.0 - frac) + self.cfg.lr_mean_final.ln() * frac)
            .exp()
            * if brush { self.bound_size } else { self.extent };
        let lr_scale = match self.cfg.lr_scale_final {
            Some(end) => (self.cfg.lr_scale.ln() * (1.0 - frac) + end.ln() * frac).exp(),
            None => self.cfg.lr_scale,
        };
        let lrs = [
            (lr_mean, self.cfg.lr_quat, lr_scale),
            (
                self.cfg.lr_opacity,
                self.cfg.lr_opacity,
                self.cfg.lr_opacity,
            ),
            (self.cfg.lr_sh_dc, self.cfg.lr_sh_rest, self.cfg.lr_sh_rest),
        ];
        let nv = st.renderer.screen_grad_buffers()?.2 as u32;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("adam"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            if densifying && nv > 0 {
                let su = StatsUniforms {
                    num_visible: nv,
                    half_w,
                    half_h,
                    mode: brush as u32,
                };
                queue.write_buffer(&self.stats_uniforms, 0, bytemuck::bytes_of(&su));
                pass.set_pipeline(&self.stats_pipeline);
                pass.set_bind_group(0, &st.stats_bind, &[]);
                pass.dispatch_workgroups(nv.div_ceil(256), 1, 1);
            }
        }
        if self.profile.is_some() {
            // Profiling only: split the stats / Adam / noise work into
            // separately timed submits.
            queue.submit(Some(enc.finish()));
            if let Some(p) = self.profile.as_mut() {
                p.mark(&dev, "stats");
            }
            enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("adam"),
            });
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.adam_pipeline);
            let aux_w = (self.cfg.aux_loss_time - frac).clamp(0.0, 1.0);
            for (k, (g, (a, b, c))) in st.adam.iter().zip(lrs).enumerate() {
                // brush's aux losses: group 0 (log-scales), group 1 (opacity).
                let (aux_kind, aux_coef) = match k {
                    0 if aux_w > 0.0 => (
                        1,
                        self.cfg.scale_loss_weight * aux_w / self.bound_size.max(1e-6),
                    ),
                    1 if aux_w > 0.0 => (2, self.cfg.opac_loss_weight * aux_w),
                    _ => (0, 0.0),
                };
                let aux_kind = if aux_coef > 0.0 { aux_kind } else { 0 };
                let u = AdamUniforms {
                    n: g.n,
                    stride: g.stride,
                    split_a: g.split_a,
                    split_b: g.split_b,
                    lr_a: a,
                    lr_b: b,
                    lr_c: c,
                    beta1,
                    beta2,
                    eps: 1e-15,
                    bc1: 1.0 - beta1.powf(t),
                    bc2: 1.0 - beta2.powf(t),
                    aux_kind,
                    aux_coef,
                    pad0: 0,
                    pad1: 0,
                };
                queue.write_buffer(&g.uniforms, 0, bytemuck::bytes_of(&u));
                pass.set_bind_group(0, &g.bind, &[]);
                // One thread per vec4 of elements (see adam.wgsl).
                let (x, y) = groups_2d(g.n.div_ceil(4));
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        if self.profile.is_some() {
            queue.submit(Some(enc.finish()));
            if let Some(p) = self.profile.as_mut() {
                p.mark(&dev, "adam");
            }
            enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("noise"),
            });
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            if let Some(b) = self.cfg.brush_refine.as_ref() {
                // Mean noise on nearly transparent gaussians, after the step.
                let n = st.renderer.num_gaussians() as u32;
                let nu = NoiseUniforms {
                    n,
                    seed: (self.cfg.seed as u32) ^ (self.step as u32).wrapping_mul(0x85EB_CA6B),
                    scale: lr_mean * b.mean_noise_weight,
                    max_noise: 0.25 * self.bound_size,
                };
                queue.write_buffer(&self.noise_uniforms, 0, bytemuck::bytes_of(&nu));
                pass.set_pipeline(&self.noise_pipeline);
                pass.set_bind_group(0, &st.noise_bind, &[]);
                let (x, y) = groups_2d(n);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        queue.submit(Some(enc.finish()));
        if let Some(p) = self.profile.as_mut() {
            p.mark(&dev, "noise");
        }
        self.step += 1;
        // The last step's model is the result: densifying (or resetting
        // opacity) right before it is saved leaves fresh, untrained splits
        // and clones in it (Inria saves before densifying, too).
        let last = self.step == self.cfg.steps;

        if let Some(b) = self.cfg.brush_refine.clone() {
            if !last && self.step.is_multiple_of(b.refine_every.max(1)) {
                self.brush_refine_now(&b).await?;
                let dev = self.st().renderer.ctx.device.clone();
                if let Some(p) = self.profile.as_mut() {
                    p.mark(&dev, "densify");
                }
            }
        } else if let Some(d) = self.cfg.densify.clone() {
            let s = self.step;
            let at_densify = s >= d.start && s <= d.stop && s.is_multiple_of(d.interval);
            let at_reset = s < d.stop && s.is_multiple_of(d.opacity_reset_interval);
            if !last && (at_densify || at_reset) {
                self.densify_now(&d, at_densify, at_reset).await?;
                let dev = self.st().renderer.ctx.device.clone();
                if let Some(p) = self.profile.as_mut() {
                    p.mark(&dev, "densify");
                }
            }
        }
        Ok(())
    }

    /// Densify (and/or reset opacity) on the device: classify every gaussian,
    /// prefix-sum the output row counts, scatter parameters and Adam moments
    /// into new buffers, and rebuild the renderer around them. No host copy of
    /// the scene is made.
    async fn densify_now(
        &mut self,
        d: &DensifyConfig,
        grow: bool,
        reset: bool,
    ) -> Result<(), TrainError> {
        // Profiling only (`Instant::now` panics on wasm32).
        let t0 = self.profile.as_ref().map(|_| std::time::Instant::now());
        let st = self.state.as_ref().expect("trainer state");
        let dev = st.renderer.ctx.device.clone();
        let queue = st.renderer.ctx.queue.clone();
        let n = st.renderer.num_gaussians();
        // Population cap: past it only pruning (and opacity resets) run.
        let grow = grow && n < d.max_gaussians;
        let params = st.renderer.param_buffers();
        let src = [
            params.transforms.clone(),
            params.opacity.clone(),
            params.sh.clone(),
        ];

        // 1. Classify.
        let actions = storage(&dev, "densify_actions", n as u64 * 4);
        let counts = storage(&dev, "densify_counts", n as u64 * 4);
        let tallies = storage(&dev, "densify_tallies", 12);
        let cu = uniform(&dev, "densify_classify_u", 32);
        let words: [u32; 8] = [
            n as u32,
            grow as u32,
            (self.step > d.opacity_reset_interval) as u32,
            0,
            d.grad_threshold.to_bits(),
            (d.percent_dense * self.extent).to_bits(),
            d.min_opacity.to_bits(),
            (d.max_world_scale * self.extent).to_bits(),
        ];
        queue.write_buffer(&cu, 0, bytemuck::cast_slice(&words));
        let cb = bind(
            &dev,
            &self.classify_pipeline,
            "densify_classify",
            &[
                &cu,
                &src[0],
                &src[1],
                &st.grad_accum,
                &st.grad_count,
                &actions,
                &counts,
                &tallies,
            ],
        );
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.classify_pipeline);
            pass.set_bind_group(0, &cb, &[]);
            let (x, y) = groups_2d(n as u32);
            pass.dispatch_workgroups(x, y, 1);
        }
        queue.submit(Some(enc.finish()));

        let n_after = self.apply_actions(n, &actions, &counts, reset).await?;
        let st = self.state.as_ref().expect("trainer state");
        let (dev, queue) = (
            st.renderer.ctx.device.clone(),
            st.renderer.ctx.queue.clone(),
        );
        let t: Vec<u32> = read_f32(&dev, &queue, &tallies, 3)
            .await?
            .iter()
            .map(|x| x.to_bits())
            .collect();
        if grow {
            self.last_densify = Some(DensifyReport {
                cloned: t[0] as usize,
                split: t[1] as usize,
                pruned: t[2] as usize,
                before: n,
                after: n_after,
            });
        }

        if let Some(t0) = t0.filter(|_| self.step.is_multiple_of(1000)) {
            eprintln!(
                "[densify] {n} -> {n_after} on device in {:.0} ms",
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// brush's refine step (see [`BrushRefineConfig`]): decide on the host
    /// which gaussians to prune and which to split (weighted sampling, as
    /// brush does), then apply the actions on the device.
    async fn brush_refine_now(&mut self, b: &BrushRefineConfig) -> Result<(), TrainError> {
        let st = self.state.as_ref().expect("trainer state");
        let dev = st.renderer.ctx.device.clone();
        let queue = st.renderer.ctx.queue.clone();
        let n = st.renderer.num_gaussians();
        if n == 0 {
            return Ok(());
        }
        let params = st.renderer.param_buffers();
        let parts = [
            (params.transforms, n * 40),
            (params.opacity, n * 4),
            (&st.grad_accum, n * 4),
            (&st.grad_count, n * 4),
        ];
        let read = read_many_async(&dev, &queue, &parts).await?;
        let f32s = |k: usize| -> &[f32] { bytemuck::cast_slice(&read[k]) };
        let (transforms, opacity_logit) = (f32s(0), f32s(1));
        let (weight_max, seen) = (f32s(2), f32s(3));

        // Bounds of the current splat centres (brush: central 75% box).
        let means: Vec<[f32; 3]> = transforms
            .chunks_exact(10)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let (center, size) = central_bounds(&means, 0.75).unwrap_or(([0.0; 3], self.bound_size));
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let opacity: Vec<f32> = opacity_logit.iter().map(|&x| sigmoid(x)).collect();
        let pruned: Vec<bool> = (0..n)
            .map(|i| {
                let t = &transforms[i * 10..i * 10 + 10];
                opacity[i] < b.min_opacity
                    || t[7..10].iter().any(|&ls| ls < -15.0)
                    || (0..3).any(|k| (t[k] - center[k]).abs() > size * 10.0)
            })
            .collect();
        let pruned_count = pruned.iter().filter(|p| **p).count();

        // Replacements for the pruned, sampled by opacity; then growth from
        // the gaussians above the refine threshold, sampled by their weight.
        let mut add = vec![false; n];
        let rng = &mut self.rng;
        // Weighted sampling *without* replacement (brush uses
        // `rand::seq::index::sample_weighted`): `count` distinct indices.
        // Efraimidis-Spirakis: the `count` smallest keys -ln(u) / w. Drawing
        // with replacement instead collapses repeats of heavy gaussians, so
        // far fewer are added than asked for.
        let mut sample = |weights: &[f32], count: usize, add: &mut Vec<bool>| {
            let mut keys: Vec<(f64, usize)> = Vec::with_capacity(weights.len());
            for (j, &w) in weights.iter().enumerate() {
                if w > 0.0 && w.is_finite() {
                    *rng ^= *rng << 13;
                    *rng ^= *rng >> 7;
                    *rng ^= *rng << 17;
                    let u = ((*rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                    keys.push((-u.ln() / w as f64, j));
                }
            }
            let count = count.min(keys.len());
            if count == 0 {
                return;
            }
            if count < keys.len() {
                keys.select_nth_unstable_by(count - 1, |a, b| a.0.total_cmp(&b.0));
            }
            for &(_, j) in &keys[..count] {
                add[j] = true;
            }
        };
        if pruned_count > 0 {
            let w: Vec<f32> = (0..n)
                .map(|i| if pruned[i] { 0.0 } else { opacity[i] })
                .collect();
            sample(&w, pruned_count, &mut add);
        }
        let mut grown = 0;
        if self.step < b.growth_stop {
            let above: Vec<bool> = (0..n)
                .map(|i| !pruned[i] && weight_max[i] / seen[i].max(1.0) > b.growth_grad_threshold)
                .collect();
            let threshold_count = above.iter().filter(|a| **a).count();
            let grow = ((threshold_count as f32 * b.growth_select_fraction).round() as usize)
                .saturating_sub(pruned_count);
            let current = n - pruned_count + add.iter().filter(|a| **a).count();
            let grow = grow.min(b.max_gaussians.saturating_sub(current));
            if grow > 0 {
                let w: Vec<f32> = (0..n)
                    .map(|i| if above[i] { weight_max[i] } else { 0.0 })
                    .collect();
                let before = add.iter().filter(|a| **a).count();
                sample(&w, grow, &mut add);
                grown = add.iter().filter(|a| **a).count() - before;
            }
        }
        let actions_host: Vec<u32> = (0..n)
            .map(|i| {
                if pruned[i] {
                    0
                } else if add[i] {
                    4
                } else {
                    1
                }
            })
            .collect();
        let counts_host: Vec<u32> = actions_host
            .iter()
            .map(|&a| match a {
                0 => 0,
                4 => 2,
                _ => 1,
            })
            .collect();
        let actions = storage(&dev, "refine_actions", n as u64 * 4);
        let counts = storage(&dev, "refine_counts", n as u64 * 4);
        queue.write_buffer(&actions, 0, bytemuck::cast_slice(&actions_host));
        queue.write_buffer(&counts, 0, bytemuck::cast_slice(&counts_host));
        let n_after = self.apply_actions(n, &actions, &counts, false).await?;
        self.bound_size = size;
        self.last_densify = Some(DensifyReport {
            cloned: grown,
            split: actions_host.iter().filter(|a| **a == 4).count() - grown,
            pruned: pruned_count,
            before: n,
            after: n_after,
        });
        Ok(())
    }

    /// Apply per-gaussian actions (0 prune, 1 keep, 2 clone, 3 Inria split,
    /// 4 brush split) with their output row counts: prefix-sum the counts,
    /// scatter parameters and Adam moments into new buffers, and rebuild the
    /// renderer around them. Returns the new gaussian count.
    async fn apply_actions(
        &mut self,
        n: usize,
        actions: &wgpu::Buffer,
        counts: &wgpu::Buffer,
        reset: bool,
    ) -> Result<usize, TrainError> {
        let st = self.state.as_ref().expect("trainer state");
        let dev = st.renderer.ctx.device.clone();
        let queue = st.renderer.ctx.queue.clone();
        let params = st.renderer.param_buffers();
        let src = [
            params.transforms.clone(),
            params.opacity.clone(),
            params.sh.clone(),
        ];
        let cum = storage(&dev, "densify_cum", n as u64 * 4);
        // 2. Prefix sum of the row counts -> output offsets and the new count.
        if self.scanner.as_ref().is_none_or(|(_, cap)| *cap < n) {
            self.scanner = Some((PrefixScanner::shared(&st.renderer.ctx, n.max(1)), n));
        }
        let (scanner, _) = self.scanner.as_ref().expect("scanner");
        scanner.scan(&dev, &queue, counts, &cum, n);
        let n_after = if n > 0 {
            let last = storage(&dev, "densify_total", 4);
            let mut enc = dev.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&cum, (n as u64 - 1) * 4, &last, 0, 4);
            queue.submit(Some(enc.finish()));
            read_many_async(&dev, &queue, &[(&last, 4)]).await?[0][0] as usize
        } else {
            0
        };
        // 3. Scatter every group into new buffers.
        let st = self.state.as_ref().expect("trainer state");
        let cpc2 = (self.sh_degree + 1) * (self.sh_degree + 1);
        let strides = [10u32, 1, 3 * cpc2];
        let reset_cap = (0.01f32 / 0.99).ln();
        let seed = (self.cfg.seed as u32) ^ (self.step as u32).wrapping_mul(0x9E37_79B9);
        let mut out: Vec<(OwnedBuffer, OwnedBuffer, OwnedBuffer)> = Vec::with_capacity(3);
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let mut keep_alive = Vec::new();
        for (kind, stride) in strides.iter().enumerate() {
            let len = (n_after as u64) * (*stride as u64) * 4;
            let dp = storage(&dev, "params", len);
            let dm1 = storage(&dev, "adam_m1", len);
            let dm2 = storage(&dev, "adam_m2", len);
            let su = uniform(&dev, "densify_scatter_u", 32);
            let words: [u32; 8] = [
                n as u32,
                *stride,
                kind as u32,
                (reset && kind == 1) as u32,
                reset_cap.to_bits(),
                seed,
                0,
                0,
            ];
            queue.write_buffer(&su, 0, bytemuck::cast_slice(&words));
            let g = &st.adam[kind];
            let sb = bind(
                &dev,
                &self.scatter_pipeline,
                "densify_scatter",
                &[
                    &su, actions, &cum, &src[kind], &g.m1, &g.m2, &dp, &dm1, &dm2,
                ],
            );
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.scatter_pipeline);
                pass.set_bind_group(0, &sb, &[]);
                let (x, y) = groups_2d(n as u32);
                pass.dispatch_workgroups(x, y, 1);
            }
            keep_alive.push((su, sb));
            out.push((dp, dm1, dm2));
        }
        queue.submit(Some(enc.finish()));
        drop(keep_alive);

        // 4. Rebuild around the new buffers (no upload).
        let ctx = self
            .state
            .take()
            .expect("trainer state")
            .renderer
            .into_context();
        let mut it = out.into_iter();
        let (pt, mt1, mt2) = it.next().expect("transforms");
        let (po, mo1, mo2) = it.next().expect("opacity");
        let (ps, ms1, ms2) = it.next().expect("sh");
        let scene = GpuScene::from_buffers(pt, po, ps, n_after, self.sh_degree);
        let renderer = Renderer::from_gpu_scene(ctx, scene, self.width, self.height)?;
        self.build_state(renderer, Some([(mt1, mt2), (mo1, mo2), (ms1, ms2)]))?;
        Ok(n_after)
    }

    /// Another training view, in the middle of a run (a camera still
    /// filming): it is drawn from the next step on. `image` is RGBA8 with R in
    /// the low byte, at the other views' size.
    pub fn add_view(&mut self, view: View, image: Vec<u32>) -> Result<(), TrainError> {
        let (w, h) = (view.camera.camera.width, view.camera.camera.height);
        if (w, h) != (self.width, self.height) {
            return Err(TrainError::MixedResolution(self.width, self.height, w, h));
        }
        if image.len() != w as usize * h as usize {
            return Err(TrainError::Images(1, w, h));
        }
        if self.appearance.is_some() || !self.depth_host.is_empty() {
            return Err(TrainError::FixedViews);
        }
        self.order.push(self.views.len());
        self.views.push(view);
        self.gt_host.push(image);
        self.pose_adam.push(Default::default());
        Ok(())
    }

    /// Train every other step on one of the `n` views added last, in turn
    /// (0: on none in particular): where a camera still filming looks.
    pub fn set_recent(&mut self, n: usize) {
        self.recent = n;
    }

    /// Replace the cameras of all training views, e.g. by a better estimate
    /// of their poses, one per view in the order they were added.
    pub fn set_cameras(&mut self, cameras: &[CameraView]) -> Result<(), TrainError> {
        if cameras.len() != self.views.len() {
            return Err(TrainError::Images(
                self.views.len(),
                self.width,
                self.height,
            ));
        }
        for (view, camera) in self.views.iter_mut().zip(cameras) {
            view.camera = *camera;
        }
        self.pose_adam.fill(Default::default());
        Ok(())
    }

    /// Append gaussians (of the scene's SH degree or lower) to the scene, in
    /// the middle of a run: the others keep their Adam state, the new ones
    /// start from none.
    pub fn append(&mut self, new: &Scene) -> Result<(), TrainError> {
        if new.gaussians.is_empty() {
            return Ok(());
        }
        let mut new = new.clone();
        new.sh_degree = self.sh_degree;
        let packed = PackedScene::from_scene(&new);
        let st = self.state.take().expect("trainer state");
        let n = st.renderer.num_gaussians();
        let n_after = n + packed.num_gaussians;
        let params = st.renderer.param_buffers();
        let old = [
            params.transforms.clone(),
            params.opacity.clone(),
            params.sh.clone(),
        ];
        let (dev, queue) = (
            st.renderer.ctx.device.clone(),
            st.renderer.ctx.queue.clone(),
        );
        let cpc2 = (self.sh_degree as usize + 1).pow(2);
        let groups = [
            (10, &packed.transforms),
            (1, &packed.opacity),
            (3 * cpc2, &packed.sh),
        ];
        let mut enc = dev.create_command_encoder(&Default::default());
        let mut out = Vec::with_capacity(3);
        for (kind, (stride, added)) in groups.into_iter().enumerate() {
            let (len, len_after) = ((n * stride * 4) as u64, (n_after * stride * 4) as u64);
            // New buffers are zeroed: the new gaussians' moments.
            let grown = |label: &str| storage(&dev, label, len_after);
            let (p, m1, m2) = (grown("params"), grown("adam_m1"), grown("adam_m2"));
            let g = &st.adam[kind];
            for (from, to) in [(&old[kind], &p), (&g.m1, &m1), (&g.m2, &m2)] {
                enc.copy_buffer_to_buffer(from, 0, to, 0, len);
            }
            queue.write_buffer(&p, len, bytemuck::cast_slice(added));
            out.push((p, m1, m2));
        }
        queue.submit(Some(enc.finish()));
        let mut it = out.into_iter();
        let (pt, mt1, mt2) = it.next().expect("transforms");
        let (po, mo1, mo2) = it.next().expect("opacity");
        let (ps, ms1, ms2) = it.next().expect("sh");
        let scene = GpuScene::from_buffers(pt, po, ps, n_after, self.sh_degree);
        let renderer =
            Renderer::from_gpu_scene(st.renderer.into_context(), scene, self.width, self.height)?;
        self.build_state(renderer, Some([(mt1, mt2), (mo1, mo2), (ms1, ms2)]))
    }

    /// The training views with their current poses (refined when
    /// `TrainConfig::pose_lr` is on).
    pub fn train_views(&self) -> &[View] {
        &self.views
    }

    /// Mean L1 loss over the steps since the last call (reads the device).
    pub fn take_mean_loss(&mut self) -> f32 {
        pollster::block_on(self.take_mean_loss_async()).unwrap_or(0.0)
    }

    /// [`Trainer::take_mean_loss`] without blocking (for a browser).
    pub async fn take_mean_loss_async(&mut self) -> Result<f32, TrainError> {
        let host = std::mem::take(&mut self.host_loss_acc);
        let st = self.st();
        let (dev, queue) = (&st.renderer.ctx.device, &st.renderer.ctx.queue);
        let v = read_f32(dev, queue, &self.loss_acc, 1).await?;
        let bits = v.first().map(|x| x.to_bits()).unwrap_or(0) as u64 + host;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.clear_buffer(&self.loss_acc, 0, None);
        queue.submit(Some(enc.finish()));
        let steps = self.loss_steps.max(1);
        self.loss_steps = 0;
        Ok(bits as f32 * 1e-6 / steps as f32)
    }

    /// Change the length of the run while it goes, e.g. once the device's
    /// speed is known (see [`TrainConfig::stretch`]).
    pub fn set_total_steps(&mut self, steps: usize) {
        self.cfg.stretch(steps);
    }

    /// The length of the run in steps.
    pub fn total_steps(&self) -> usize {
        self.cfg.steps
    }

    /// The device it runs on.
    pub fn context(&self) -> &GpuContext {
        &self.st().renderer.ctx
    }

    /// Give the GPU context back, the run over (e.g. to show its scene).
    pub fn into_context(self) -> GpuContext {
        self.state.expect("trainer state").renderer.into_context()
    }

    /// Render a view of the training size without blocking or reading it
    /// back: the image is left in the returned renderer's
    /// [`Renderer::output`], to be shown from there. For watching a run in a
    /// browser, between two steps.
    pub async fn render_async(&mut self, view: &CameraView) -> Result<&Renderer, TrainError> {
        let bg = self.cfg.background;
        let r = &mut self.state.as_mut().expect("trainer state").renderer;
        r.render_async(view, bg).await?;
        Ok(r)
    }

    /// Render a view (with image readback), e.g. for evaluation.
    pub fn render(&mut self, view: &CameraView) -> Image {
        let bg = self.cfg.background;
        let r = &mut self.state.as_mut().expect("trainer state").renderer;
        r.set_skip_readback(false);
        let img = r.render(view, bg);
        r.set_skip_readback(true);
        img
    }

    /// GPU memory summary from the allocator (backends that expose one):
    /// allocated / reserved MiB and the largest buffers grouped by label.
    pub fn memory_report(&self) -> Option<String> {
        let dev = &self.st().renderer.ctx.device;
        // Let wgpu release buffers dropped since the last maintain.
        dev.poll(wgpu::PollType::wait_indefinitely()).ok();
        let report = dev.generate_allocator_report()?;
        let mut by_name: std::collections::BTreeMap<String, (u64, usize)> = Default::default();
        for a in &report.allocations {
            let e = by_name.entry(a.name.clone()).or_default();
            e.0 += a.size;
            e.1 += 1;
        }
        let mut top: Vec<(String, (u64, usize))> = by_name.into_iter().collect();
        top.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        let mut line = format!(
            "gpu mem: allocated {:.0} MiB, reserved {:.0} MiB |",
            mib(report.total_allocated_bytes),
            mib(report.total_reserved_bytes)
        );
        for (name, (bytes, count)) in top.iter().take(12) {
            line.push_str(&format!(" {name} {:.0}x{count}", mib(*bytes)));
        }
        Some(line)
    }

    /// Download the current gaussians as a [`Scene`].
    pub fn scene(&self) -> Scene {
        self.to_scene(self.st().renderer.read_params())
    }

    /// [`Trainer::scene`] without blocking (for a browser).
    pub async fn scene_async(&self) -> Result<Scene, TrainError> {
        Ok(self.to_scene(self.st().renderer.read_params_async().await?))
    }

    fn to_scene(&self, (t, o, sh): (Vec<f32>, Vec<f32>, Vec<f32>)) -> Scene {
        let group = |stride: usize, values: Vec<f32>| Group {
            stride,
            m1: Vec::new(),
            m2: Vec::new(),
            values,
        };
        let cpc2 = ((self.sh_degree + 1) * (self.sh_degree + 1)) as usize;
        population_to_scene(
            &Population {
                transforms: group(10, t),
                opacity: group(1, o),
                sh: group(3 * cpc2, sh),
            },
            self.sh_degree,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;
    use visloc_gsplat_core::lens::{Lens, Projection};

    /// The depth-normal loss on the CPU in f64 (normal_loss.wgsl's), the
    /// points along `rays`.
    fn normal_loss_cpu(
        w: usize,
        h: usize,
        rays: &[Vector3<f64>],
        coef: f64,
        geo: &[f64],
        alpha: &[f64],
    ) -> f64 {
        let point = |x: usize, y: usize| {
            let i = y * w + x;
            rays[i] * (geo[i * 4 + 3] / alpha[i].max(1e-6))
        };
        let mut sum = 0.0;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                if [i, i - 1, i + 1, i - w, i + w]
                    .iter()
                    .any(|&j| alpha[j] <= 0.5)
                {
                    continue;
                }
                let c =
                    (point(x + 1, y) - point(x - 1, y)).cross(&(point(x, y + 1) - point(x, y - 1)));
                if c.norm() <= 1e-12 {
                    continue;
                }
                let nd = c.normalize();
                let s = if nd.dot(&point(x, y)) > 0.0 {
                    -1.0
                } else {
                    1.0
                };
                let big_n = Vector3::new(geo[i * 4], geo[i * 4 + 1], geo[i * 4 + 2]);
                sum += 1.0 - s * big_n.dot(&nd);
            }
        }
        coef * sum
    }

    /// Views and gaussians added in the middle of a run: the old gaussians
    /// keep their parameters, the new ones arrive as given, and training goes
    /// on over all views.
    #[test]
    fn a_run_grows_by_views_and_gaussians() {
        let Some(ctx) = visloc_gsplat_render::try_context() else {
            eprintln!("skipping: no GPU adapter");
            return;
        };
        let (w, h) = (32u32, 24u32);
        let points = |x: f32| -> Scene {
            let points: Vec<_> = (0..40)
                .map(|i| crate::init::ColoredPoint {
                    position: Vector3::new(
                        x + (i % 8) as f32 * 0.1 - 0.4,
                        (i / 8) as f32 * 0.1 - 0.2,
                        2.0,
                    ),
                    rgb: [200, 100, 50],
                })
                .collect();
            crate::init::seed_scene(&points, 1)
        };
        let view = |x: f32| View {
            name: format!("{x}"),
            camera: CameraView::new(
                nalgebra::Matrix3::identity(),
                Vector3::new(-x, 0.0, 0.0),
                PinholeCamera::new(w, h, 30.0, 30.0, 16.0, 12.0),
            ),
            image_path: Default::default(),
        };
        let image = || vec![0xff40_80c0u32; (w * h) as usize];
        let cfg = TrainConfig {
            steps: 100,
            densify: None,
            ..TrainConfig::default()
        };
        let mut t =
            Trainer::from_images(ctx, vec![view(0.0)], vec![image()], &points(0.0), cfg).unwrap();
        for _ in 0..5 {
            t.step().unwrap();
        }
        let before = t.scene();
        let new = points(1.0);
        t.append(&new).unwrap();
        t.add_view(view(1.0), image()).unwrap();
        assert!(t.add_view(view(1.0), vec![0; 5]).is_err());
        let after = t.scene();
        assert_eq!(after.gaussians.len(), 80);
        for (a, b) in after
            .gaussians
            .iter()
            .zip(before.gaussians.iter().chain(&new.gaussians))
        {
            assert!((a.mean - b.mean).norm() < 1e-6);
        }
        t.take_mean_loss();
        t.step().unwrap();
        t.step().unwrap();
        let first = t.take_mean_loss();
        t.set_recent(1);
        for _ in 0..60 {
            t.step().unwrap();
        }
        t.take_mean_loss();
        t.step().unwrap();
        t.step().unwrap();
        let last = t.take_mean_loss();
        assert!(last < first, "{first} -> {last}");
        // The new gaussians train too.
        let moved = (t.scene().gaussians[60].mean - new.gaussians[20].mean).norm();
        assert!(moved > 0.0);
    }

    /// The wgpu depth-normal loss's gradients through a pinhole, a
    /// distorted pinhole and a fisheye, against central differences of the
    /// f64 loss on made-up geometry channels: a bumpy wall seen through each
    /// lens's rays, at its depth, with a few transparent pixels.
    #[test]
    fn gpu_normal_loss_follows_the_lens() {
        let Some(ctx) = visloc_gsplat_render::try_context() else {
            eprintln!("skipping: no GPU adapter");
            return;
        };
        let (dev, queue) = (&ctx.device, &ctx.queue);
        let (w, h) = (24u32, 20u32);
        let npix = (w * h) as usize;
        let base = PinholeCamera::new(w, h, 20.0, 20.0, 11.5, 9.5);
        let cams = [
            ("pinhole", base),
            (
                "radtan",
                base.with_lens(Lens::new(
                    Projection::Pinhole,
                    [-0.2, 0.05, 0.0, 0.0, 0.002, -0.001, 0.0, 0.0],
                )),
            ),
            (
                "fisheye",
                base.with_lens(Lens::new(
                    Projection::Equidistant,
                    [0.03, -0.01, 0.002, 0.0, 0.0, 0.0, 0.0, 0.0],
                )),
            ),
        ];
        let mut nl = NormalLoss::new(dev, w * h);
        for (name, cam) in cams {
            let rays: Vec<Vector3<f64>> = lens_rays(&cam)
                .iter()
                .map(|r| Vector3::new(r[0], r[1], r[2]).cast::<f64>())
                .collect();
            // A wall z = 4 + 0.3 x + bumps, at the lens's depth along each
            // ray (z through a pinhole projection, the distance through an
            // equidistant one); N a perturbed normal, both times alpha.
            let mut geo = vec![0.0f32; npix * 4];
            let mut final_t = vec![0.0f32; npix];
            for i in 0..npix {
                let (x, y) = ((i % w as usize) as f64, (i / w as usize) as f64);
                let r = rays[i];
                let z = 4.0 + 0.3 * r.x / r.z * 4.0 + 0.05 * (0.7 * x).sin() * (0.5 * y).cos();
                let depth = z / r.z;
                let alpha = if i % 37 == 5 {
                    0.3
                } else {
                    0.8 + 0.15 * (0.3 * x + 0.2 * y).sin()
                };
                let n = Vector3::new(-0.3 + 0.1 * (0.4 * y).sin(), 0.05 * (0.6 * x).cos(), -1.0)
                    .normalize();
                for k in 0..3 {
                    geo[i * 4 + k] = (alpha * n[k]) as f32;
                }
                geo[i * 4 + 3] = (alpha * depth) as f32;
                final_t[i] = (1.0 - alpha) as f32;
            }
            let out_geo = storage(dev, "out_geo", npix as u64 * 16);
            queue.write_buffer(&out_geo, 0, bytemuck::cast_slice(&geo));
            let ft = storage(dev, "final_t", npix as u64 * 4);
            queue.write_buffer(&ft, 0, bytemuck::cast_slice(&final_t));
            let d_geo = storage(dev, "d_geo", npix as u64 * 16);
            let coef = 0.7 / npix as f32;
            let mut enc =
                dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                nl.encode(dev, queue, &mut pass, &cam, coef, &out_geo, &ft, &d_geo);
            }
            let staging = dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: npix as u64 * 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(&d_geo, 0, &staging, 0, npix as u64 * 16);
            queue.submit(Some(enc.finish()));
            let slice = staging.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            dev.poll(wgpu::PollType::wait_indefinitely()).ok();
            let gpu: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();

            let geo64: Vec<f64> = geo.iter().map(|&v| f64::from(v)).collect();
            let alpha: Vec<f64> = final_t.iter().map(|&t| 1.0 - f64::from(t)).collect();
            let coef = f64::from(coef);
            let (w, h) = (w as usize, h as usize);
            let (mut worst, mut scale) = ([0.0f64; 2], [0.0f64; 2]);
            for (j, &g) in gpu.iter().enumerate() {
                let hh = 1e-6 * geo64[j].abs().max(1.0);
                let mut plus = geo64.clone();
                plus[j] += hh;
                let mut minus = geo64.clone();
                minus[j] -= hh;
                let want = (normal_loss_cpu(w, h, &rays, coef, &plus, &alpha)
                    - normal_loss_cpu(w, h, &rays, coef, &minus, &alpha))
                    / (2.0 * hh);
                // Channel 0: the normal, 1: the depth.
                let c = usize::from(j % 4 == 3);
                scale[c] = scale[c].max(want.abs());
                worst[c] = worst[c].max((f64::from(g) - want).abs());
            }
            let rel = [worst[0] / scale[0], worst[1] / scale[1]];
            eprintln!(
                "{name}: d_normal off by {:.2e}, d_depth by {:.2e}",
                rel[0], rel[1]
            );
            assert!(rel[0] < 1e-4, "{name}: d_normal off by {:.2e}", rel[0]);
            assert!(rel[1] < 1e-3, "{name}: d_depth off by {:.2e}", rel[1]);
        }
        // One ray buffer per lens camera.
        assert_eq!(nl.rays.len(), 2);
    }

    #[test]
    fn lidar_view_lines_parse() {
        // A face 90 deg to the left of a camera at the origin: world -> camera
        // turns +y (left) into +z (forward).
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let line = format!("0000000764_f1 {h} {h} 0 0 0 0 0 306.5 306.5 306.5 92.5");
        let (name, view) = super::parse_lidar_view(&line, 613, 185).unwrap().unwrap();
        assert_eq!(name, "0000000764_f1");
        let c = view.world_to_camera_point(nalgebra::Vector3::new(0.0, 1.0, 0.0));
        assert!(
            (c - nalgebra::Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-6,
            "{c:?}"
        );
        assert_eq!((view.camera.width, view.camera.height), (613, 185));
        assert_eq!(view.camera.fx, 306.5);
        assert!(super::parse_lidar_view("  # a comment", 1, 1)
            .unwrap()
            .is_none());
        assert!(super::parse_lidar_view("", 1, 1).unwrap().is_none());
        assert!(super::parse_lidar_view("v 1 0 0 0 0 0 0 1 1 1", 1, 1).is_err());
        assert!(super::parse_lidar_view("v 1 0 0 0 0 0 0 1 1 1 x", 1, 1).is_err());
    }

    /// depth_prior.wgsl's gradient against `coef sign(D - P) / P`: zero
    /// where there is no prior, set or added to what d_geo holds.
    #[test]
    fn gpu_depth_prior_gradient() {
        let Some(ctx) = visloc_gsplat_render::try_context() else {
            eprintln!("skipping: no GPU adapter");
            return;
        };
        let (dev, queue) = (&ctx.device, &ctx.queue);
        let npix = 700u32; // more than one workgroup, not a multiple of 256
        let n = npix as usize;
        let geo: Vec<[f32; 4]> = (0..n)
            .map(|i| [0.1, 0.2, 0.3, 2.0 + (i % 7) as f32 * 0.5])
            .collect();
        let prior: Vec<f32> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    1.0 + (i % 5) as f32
                }
            })
            .collect();
        let before: Vec<[f32; 4]> = (0..n).map(|i| [1.0, 2.0, 3.0, i as f32]).collect();
        let pipe = pipeline(
            dev,
            "depth_prior",
            include_str!("shaders/depth_prior.wgsl"),
            "depth_prior",
        );
        let uniforms = uniform(dev, "u", 16);
        let out_geo = storage(dev, "out_geo", n as u64 * 16);
        let prior_buf = storage(dev, "prior", n as u64 * 4);
        let d_geo = storage(dev, "d_geo", n as u64 * 16);
        queue.write_buffer(&out_geo, 0, bytemuck::cast_slice(&geo));
        queue.write_buffer(&prior_buf, 0, bytemuck::cast_slice(&prior));
        let coef = 0.25f32;
        for accumulate in [0u32, 1] {
            queue.write_buffer(&d_geo, 0, bytemuck::cast_slice(&before));
            let pu = PriorUniforms {
                npix,
                coef,
                accumulate,
                _pad: 0,
            };
            queue.write_buffer(&uniforms, 0, bytemuck::bytes_of(&pu));
            let bg = bind(
                dev,
                &pipe,
                "depth_prior",
                &[&uniforms, &out_geo, &prior_buf, &d_geo],
            );
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                let (x, y) = groups_2d(npix);
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
            queue.submit(Some(enc.finish()));
            let got = pollster::block_on(read_f32(dev, queue, &d_geo, n * 4)).expect("read back");
            for i in 0..n {
                let p = prior[i];
                let diff = geo[i][3] - p;
                // WGSL's sign(0) is 0 (Rust's signum(0.0) is 1).
                let g = if p > 0.0 && diff != 0.0 {
                    coef * diff.signum() / p
                } else {
                    0.0
                };
                let want = if accumulate == 1 {
                    [before[i][0], before[i][1], before[i][2], before[i][3] + g]
                } else {
                    [0.0, 0.0, 0.0, g]
                };
                for k in 0..4 {
                    assert!(
                        (got[i * 4 + k] - want[k]).abs() < 1e-6,
                        "accumulate {accumulate}, pixel {i}, channel {k}: {} vs {}",
                        got[i * 4 + k],
                        want[k]
                    );
                }
            }
        }
    }

    /// A prior map of another size is resampled by nearest neighbour; bad
    /// depths read as 0 and malformed files as none.
    #[test]
    fn depth_map_files() {
        let dir = std::env::temp_dir().join(format!("depth_map_files_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, w: u32, h: u32, values: &[f32]| {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&w.to_le_bytes());
            bytes.extend_from_slice(&h.to_le_bytes());
            for v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let half = write("half.bin", 2, 1, &[3.0, f32::NAN]);
        assert_eq!(
            read_depth_map(&half, 4, 2),
            Some(vec![3.0, 3.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0])
        );
        let same = write("same.bin", 2, 2, &[1.0, -1.0, 2.0, 4.0]);
        assert_eq!(read_depth_map(&same, 2, 2), Some(vec![1.0, 0.0, 2.0, 4.0]));
        let short = write("short.bin", 2, 2, &[1.0]);
        assert_eq!(read_depth_map(&short, 2, 2), None);
        assert_eq!(read_depth_map(&dir.join("missing.bin"), 2, 2), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
