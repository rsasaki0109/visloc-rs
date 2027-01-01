//! A Gaussian splat of the last model, trained on the device: the registered
//! photos and the mapper's points into `visloc-gsplat-train`'s wgpu trainer,
//! with a schedule short enough for a phone (`TrainConfig::quick_preset`).
//! In the page the trainer runs on WebGPU in the worker and draws itself into
//! a canvas as it goes (`Session::splat_start`); natively
//! `examples/photos.rs --splat` runs the same code.

use image::imageops::FilterType;
use image::RgbImage;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use visloc_gsplat_core::camera::{CameraView, PinholeCamera};
use visloc_gsplat_core::gaussian::Scene;
use visloc_gsplat_train::dataset::View;
use visloc_gsplat_train::init::{seed_scene, ColoredPoint};
use visloc_gsplat_train::undistort::Undistort;

use crate::Model;

/// How the splat is trained.
#[derive(Debug, Clone)]
pub struct SplatOptions {
    /// The long side of the training images, in pixels (at most the photos'
    /// working size).
    pub max_image_size: u32,
    /// Optimisation steps, one photo each.
    pub steps: usize,
    /// Growth stops at this many gaussians.
    pub max_gaussians: usize,
    /// Spherical-harmonic degree of the colours.
    pub sh_degree: u32,
}

impl Default for SplatOptions {
    fn default() -> Self {
        Self {
            max_image_size: 480,
            steps: 1200,
            max_gaussians: 60_000,
            sh_degree: 1,
        }
    }
}

/// What the trainer starts from.
pub struct SplatInput {
    /// The registered photos' cameras, at the training size.
    pub views: Vec<View>,
    /// Their images, RGBA8 with R in the low byte.
    pub images: Vec<Vec<u32>>,
    /// Gaussians on the mapper's points.
    pub init: Scene,
}

/// The registered photos and the points of `model`, scaled to the training
/// size: `images[i]` is photo `i` at its working size, as the lens gave it.
pub fn splat_input(
    model: &Model,
    images: &[RgbImage],
    options: &SplatOptions,
) -> Result<SplatInput, String> {
    let first = model.cameras.first().ok_or("no registered photos")?;
    let (w0, h0) = images
        .get(first.index)
        .ok_or("the photos' images are gone")?
        .dimensions();
    let s = (f64::from(options.max_image_size) / f64::from(w0.max(h0))).min(1.0);
    let size = |v: u32| ((f64::from(v) * s).round() as u32).max(1);
    let (w, h) = (size(w0), size(h0));
    let (sx, sy) = (f64::from(w) / f64::from(w0), f64::from(h) / f64::from(h0));
    let (fx, fy, cx, cy) = model.intrinsics;
    let camera = PinholeCamera::new(
        w,
        h,
        (fx * sx) as f32,
        (fy * sy) as f32,
        (cx * sx) as f32,
        (cy * sy) as f32,
    );
    let undistort = Undistort::new(&model.lens)?;
    let mut views = Vec::with_capacity(model.cameras.len());
    let mut packed = Vec::with_capacity(model.cameras.len());
    for c in &model.cameras {
        let [qw, qx, qy, qz] = c.quaternion;
        let rotation = UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz))
            .to_rotation_matrix()
            .into_inner()
            .cast::<f32>();
        let translation = Vector3::from(c.translation).cast::<f32>();
        views.push(View {
            name: c.index.to_string(),
            camera: CameraView::new(rotation, translation, camera),
            image_path: Default::default(),
        });
        let (straight, small);
        let img = if undistort.is_identity() {
            &images[c.index]
        } else {
            straight = undistort.image(&images[c.index]);
            &straight
        };
        let img = if (w, h) == img.dimensions() {
            img
        } else {
            small = image::imageops::resize(img, w, h, FilterType::Triangle);
            &small
        };
        packed.push(
            img.pixels()
                .map(|p| u32::from_le_bytes([p[0], p[1], p[2], 255]))
                .collect(),
        );
    }
    let points: Vec<ColoredPoint> = model
        .points
        .iter()
        .map(|p| ColoredPoint {
            position: Vector3::from(p.xyz).cast::<f32>(),
            rgb: p.colour,
        })
        .collect();
    if points.is_empty() {
        return Err("the model has no points".into());
    }
    Ok(SplatInput {
        views,
        images: packed,
        init: seed_scene(&points, options.sh_degree),
    })
}

#[cfg(target_arch = "wasm32")]
pub use web::SplatRun;

#[cfg(target_arch = "wasm32")]
pub(crate) mod web {
    use super::*;
    use crate::capture::{preview_config, Capture, CaptureCamera, Growth, PREVIEW_RECENT};
    use crate::live::WorldToCamera;
    use nalgebra::{Matrix3, Vector2};
    use visloc_gsplat_core::{ply, splat};
    use visloc_gsplat_render::gpu::kernel_failure;
    use visloc_gsplat_render::{read_many_async, GpuContext, Present, Renderer};
    use visloc_gsplat_train::config::TrainConfig;
    use visloc_gsplat_train::trainer::Trainer;
    use wasm_bindgen::prelude::*;

    fn err(message: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&message.to_string())
    }

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = console, js_name = error)]
        fn console_error(message: &str);
    }

    /// What matters of a browser's GPU error, short enough for the page's
    /// status line: Safari's goes on with the whole generated shader.
    fn short(message: &str) -> String {
        let line = message
            .lines()
            .find(|l| l.contains("error:"))
            .unwrap_or(message);
        line.trim().chars().take(200).collect()
    }

    /// Fails if the browser could not build one of the kernels: without it
    /// the training would go on and come to nothing.
    async fn check_kernels() -> Result<(), JsValue> {
        match kernel_failure().await {
            Some((name, message)) => {
                console_error(&format!("GPU kernel {name}: {message}"));
                Err(err(format!(
                    "this browser cannot run the GPU shader \"{name}\": {}",
                    short(&message)
                )))
            }
            None => Ok(()),
        }
    }

    /// `[qw, qx, qy, qz, tx, ty, tz]` of a camera in the world.
    fn world_to_camera(pose: &[f64]) -> Result<WorldToCamera, JsValue> {
        let &[qw, qx, qy, qz, tx, ty, tz] = pose else {
            return Err(err("a pose is 7 numbers"));
        };
        Ok(WorldToCamera {
            rotation: UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz)),
            translation: Vector3::new(tx, ty, tz),
        }
        .inverse())
    }

    /// The rows of `[R | t]`, then the focal length in training pixels.
    fn flat(view: &CameraView) -> Vec<f32> {
        let mut out: Vec<f32> = (0..3)
            .flat_map(|r| {
                let m = &view.rotation;
                [m[(r, 0)], m[(r, 1)], m[(r, 2)], view.translation[r]]
            })
            .collect();
        out.push(view.camera.fx);
        out
    }

    /// A splat from a live VIO session ([`Capture`]): `add` its keyframes,
    /// `refine` the path now and then, and train on them: `preview` for a run
    /// that grows with the capture ([`SplatRun::grow`]), `train` for a fresh
    /// one on everything.
    #[wasm_bindgen]
    pub struct Live {
        capture: Capture,
        pending: Vec<Growth>,
        moved: bool,
        max_gaussians: usize,
    }

    #[wasm_bindgen]
    impl Live {
        /// The tracker's camera ([`CaptureCamera`]) as `[fx, fy, cx, cy, k1,
        /// k2, p1, p2]`; training images at a long side of `max_size`.
        #[wasm_bindgen(constructor)]
        pub fn new(
            width: u32,
            height: u32,
            camera: &[f64],
            max_size: u32,
            max_gaussians: u32,
        ) -> Result<Live, JsValue> {
            let &[fx, fy, cx, cy, k1, k2, p1, p2] = camera else {
                return Err(err("a camera is 8 numbers"));
            };
            let camera = CaptureCamera {
                width,
                height,
                focal: [fx, fy],
                centre: [cx, cy],
                distortion: [k1, k2, p1, p2],
            };
            let options = SplatOptions {
                max_image_size: max_size,
                ..SplatOptions::default()
            };
            Ok(Self {
                capture: Capture::new(camera, options),
                pending: Vec::new(),
                moved: false,
                max_gaussians: max_gaussians as usize,
            })
        }

        /// A keyframe: `pose` the camera in the tracker's world as `[qw, qx,
        /// qy, qz, tx, ty, tz]`, `rgba` the frame it tracked, its tracks (ids,
        /// xy pairs) and the landmarks in its window (ids, xyz triples).
        /// Returns how many earlier keyframes it was matched to.
        pub fn add(
            &mut self,
            pose: &[f64],
            rgba: &[u8],
            track_ids: &[u32],
            track_xy: &[f32],
            landmark_ids: &[u32],
            landmarks: &[f32],
        ) -> Result<u32, JsValue> {
            let tracks = track_ids
                .iter()
                .zip(track_xy.chunks_exact(2))
                .map(|(&id, p)| (u64::from(id), Vector2::new(p[0].into(), p[1].into())))
                .collect();
            let landmarks: Vec<_> = landmark_ids
                .iter()
                .zip(landmarks.chunks_exact(3))
                .map(|(&id, p)| {
                    let x = Vector3::new(p[0].into(), p[1].into(), p[2].into());
                    (u64::from(id), x)
                })
                .collect();
            let growth = self
                .capture
                .add(world_to_camera(pose)?, rgba, tracks, &landmarks)
                .map_err(err)?;
            let matched = growth.matched as u32;
            self.pending.push(growth);
            Ok(matched)
        }

        /// Keyframes so far.
        #[wasm_bindgen(getter)]
        pub fn keyframes(&self) -> u32 {
            self.capture.len() as u32
        }

        /// Landmarks mapped so far.
        #[wasm_bindgen(getter)]
        pub fn mapped(&self) -> u32 {
            self.capture.map_size() as u32
        }

        /// Refine the path on everything so far; returns `[focal factor, rms
        /// reprojection error in pixels]`.
        pub fn refine(&mut self) -> Result<Vec<f64>, JsValue> {
            let report = self.capture.refine().map_err(err)?;
            self.moved = true;
            Ok(report.to_vec())
        }

        /// What the tracker's camera at `pose` (as in `add`) sees of the
        /// splat, for [`SplatRun::render`]: 12 numbers of the pose, then the
        /// focal length for a canvas of the training size.
        pub fn look(&self, pose: &[f64]) -> Result<Vec<f32>, JsValue> {
            Ok(flat(&self.capture.look(&world_to_camera(pose)?)))
        }

        /// Keyframe `i` as `look` gives it.
        pub fn keyframe(&self, i: u32) -> Result<Vec<f32>, JsValue> {
            let cameras = self.capture.cameras();
            cameras
                .get(i as usize)
                .map(flat)
                .ok_or_else(|| err("no such keyframe"))
        }

        /// A run to watch while filming, on what there is so far. It keeps
        /// growing at a steady rate, up to half the gaussians.
        pub async fn preview(
            &mut self,
            canvas: web_sys::OffscreenCanvas,
        ) -> Result<SplatRun, JsValue> {
            let input = self.capture.preview().map_err(err)?;
            self.pending.clear();
            self.moved = false;
            let cfg = preview_config(self.max_gaussians / 2);
            let mut run = SplatRun::start(input, cfg, canvas).await?;
            run.trainer()?.set_recent(PREVIEW_RECENT);
            Ok(run)
        }

        /// A fresh run on all keyframes, `steps` long.
        pub async fn train(
            &self,
            canvas: web_sys::OffscreenCanvas,
            steps: u32,
        ) -> Result<SplatRun, JsValue> {
            let input = self.capture.input().map_err(err)?;
            let cfg = TrainConfig::quick_preset(steps as usize, self.max_gaussians);
            SplatRun::start(input, cfg, canvas).await
        }
    }

    /// A splat being trained, then shown, on a canvas: `step` until `done`
    /// reaches `total`, `render` between steps to watch it, `finish` for the
    /// files and a view at the canvas's display size. Every promise must be
    /// awaited before the next call.
    #[wasm_bindgen]
    pub struct SplatRun {
        device: wgpu::Device,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        present: Present,
        /// While training.
        trainer: Option<Trainer>,
        /// Once finished, or paused.
        viewer: Option<Renderer>,
        /// The training images' size.
        training: (u32, u32),
        width: u32,
        height: u32,
    }

    /// The device goes with the run, and everything on it: dropping the handles
    /// alone leaves that to the JavaScript garbage collector.
    impl Drop for SplatRun {
        fn drop(&mut self) {
            self.device.destroy();
        }
    }

    impl SplatRun {
        pub(crate) async fn start(
            input: SplatInput,
            cfg: TrainConfig,
            canvas: web_sys::OffscreenCanvas,
        ) -> Result<Self, JsValue> {
            let camera = input.views[0].camera.camera;
            let (mut run, ctx) = Self::blank(canvas, camera.width, camera.height).await?;
            let trainer = Trainer::from_images(ctx, input.views, input.images, &input.init, cfg)
                .map_err(err)?;
            run.trainer = Some(trainer);
            Ok(run)
        }

        /// The canvas on a GPU device, with no splat yet.
        async fn blank(
            canvas: web_sys::OffscreenCanvas,
            width: u32,
            height: u32,
        ) -> Result<(Self, GpuContext), JsValue> {
            canvas.set_width(width);
            canvas.set_height(height);
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let surface = instance
                .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas))
                .map_err(err)?;
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: Some(&surface),
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|e| err(format!("no WebGPU adapter: {e}")))?;
            let ctx = GpuContext::from_adapter(instance, &adapter)
                .await
                .map_err(err)?;
            ctx.device
                .on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
                    console_error(&format!("WebGPU: {e}"));
                }));
            let mut config = surface
                .get_default_config(&adapter, width, height)
                .ok_or_else(|| err("the canvas does not take this adapter"))?;
            // Splat colours are display values: an 8-bit target without the
            // sRGB encode shows them as they are.
            let caps = surface.get_capabilities(&adapter);
            if let Some(f) = caps.formats.iter().find(|f| !f.has_srgb_suffix()) {
                config.format = *f;
            }
            surface.configure(&ctx.device, &config);
            let present = Present::new(&ctx.device, config.format);
            let run = Self {
                device: ctx.device.clone(),
                surface,
                config,
                present,
                trainer: None,
                viewer: None,
                training: (width, height),
                width,
                height,
            };
            Ok((run, ctx))
        }

        fn resize(&mut self, ctx: &GpuContext, width: u32, height: u32) {
            (self.width, self.height) = (width, height);
            (self.config.width, self.config.height) = (width, height);
            self.surface.configure(&ctx.device, &self.config);
        }

        fn trainer(&mut self) -> Result<&mut Trainer, JsValue> {
            self.trainer
                .as_mut()
                .ok_or_else(|| err("the splat is finished"))
        }
    }

    #[wasm_bindgen]
    impl SplatRun {
        /// A finished splat again, from the PLY of `finish` or `pause`, for
        /// `render` to draw at `width` x `height`.
        pub async fn open(
            canvas: web_sys::OffscreenCanvas,
            ply: Vec<u8>,
            width: u32,
            height: u32,
        ) -> Result<SplatRun, JsValue> {
            let scene = ply::scene_from_ply(&ply).map_err(err)?;
            let (mut run, ctx) = Self::blank(canvas, width.max(1), height.max(1)).await?;
            let viewer = Renderer::new(ctx, &scene, run.width, run.height).map_err(err)?;
            run.viewer = Some(viewer);
            check_kernels().await?;
            Ok(run)
        }

        #[wasm_bindgen(getter)]
        pub fn width(&self) -> u32 {
            self.width
        }

        #[wasm_bindgen(getter)]
        pub fn height(&self) -> u32 {
            self.height
        }

        /// Up to `count` optimisation steps; resolves to `[steps done, total
        /// steps, gaussians, mean L1 loss of these steps]`.
        pub async fn step(&mut self, count: u32) -> Result<Vec<f64>, JsValue> {
            let t = self.trainer()?;
            for _ in 0..count {
                if t.steps_done() >= t.total_steps() {
                    break;
                }
                t.step_async().await.map_err(err)?;
            }
            check_kernels().await?;
            if t.num_gaussians() == 0 {
                return Err(err(
                    "the training lost every gaussian: the photos did not fit together, or the GPU failed",
                ));
            }
            let loss = t.take_mean_loss_async().await.map_err(err)?;
            Ok(vec![
                t.steps_done() as f64,
                t.total_steps() as f64,
                t.num_gaussians() as f64,
                f64::from(loss),
            ])
        }

        /// Take in what `live` gained since the last call: keyframes, the
        /// gaussians on new landmarks, and all cameras if it was refined.
        pub fn grow(&mut self, live: &mut Live) -> Result<(), JsValue> {
            let t = self.trainer()?;
            for g in live.pending.drain(..) {
                t.add_view(g.view, g.image).map_err(err)?;
                t.append(&g.seeds).map_err(err)?;
            }
            if std::mem::take(&mut live.moved) {
                t.set_cameras(&live.capture.cameras()).map_err(err)?;
            }
            Ok(())
        }

        /// Make the run `steps` long (see `TrainConfig::stretch`).
        pub fn set_total(&mut self, steps: u32) -> Result<(), JsValue> {
            self.trainer()?.set_total_steps(steps as usize);
            Ok(())
        }

        /// Draw the splat into the canvas from a camera: `pose` the rows of
        /// its world-to-camera `[R | t]` (x right, y down, z forward), the
        /// focal length in canvas pixels.
        pub async fn render(&mut self, pose: Vec<f32>, focal: f32) -> Result<(), JsValue> {
            if pose.len() != 12 {
                return Err(err("a pose is 12 numbers"));
            }
            let (w, h) = (self.width, self.height);
            let view = CameraView::new(
                Matrix3::from_fn(|r, c| pose[4 * r + c]),
                Vector3::from_fn(|r, _| pose[4 * r + 3]),
                PinholeCamera::new(w, h, focal, focal, w as f32 / 2.0, h as f32 / 2.0),
            );
            let renderer: &Renderer = match (&mut self.viewer, &mut self.trainer) {
                (Some(r), _) => {
                    r.render_async(&view, [0.0; 3]).await.map_err(err)?;
                    r
                }
                (None, Some(t)) => t.render_async(&view).await.map_err(err)?,
                (None, None) => return Err(err("no splat")),
            };
            let ctx = renderer.context();
            let frame = match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t)
                | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                _ => {
                    // Skip this frame.
                    self.surface.configure(&ctx.device, &self.config);
                    return Ok(());
                }
            };
            self.present
                .bind(&ctx.device, &ctx.queue, renderer.output(), w, h);
            let target = frame.texture.create_view(&Default::default());
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            self.present.draw(&mut encoder, &target);
            ctx.queue.submit(Some(encoder.finish()));
            ctx.queue.present(frame);
            Ok(())
        }

        /// End the run. Resolves to the splat as `[PLY, .splat]` bytes;
        /// `render` then draws at `width` x `height`.
        pub async fn finish(&mut self, width: u32, height: u32) -> Result<js_sys::Array, JsValue> {
            let out = self.pause(width, height).await?;
            self.trainer = None;
            Ok(out)
        }

        /// As `finish`, but `resume` can go on with the run.
        pub async fn pause(&mut self, width: u32, height: u32) -> Result<js_sys::Array, JsValue> {
            let t = self.trainer()?;
            let scene = t.scene_async().await.map_err(err)?;
            let ctx = t.context().clone();
            self.resize(&ctx, width.max(1), height.max(1));
            self.viewer = Some(Renderer::new(ctx, &scene, self.width, self.height).map_err(err)?);
            let out = js_sys::Array::new();
            let ply = ply::encode_ply(&scene).map_err(err)?;
            out.push(&js_sys::Uint8Array::from(&ply[..]));
            let small = splat::encode_splat(&scene).map_err(err)?;
            out.push(&js_sys::Uint8Array::from(&small[..]));
            Ok(out)
        }

        /// The picture `render` last drew of a finished or paused run, as
        /// `width` x `height` RGBA bytes.
        pub async fn picture(&self) -> Result<Vec<u8>, JsValue> {
            let r = self
                .viewer
                .as_ref()
                .ok_or_else(|| err("the splat is not finished"))?;
            let ctx = r.context();
            let len = self.width as usize * self.height as usize * 12;
            let words = read_many_async(&ctx.device, &ctx.queue, &[(r.output(), len)])
                .await
                .map_err(err)?;
            Ok(words[0]
                .chunks_exact(3)
                .flat_map(|p| {
                    let c = |v: u32| (f32::from_bits(v).clamp(0.0, 1.0) * 255.0).round() as u8;
                    [c(p[0]), c(p[1]), c(p[2]), 255]
                })
                .collect())
        }

        /// Go on with a paused run, once `set_total` has made it longer;
        /// `render` draws at the training size again.
        pub fn resume(&mut self) -> Result<(), JsValue> {
            let ctx = self.trainer()?.context().clone();
            self.viewer = None;
            let (width, height) = self.training;
            self.resize(&ctx, width, height);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Placed, Point};

    /// A 40 x 20 photo at half size: the camera scales with it, the pose is
    /// the mapper's, and only registered photos go in.
    #[test]
    fn input_is_the_registered_photos_at_the_training_size() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let model = Model {
            cameras: vec![Placed {
                index: 1,
                centre: [0.0; 3],
                rotation: [[0.0; 3]; 3],
                // 90 degrees about z: x to y
                quaternion: [h, 0.0, 0.0, h],
                translation: [1.0, 2.0, 3.0],
            }],
            points: (0..4)
                .map(|i| Point {
                    xyz: [f64::from(i), 0.0, 5.0],
                    colour: [255, 0, 0],
                    error: 0.0,
                    track: Vec::new(),
                })
                .collect(),
            lens: visloc_core::types::Camera::pinhole(1, 40, 20, 30.0, 32.0, 20.0, 10.0),
            intrinsics: (30.0, 32.0, 20.0, 10.0),
        };
        let grey = RgbImage::new(40, 20);
        let red = RgbImage::from_pixel(40, 20, image::Rgb([200, 10, 5]));
        let options = SplatOptions {
            max_image_size: 20,
            ..SplatOptions::default()
        };
        let input = splat_input(&model, &[grey, red], &options).unwrap();
        assert_eq!((input.views.len(), input.images.len()), (1, 1));
        let view = &input.views[0].camera;
        let c = view.camera;
        assert_eq!((c.width, c.height), (20, 10));
        assert_eq!((c.fx, c.fy, c.cx, c.cy), (15.0, 16.0, 10.0, 5.0));
        let p = view.world_to_camera_point(Vector3::new(1.0, 0.0, 0.0));
        assert!((p - Vector3::new(1.0, 3.0, 3.0)).norm() < 1e-6, "{p}");
        assert_eq!(input.images[0].len(), 200);
        assert_eq!(input.images[0][0].to_le_bytes(), [200, 10, 5, 255]);
        assert_eq!((input.init.len(), input.init.sh_degree), (4, 1));
    }
}
