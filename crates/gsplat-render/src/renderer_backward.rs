//! Backward pass of the forward rasterizer (M1 of the trainer plan).
//!
//! Differentiates the **last rendered frame**: after [`Renderer::render`], the
//! screen-space gradients of `L = sum_px dot(d_image[px], C[px])` are computed
//! per gaussian by `rasterize_backward` (per-tile sums, then one float atomic
//! add per (tile, splat) into the gaussian's record) and chained to the
//! parameters by `project_backward`. `rasterize_backward` uses subgroup
//! operations where the device has the `SUBGROUP` feature; without it, and in
//! a browser, a portable kernel computes the same sums (see
//! [`Renderer::set_portable_backward`]). The geometry variant needs `SUBGROUP`.
//!
//! An earlier version wrote each (tile, splat) sum to its own isect slot and
//! reduced them deterministically, but that costs 36 bytes per intersection:
//! a 1024 px training view with ~900k gaussians needed ~60M intersections,
//! past wgpu's 2 GiB buffer limit and most of a 6 GB GPU. The atomic version
//! needs no per-intersection storage; the summation order (and so the last
//! float bits) can vary between runs.
//!
//! On a CPU adapter (lavapipe) the pass runs on the host instead (see
//! `cpu_raster.rs` and [`Renderer::set_cpu_raster`]): there the shader's
//! subgroup reductions and CAS float adds cost ~1 s per 600 x 440 training
//! step, the host loop ~0.1 s.

use super::{build_stage, new_storage, read_bytes, read_many, Binding, Renderer, Stage, RO, RW};
use crate::gpu::GpuError;
use crate::gpu::OwnedBuffer;
use crate::shaders;

/// Floats per screen-space gradient record: du, dv, dA, dB, dC, dopacity,
/// dr, dg, db (conic `[A, B, C]` as in `projected_splats`).
/// du, dv, dA, dB, dC, dopacity, dr, dg, db and the brush/AbsGS refine
/// weight (sum over pixels of |dL/du| W + |dL/dv| H).
pub const SCREEN_GRAD_FLOATS: usize = 10;

/// Parameter gradients of one backward pass, in the forward input layouts
/// (see [`crate::packing::PackedScene`]), for every gaussian in scene order.
#[derive(Debug, Clone)]
pub struct ParamGrads {
    /// `10` per gaussian: mean xyz, quaternion wxyz (un-normalised), log-scale xyz.
    pub transforms: Vec<f32>,
    /// Opacity logit, one per gaussian.
    pub opacity: Vec<f32>,
    /// SH block per gaussian: 3 DC values then channel-major rest.
    pub sh: Vec<f32>,
}

pub(super) struct BackwardState {
    raster_bwd: Stage,
    project_bwd: Stage,
    d_image: OwnedBuffer,
    screen_grads: OwnedBuffer,
    grad_transforms: OwnedBuffer,
    grad_opacity: OwnedBuffer,
    grad_sh: OwnedBuffer,
}

pub(super) fn raster_bwd_bindings(
    r: &Renderer,
    d_image: &wgpu::Buffer,
    screen_grads: &wgpu::Buffer,
) -> Vec<Binding> {
    let b = |binding, ty, buffer: &wgpu::Buffer| Binding {
        binding,
        ty,
        buffer: buffer.clone(),
    };
    vec![
        b(0, wgpu::BufferBindingType::Uniform, &r.raster_uniforms),
        b(1, RO, &r.scratch.projected_splats),
        b(2, RO, &r.scratch.compact_sorted),
        b(3, RO, &r.tile_offsets),
        b(5, RO, &r.residuals.final_t),
        b(6, RO, &r.residuals.last_idx),
        b(7, RO, d_image),
        b(8, RW, screen_grads),
    ]
}

pub(super) fn project_bwd_bindings(
    r: &Renderer,
    screen_grads: &wgpu::Buffer,
    grad_transforms: &wgpu::Buffer,
    grad_opacity: &wgpu::Buffer,
    grad_sh: &wgpu::Buffer,
) -> Vec<Binding> {
    let b = |binding, ty, buffer: &wgpu::Buffer| Binding {
        binding,
        ty,
        buffer: buffer.clone(),
    };
    vec![
        b(0, wgpu::BufferBindingType::Uniform, &r.proj_uniforms),
        b(1, RO, &r.scene.transforms),
        b(2, RO, &r.scene.opacity),
        b(3, RO, &r.scene.sh),
        b(4, RO, &r.scratch.global_from_compact),
        b(5, RO, screen_grads),
        b(6, RW, grad_transforms),
        b(7, RW, grad_opacity),
        b(8, RW, grad_sh),
    ]
}

impl Renderer {
    /// Use the backward kernel that needs no subgroups (see
    /// `rasterize_backward_portable.wgsl`) instead of the subgroup one. On by
    /// default without the `SUBGROUP` feature and in a browser (wasm32): there
    /// a kernel must opt in to subgroups with an `enable` line that native
    /// wgpu's parser and the browsers' do not agree on. Call it before the
    /// first backward pass; tests use it to compare the two.
    pub fn set_portable_backward(&mut self, on: bool) {
        self.portable_backward = on;
        self.backward = None;
    }

    /// Build the backward state on first use; afterwards re-point the
    /// rasterize-backward bind group (the forward may have grown its buffers).
    fn ensure_backward(&mut self) -> Result<(), GpuError> {
        let portable = self.portable_backward;
        if !portable && !self.ctx.features.contains(wgpu::Features::SUBGROUP) {
            return Err(GpuError::MissingFeature("SUBGROUP"));
        }
        match self.backward.take() {
            Some(mut st) => {
                let dev = &self.ctx.device;
                let rb = raster_bwd_bindings(self, &st.d_image, &st.screen_grads);
                st.raster_bwd.rebind(dev, "rasterize_backward", &rb);
                self.backward = Some(st);
            }
            None => {
                let dev = &self.ctx.device;
                let pixels = self.image_w as u64 * self.image_h as u64;
                let d_image = new_storage(dev, "d_image", pixels * 3 * 4);
                let n = self.num_gaussians().max(1) as u64;
                let screen_grads =
                    new_storage(dev, "screen_grads", n * SCREEN_GRAD_FLOATS as u64 * 4);
                let raster_bwd = build_stage(
                    &self.ctx,
                    "rasterize_backward",
                    "rasterize_backward",
                    if portable {
                        shaders::rasterize_backward_portable(
                            self.ctx.limits.max_compute_workgroup_storage_size,
                        )
                    } else {
                        shaders::rasterize_backward()
                    }
                    .source,
                    &raster_bwd_bindings(self, &d_image, &screen_grads),
                );
                let grad_transforms = new_storage(dev, "grad_transforms", n * 10 * 4);
                let grad_opacity = new_storage(dev, "grad_opacity", n * 4);
                let grad_sh =
                    new_storage(dev, "grad_sh", (self.scene.sh_floats().max(1) * 4) as u64);
                let project_bwd = build_stage(
                    &self.ctx,
                    "project_backward",
                    "project_backward",
                    shaders::project_backward().source,
                    &project_bwd_bindings(
                        self,
                        &screen_grads,
                        &grad_transforms,
                        &grad_opacity,
                        &grad_sh,
                    ),
                );
                self.backward = Some(BackwardState {
                    raster_bwd,
                    project_bwd,
                    d_image,
                    screen_grads,
                    grad_transforms,
                    grad_opacity,
                    grad_sh,
                });
            }
        }
        Ok(())
    }

    /// Run the backward kernels for the last rendered frame, uploading
    /// `d_image` first unless it is `None` (already written on the device, e.g.
    /// by a loss kernel into [`Renderer::d_image_buffer`]).
    fn run_backward(&mut self, d_image: Option<&[[f32; 3]]>) -> Result<(), GpuError> {
        self.ensure_backward()?;
        if self.geometry() && !self.ctx.features.contains(wgpu::Features::SUBGROUP) {
            return Err(GpuError::MissingFeature("SUBGROUP"));
        }
        let frame = self.last_frame;
        let bufs = {
            let st = self.backward.as_ref().expect("ensured above");
            [
                st.d_image.clone(),
                st.screen_grads.clone(),
                st.grad_transforms.clone(),
                st.grad_opacity.clone(),
                st.grad_sh.clone(),
            ]
        };
        self.prepare_geo_backward(&bufs[0], &bufs[1], [&bufs[2], &bufs[3], &bufs[4]]);
        let st = self.backward.as_ref().expect("ensured above");
        // The geometry variants when set_geometry(true), else the plain ones.
        let (raster_bwd, project_bwd, geo_grads) = match self.geo_backward() {
            Some((r, p, g)) => (r, p, Some(g)),
            None => (&st.raster_bwd, &st.project_bwd, None),
        };
        let dev = &self.ctx.device;
        let queue = &self.ctx.queue;
        if let Some(d_image) = d_image {
            assert_eq!(
                d_image.len(),
                (self.image_w * self.image_h) as usize,
                "d_image must match the render size"
            );
            queue.write_buffer(&st.d_image, 0, bytemuck::cast_slice(d_image));
        }
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("backward"),
        });
        // Gaussians not visible this frame keep zero parameter gradients.
        if !self.grads_zeroed_by_caller {
            encoder.clear_buffer(&st.grad_transforms, 0, None);
            encoder.clear_buffer(&st.grad_opacity, 0, None);
            encoder.clear_buffer(&st.grad_sh, 0, None);
        }
        if frame.nv > 0 && geo_grads.is_none() && self.cpu_raster {
            // Host rasterize_backward (see cpu_raster.rs): the clears first,
            // then the forward's residuals and dL/dC back to the host.
            queue.submit(Some(encoder.finish()));
            let prof = std::env::var("GSPLAT_PROFILE").is_ok();
            let t0 = std::time::Instant::now();
            let npix = (self.image_w * self.image_h) as usize;
            let t_read;
            // With a host-rasterized frame only dL/dC comes back; otherwise
            // also the lists and the residuals.
            let grads = if let Some(hf) = self.host_frame.as_ref() {
                let bufs = read_many(dev, queue, &[(&st.d_image, npix * 3 * 4)]);
                let d_image: Vec<f32> = bytemuck::cast_slice(&bufs[0]).to_vec();
                t_read = t0.elapsed();
                super::cpu_raster::raster_backward(
                    &super::cpu_raster::Frame {
                        img_w: self.image_w,
                        img_h: self.image_h,
                        bg: self.last_bg,
                        projected: &hf.projected,
                        sorted: &hf.sorted,
                        offsets: &hf.offsets,
                        final_t: &hf.final_t,
                        last_idx: &hf.last_idx,
                        d_image: &d_image,
                    },
                    frame.nv,
                )
            } else {
                let bufs = read_many(
                    dev,
                    queue,
                    &[
                        (&self.scratch.projected_splats, frame.nv * 9 * 4),
                        (&self.scratch.compact_sorted, frame.ni * 4),
                        (&self.tile_offsets, frame.num_tiles as usize * 2 * 4),
                        (&self.residuals.final_t, npix * 4),
                        (&self.residuals.last_idx, npix * 4),
                        (&st.d_image, npix * 3 * 4),
                    ],
                );
                t_read = t0.elapsed();
                let f32s = |b: &[u32]| -> Vec<f32> { bytemuck::cast_slice(b).to_vec() };
                let u32s = |b: &[u32]| -> Vec<u32> { b.to_vec() };
                let (projected, sorted, offsets) = (f32s(&bufs[0]), u32s(&bufs[1]), u32s(&bufs[2]));
                let (final_t, last_idx, d_image) = (f32s(&bufs[3]), u32s(&bufs[4]), f32s(&bufs[5]));
                super::cpu_raster::raster_backward(
                    &super::cpu_raster::Frame {
                        img_w: self.image_w,
                        img_h: self.image_h,
                        bg: self.last_bg,
                        projected: &projected,
                        sorted: &sorted,
                        offsets: &offsets,
                        final_t: &final_t,
                        last_idx: &last_idx,
                        d_image: &d_image,
                    },
                    frame.nv,
                )
            };
            let t_cpu = t0.elapsed();
            queue.write_buffer(&st.screen_grads, 0, bytemuck::cast_slice(&grads));
            let mut enc2 = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("backward_project"),
            });
            {
                let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                super::dispatch_groups_2d(&mut pass, project_bwd, (frame.nv as u32).div_ceil(64));
            }
            queue.submit(Some(enc2.finish()));
            if prof {
                dev.poll(wgpu::PollType::wait_indefinitely()).ok();
                eprintln!(
                    "[profile] backward: rasterize_backward {:.2} ms, project_backward {:.2} ms (nv {}, ni {}; cpu: readback {:.2} ms)",
                    t_cpu.as_secs_f64() * 1e3,
                    (t0.elapsed() - t_cpu).as_secs_f64() * 1e3,
                    frame.nv,
                    frame.ni,
                    t_read.as_secs_f64() * 1e3,
                );
            }
            return Ok(());
        }
        if frame.nv > 0 {
            // rasterize_backward accumulates into these with atomics.
            encoder.clear_buffer(
                &st.screen_grads,
                0,
                Some((frame.nv * SCREEN_GRAD_FLOATS * 4) as u64),
            );
            if let Some(g) = geo_grads {
                encoder.clear_buffer(g, 0, Some((frame.nv * 16) as u64));
            }
            if std::env::var("GSPLAT_PROFILE").is_ok() {
                // Profiling: time the two kernels separately.
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    if frame.ni > 0 {
                        super::dispatch_groups_2d(&mut pass, raster_bwd, frame.num_tiles);
                    }
                }
                queue.submit(Some(encoder.finish()));
                let t0 = std::time::Instant::now();
                dev.poll(wgpu::PollType::wait_indefinitely()).ok();
                let t_raster = t0.elapsed();
                let mut enc2 = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("backward_project"),
                });
                {
                    let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    super::dispatch_groups_2d(
                        &mut pass,
                        project_bwd,
                        (frame.nv as u32).div_ceil(64),
                    );
                }
                queue.submit(Some(enc2.finish()));
                let t1 = std::time::Instant::now();
                dev.poll(wgpu::PollType::wait_indefinitely()).ok();
                eprintln!(
                    "[profile] backward: rasterize_backward {:.2} ms, project_backward {:.2} ms (nv {}, ni {})",
                    t_raster.as_secs_f64() * 1e3,
                    t1.elapsed().as_secs_f64() * 1e3,
                    frame.nv,
                    frame.ni
                );
                return Ok(());
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            if frame.ni > 0 {
                super::dispatch_groups_2d(&mut pass, raster_bwd, frame.num_tiles);
            }
            super::dispatch_groups_2d(&mut pass, project_bwd, (frame.nv as u32).div_ceil(64));
        }
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Screen-space gradients of the last rendered frame.
    ///
    /// `d_image` is `dL/dC` per pixel (row-major RGB, the rendered size).
    /// Returns one [`SCREEN_GRAD_FLOATS`]-float record per gaussian (scene
    /// order; zeros for gaussians not visible in that frame): gradients of
    /// the projected mean `(u, v)`, conic `[A, B, C]`, opacity (the value, not
    /// its logit) and colour (after the `max(0)` clamp).
    pub fn backward_screen(
        &mut self,
        d_image: &[[f32; 3]],
    ) -> Result<Vec<[f32; SCREEN_GRAD_FLOATS]>, GpuError> {
        self.run_backward(Some(d_image))?;
        let frame = self.last_frame;
        let mut out = vec![[0.0f32; SCREEN_GRAD_FLOATS]; self.num_gaussians()];
        if frame.nv == 0 {
            return Ok(out);
        }
        let st = self.backward.as_ref().expect("ensured above");
        let dev = &self.ctx.device;
        let queue = &self.ctx.queue;
        let grads = read_bytes(
            dev,
            queue,
            &st.screen_grads,
            frame.nv * SCREEN_GRAD_FLOATS * 4,
        );
        let grads: &[f32] = bytemuck::cast_slice(&grads);
        let gfc = read_bytes(dev, queue, &self.scratch.global_from_compact, frame.nv * 4);
        let gfc: &[u32] = bytemuck::cast_slice(&gfc);
        for (c, &g) in gfc.iter().enumerate() {
            if let Some(slot) = out.get_mut(g as usize) {
                slot.copy_from_slice(&grads[c * SCREEN_GRAD_FLOATS..(c + 1) * SCREEN_GRAD_FLOATS]);
            }
        }
        Ok(out)
    }

    /// Parameter gradients of `L = sum_px dot(d_image[px], C[px])` for the last
    /// rendered frame (see [`ParamGrads`]), read back to the host.
    pub fn backward(&mut self, d_image: &[[f32; 3]]) -> Result<ParamGrads, GpuError> {
        self.run_backward(Some(d_image))?;
        let st = self.backward.as_ref().expect("ensured above");
        let dev = &self.ctx.device;
        let queue = &self.ctx.queue;
        let n = self.num_gaussians();
        let read = |buf: &wgpu::Buffer, len: usize| -> Vec<f32> {
            bytemuck::cast_slice(&read_bytes(dev, queue, buf, len * 4)).to_vec()
        };
        Ok(ParamGrads {
            transforms: read(&st.grad_transforms, n * 10),
            opacity: read(&st.grad_opacity, n),
            sh: read(&st.grad_sh, self.scene.sh_floats()),
        })
    }
    /// Run the backward pass with `dL/dC` already on the device in
    /// [`Renderer::d_image_buffer`]; gradients stay on the device in
    /// [`Renderer::grad_buffers`] (for an on-device optimizer).
    pub fn backward_on_device(&mut self) -> Result<(), GpuError> {
        self.run_backward(None)
    }

    /// The scene's parameter buffers (forward inputs; an optimizer updates
    /// them in place).
    pub fn param_buffers(&self) -> DeviceParams<'_> {
        DeviceParams {
            transforms: &self.scene.transforms,
            opacity: &self.scene.opacity,
            sh: &self.scene.sh,
        }
    }

    /// Gradient buffers written by the backward pass (same layouts as
    /// [`Renderer::param_buffers`]).
    pub fn grad_buffers(&mut self) -> Result<DeviceParams<'_>, GpuError> {
        self.ensure_backward()?;
        let st = self.backward.as_ref().expect("ensured above");
        Ok(DeviceParams {
            transforms: &st.grad_transforms,
            opacity: &st.grad_opacity,
            sh: &st.grad_sh,
        })
    }

    /// `dL/dC` input of the backward pass: row-major RGB `f32`, render size.
    pub fn d_image_buffer(&mut self) -> Result<&wgpu::Buffer, GpuError> {
        self.ensure_backward()?;
        Ok(&self.backward.as_ref().expect("ensured above").d_image)
    }

    /// The rendered image of the last frame: row-major RGB `f32` (valid after
    /// [`Renderer::render`] even with `set_skip_readback(true)`).
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_img
    }

    /// Per visible gaussian of the last frame (compact order): its scene index
    /// and the screen-space gradient record, as device buffers, plus the
    /// visible count. For densification statistics.
    pub fn screen_grad_buffers(
        &mut self,
    ) -> Result<(&wgpu::Buffer, &wgpu::Buffer, usize), GpuError> {
        self.ensure_backward()?;
        let st = self.backward.as_ref().expect("ensured above");
        Ok((
            &self.scratch.global_from_compact,
            &st.screen_grads,
            self.last_frame.nv,
        ))
    }

    /// Per gaussian: screen tiles hit by the last frame (0 = not projected).
    pub fn intersect_counts_buffer(&self) -> &wgpu::Buffer {
        &self.scratch.intersect_counts
    }

    /// Read the transforms and their gradients of the last backward pass
    /// (`TRANSFORM_FLOATS` per gaussian, the mean first), for host-side
    /// work on the mean gradients such as camera-pose refinement.
    pub fn read_transform_grads(&mut self) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        self.ensure_backward()?;
        let dev = &self.ctx.device;
        let queue = &self.ctx.queue;
        let len = self.scene.packed.num_gaussians * crate::packing::TRANSFORM_FLOATS * 4;
        let st = self.backward.as_ref().expect("ensured above");
        let g: Vec<f32> =
            bytemuck::cast_slice(&read_bytes(dev, queue, &st.grad_transforms, len)).to_vec();
        let t: Vec<f32> =
            bytemuck::cast_slice(&read_bytes(dev, queue, &self.scene.transforms, len)).to_vec();
        Ok((t, g))
    }

    /// [`Renderer::read_params`] without blocking (for a browser).
    pub async fn read_params_async(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), GpuError> {
        let n = self.scene.packed.num_gaussians;
        let parts: [(&wgpu::Buffer, usize); 3] = [
            (&self.scene.transforms, n * 10 * 4),
            (&self.scene.opacity, n * 4),
            (&self.scene.sh, self.scene.sh_floats() * 4),
        ];
        let read = super::read_many_async(&self.ctx.device, &self.ctx.queue, &parts).await?;
        let mut it = read
            .into_iter()
            .map(|w| bytemuck::pod_collect_to_vec::<u32, f32>(&w));
        let mut next = || it.next().unwrap_or_default();
        Ok((next(), next(), next()))
    }

    /// Read the current parameters back into a [`crate::packing::PackedScene`]
    /// layout: `(transforms, opacity, sh)`.
    pub fn read_params(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let dev = &self.ctx.device;
        let queue = &self.ctx.queue;
        let n = self.scene.packed.num_gaussians;
        let read = |buf: &wgpu::Buffer, len: usize| -> Vec<f32> {
            bytemuck::cast_slice(&read_bytes(dev, queue, buf, len * 4)).to_vec()
        };
        (
            read(&self.scene.transforms, n * 10),
            read(&self.scene.opacity, n),
            read(&self.scene.sh, self.scene.sh_floats()),
        )
    }
}

/// Borrowed device buffers of one parameter set (see [`ParamGrads`] layouts).
pub struct DeviceParams<'a> {
    pub transforms: &'a wgpu::Buffer,
    pub opacity: &'a wgpu::Buffer,
    pub sh: &'a wgpu::Buffer,
}
