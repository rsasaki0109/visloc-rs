//! Showing a rendered frame on a surface or texture without reading it back:
//! for a window or a browser's canvas (`bindings/splat-web`,
//! `bindings/sfm-web`).

const PRESENT_WGSL: &str = r#"
struct Dims { width: u32, height: u32, srgb_target: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> image: array<f32>;
@group(0) @binding(1) var<uniform> dims: Dims;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    // one triangle over the whole target
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = min(u32(pos.x), dims.width - 1u);
    let y = min(u32(pos.y), dims.height - 1u);
    let k = (y * dims.width + x) * 3u;
    var c = clamp(vec3<f32>(image[k], image[k + 1u], image[k + 2u]), vec3<f32>(0.0), vec3<f32>(1.0));
    if (dims.srgb_target == 1u) {
        // an sRGB target encodes what it is given: hand it the decoded values
        c = pow(c, vec3<f32>(2.2));
    }
    return vec4<f32>(c, 1.0);
}
"#;

/// Draws the renderer's output buffer (linear-layout RGB `f32`) onto a colour
/// target of the same size: a full-screen triangle whose fragment shader reads
/// one pixel each.
pub struct Present {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    dims: crate::OwnedBuffer,
    bind_group: Option<wgpu::BindGroup>,
    srgb_target: bool,
}

impl Present {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let _watch = crate::gpu::KernelWatch::new(device, "present");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present"),
            source: wgpu::ShaderSource::Wgsl(PRESENT_WGSL.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(1, wgpu::BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let dims = crate::OwnedBuffer::new(
            device,
            &wgpu::BufferDescriptor {
                label: Some("present dims"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        Self {
            pipeline,
            layout,
            dims,
            bind_group: None,
            srgb_target: format.has_srgb_suffix(),
        }
    }

    /// Point the pass at an image buffer of `width` x `height` pixels.
    pub fn bind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) {
        let dims = [width, height, u32::from(self.srgb_target), 0];
        queue.write_buffer(&self.dims, 0, bytemuck::cast_slice(&dims));
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: image.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dims.as_entire_binding(),
                },
            ],
        }));
    }

    /// Encode the pass onto `target` (nothing before [`Self::bind`]).
    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let Some(bind_group) = &self.bind_group else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("present"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
