//! wgpu device/queue creation for the headless renderer.

use thiserror::Error;

/// Errors from GPU setup.
#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter was found")]
    NoAdapter,
    #[error("failed to create the GPU device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
    #[error("the GPU device lacks a required feature: {0}")]
    MissingFeature(&'static str),
    #[error("not supported: {0}")]
    Unsupported(&'static str),
    /// A buffer the GPU should have handed back could not be mapped: in a
    /// browser, typically a lost device (a reset driver, a backgrounded tab,
    /// a software adapter giving up).
    #[error("the GPU did not hand back a buffer: {0}")]
    Readback(String),
}

/// A buffer whose memory goes back to the GPU when it is dropped, whatever
/// clones of the handle are left (bind groups hold some). Work already
/// submitted still finishes.
///
/// In a browser dropping a `wgpu::Buffer` frees nothing until the JavaScript
/// garbage collector runs, and that does not see how much GPU memory hangs on
/// the handle: a training run replaces its buffers often enough to use up a
/// phone's memory that way.
#[derive(Debug)]
pub struct OwnedBuffer(wgpu::Buffer);

impl OwnedBuffer {
    pub fn new(device: &wgpu::Device, desc: &wgpu::BufferDescriptor<'_>) -> Self {
        Self(device.create_buffer(desc))
    }
}

impl std::ops::Deref for OwnedBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &wgpu::Buffer {
        &self.0
    }
}

impl Drop for OwnedBuffer {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// A compute pipeline and the layout of its bind group.
pub(crate) type Kernel = (wgpu::ComputePipeline, wgpu::BindGroupLayout);

/// The kernels built on a device so far, by label, entry point and source:
/// the trainer rebuilds its renderer at every refinement, and compiling the
/// same shaders again takes time and, in a browser, memory.
#[derive(Default)]
pub(crate) struct Kernels {
    pub(crate) stages: std::sync::Mutex<std::collections::HashMap<[String; 3], Kernel>>,
    pub(crate) radix: std::sync::OnceLock<crate::sort::RadixKernels>,
    pub(crate) scan: std::sync::OnceLock<crate::scan::ScanKernels>,
}

/// A ready-to-use wgpu device and queue. A clone is the same device.
#[derive(Clone)]
pub struct GpuContext {
    // Keep the instance alive for the lifetime of the device: some backends
    // release resources the device depends on when the instance is dropped.
    _instance: wgpu::Instance,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    /// Adapter limits actually requested for the device (used to size buffers).
    pub limits: wgpu::Limits,
    /// Optional features enabled on the device (`SUBGROUP` when supported).
    pub features: wgpu::Features,
    pub(crate) kernels: std::sync::Arc<Kernels>,
}

impl GpuContext {
    /// Create a high-performance adapter (a discrete GPU if present).
    ///
    /// On Windows the default backend set is restricted to DX12 there, because
    /// third-party Vulkan layers (Steam / Epic / Rockstar overlays) and hybrid
    /// Intel+NVIDIA setups are known to crash Vulkan/GL instance creation. Set
    /// `WGPU_BACKEND` or use [`GpuContext::with_backends`] to override.
    pub fn new() -> Result<Self, GpuError> {
        if let Ok(env) = std::env::var("WGPU_BACKEND") {
            let backends = match env.to_ascii_lowercase().as_str() {
                "dx12" => wgpu::Backends::DX12,
                "vulkan" => wgpu::Backends::VULKAN,
                "gl" => wgpu::Backends::GL,
                "metal" => wgpu::Backends::METAL,
                _ => wgpu::Backends::all(),
            };
            return Self::with_backends(backends);
        }
        #[cfg(target_os = "windows")]
        {
            Self::with_backends(wgpu::Backends::DX12)
        }
        #[cfg(not(target_os = "windows"))]
        {
            Self::with_backends(wgpu::Backends::PRIMARY)
        }
    }

    /// Create a context restricted to specific backends (useful in tests).
    pub fn with_backends(backends: wgpu::Backends) -> Result<Self, GpuError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        desc.backend_options.dx12.shader_compiler = dx12_shader_compiler();
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|_| GpuError::NoAdapter)?;
        pollster::block_on(Self::from_adapter(instance, &adapter))
    }

    /// Create the device on an adapter the caller already has, e.g. one
    /// compatible with a browser canvas's surface, where nothing may block:
    /// the same limits and optional features as [`Self::with_backends`].
    pub async fn from_adapter(
        instance: wgpu::Instance,
        adapter: &wgpu::Adapter,
    ) -> Result<Self, GpuError> {
        let info = adapter.get_info();
        // Request the adapter's real limits so large scenes are not capped by
        // the conservative WebGPU defaults (e.g. 256 MiB buffers).
        let limits = adapter.limits();
        // Subgroup ops are used by the backward pass (training) when present.
        let features =
            adapter.features() & (wgpu::Features::SUBGROUP | wgpu::Features::TIMESTAMP_QUERY);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("visloc-gsplat-render"),
                required_features: features,
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await?;
        // Not `Send` in a browser, which has the one thread.
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let kernels = std::sync::Arc::new(Kernels::default());
        Ok(Self {
            _instance: instance,
            device,
            queue,
            adapter_info: info,
            limits,
            features,
            kernels,
        })
    }
}

/// DX12 shader compiler choice.
///
/// wgpu's `Auto` falls back to FXC when `dxcompiler.dll` is not on the DLL
/// search path, and FXC takes ~10 minutes to compile this renderer's compute
/// shaders (DXC: seconds). So unless `WGPU_DX12_COMPILER` says otherwise, look
/// for `dxcompiler.dll` on `PATH` and then in the newest installed Windows SDK,
/// and load it explicitly. An older DXC only lowers the maximum shader model,
/// which these baseline-WebGPU shaders do not need.
fn dx12_shader_compiler() -> wgpu::Dx12Compiler {
    if let Some(from_env) = wgpu::Dx12Compiler::from_env() {
        return from_env;
    }
    #[cfg(target_os = "windows")]
    if let Some(path) = find_dxcompiler() {
        return wgpu::Dx12Compiler::DynamicDxc {
            dxc_path: path.to_string_lossy().into_owned(),
        };
    }
    wgpu::Dx12Compiler::Auto
}

#[cfg(target_os = "windows")]
fn find_dxcompiler() -> Option<std::path::PathBuf> {
    const DLL: &str = "dxcompiler.dll";
    if let Some(paths) = std::env::var_os("PATH") {
        if let Some(p) = std::env::split_paths(&paths)
            .map(|d| d.join(DLL))
            .find(|p| p.is_file())
        {
            return Some(p);
        }
    }
    let arch = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x64"
    };
    let kits = std::path::PathBuf::from(
        std::env::var_os("ProgramFiles(x86)").unwrap_or_else(|| r"C:\Program Files (x86)".into()),
    )
    .join("Windows Kits")
    .join("10")
    .join("bin");
    // SDK dirs are named like `10.0.26100.0`; take the highest version that
    // ships the DLL.
    let version =
        |name: &str| -> Vec<u32> { name.split('.').map(|c| c.parse().unwrap_or(0)).collect() };
    std::fs::read_dir(kits)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let dll = e.path().join(arch).join(DLL);
            dll.is_file()
                .then(|| (version(&e.file_name().to_string_lossy()), dll))
        })
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, dll)| dll)
}

/// Watches the shader module and pipelines made while it is alive, under the
/// kernel's `name`. A browser reports a shader it cannot compile only later,
/// and an unwatched one just does nothing: [`kernel_failure`] tells. Natively
/// wgpu panics at once, and this does nothing.
#[must_use = "it watches until it is dropped"]
pub struct KernelWatch {
    #[cfg(target_arch = "wasm32")]
    name: String,
    /// Popped last to first.
    #[cfg(target_arch = "wasm32")]
    scopes: Vec<wgpu::ErrorScopeGuard>,
}

#[cfg(target_arch = "wasm32")]
type PendingError = std::pin::Pin<Box<dyn std::future::Future<Output = Option<wgpu::Error>>>>;

#[cfg(target_arch = "wasm32")]
thread_local! {
    static WATCHED: std::cell::RefCell<Vec<(String, PendingError)>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl KernelWatch {
    #[cfg_attr(not(target_arch = "wasm32"), allow(unused_variables))]
    pub fn new(device: &wgpu::Device, name: &str) -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            name: name.to_owned(),
            #[cfg(target_arch = "wasm32")]
            scopes: [wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation]
                .map(|f| device.push_error_scope(f))
                .into(),
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for KernelWatch {
    fn drop(&mut self) {
        WATCHED.with_borrow_mut(|watched| {
            while let Some(scope) = self.scopes.pop() {
                watched.push((self.name.clone(), Box::pin(scope.pop())));
            }
        });
    }
}

/// The first kernel this thread made since the last call that the browser
/// could not build, as `(name, the browser's message)`.
#[cfg(target_arch = "wasm32")]
pub async fn kernel_failure() -> Option<(String, String)> {
    let watched = WATCHED.take();
    let mut first = None;
    for (name, error) in watched {
        if let Some(e) = error.await {
            first.get_or_insert((name, e.to_string()));
        }
    }
    first
}

/// Try to create a GPU context, returning `None` when no adapter is available.
///
/// Tests use this so they skip gracefully on headless machines instead of
/// failing.
pub fn try_context() -> Option<GpuContext> {
    GpuContext::new().ok()
}
