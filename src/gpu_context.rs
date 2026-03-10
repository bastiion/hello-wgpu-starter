//! # GpuContext — wgpu device and queue initialisation
//!
//! Every wgpu program starts by climbing the same four-rung ladder:
//!
//! ```text
//!  Instance
//!     │  enumerate GPU backends (Vulkan, Metal, DX12, WebGPU …)
//!     ▼
//!  Adapter
//!     │  represents one physical GPU (or a software fallback)
//!     │  tells you its name, driver, supported features/limits
//!     ▼
//!  Device          Queue
//!     │               │
//!     │  create all   │  submit recorded
//!     │  GPU objects  │  CommandBuffers here
//! ```
//!
//! After `GpuContext::new()` you have everything needed to create buffers,
//! shaders, pipelines, and to run compute passes.

use wgpu;

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Initialise wgpu and return a ready-to-use Device + Queue pair.
    ///
    /// This function is `async` because `request_adapter` and `request_device`
    /// are asynchronous — the browser (or OS) must negotiate with the GPU driver
    /// before handing over a device handle.
    pub async fn new() -> Result<Self, String> {
        // ── Step 1: Instance ─────────────────────────────────────────────────
        //
        // The Instance is the wgpu library's entry point.
        // `Backends::all()` lets wgpu pick the best available backend:
        //   - In a browser (wasm32 target)  → WebGPU
        //   - On Linux                      → Vulkan (or GL fallback)
        //   - On macOS                      → Metal
        //   - On Windows                    → DX12 (or Vulkan)
        //
        // You can force a specific backend with e.g. `Backends::VULKAN`.
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        // ── Step 2: Adapter ──────────────────────────────────────────────────
        //
        // An adapter represents a *physical* GPU (or a CPU-based software
        // renderer).  `request_adapter` asks the OS/browser for one that meets
        // our requirements.
        //
        // `PowerPreference::HighPerformance` prefers a discrete (dedicated) GPU
        // over an integrated one if both are present.
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference:       wgpu::PowerPreference::HighPerformance,
                compatible_surface:     None,   // we don't render to a window
                force_fallback_adapter: false,  // don't force the slow software one
            })
            .await
            .ok_or_else(|| {
                "No GPU adapter found. \
                 In a browser, make sure WebGPU is enabled \
                 (Chrome 113+ or Firefox with dom.webgpu.enabled)."
                    .to_string()
            })?;

        log::info!(
            "GPU adapter: {} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );

        // ── Step 3: Device + Queue ───────────────────────────────────────────
        //
        // `request_device` opens a logical connection to the adapter and gives
        // us two objects we'll use for everything from now on:
        //
        //   device — create buffers, shaders, pipelines, bind groups …
        //   queue  — submit recorded command buffers for execution
        //
        // `required_limits` restricts us to what's available on WebGL2-class
        // hardware (the weakest commonly supported target).  Remove / relax this
        // if you want to use advanced features on desktop GPUs.
        // In wgpu 24 the `trace` field was removed from DeviceDescriptor.
        // Tracing is now enabled by passing a path as the second argument to
        // request_device; None means no trace output.
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label:             Some("hello-wgpu device"),
                    required_features: wgpu::Features::empty(),
                    required_limits:   wgpu::Limits::downlevel_webgl2_defaults()
                                           .using_resolution(adapter.limits()),
                    memory_hints:      Default::default(),
                },
                None, // trace path — None means disabled
            )
            .await
            .map_err(|e| format!("Failed to open GPU device: {e}"))?;

        Ok(GpuContext { device, queue })
    }
}
