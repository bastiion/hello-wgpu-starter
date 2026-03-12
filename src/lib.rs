//! # hello-wgpu-starter — lib.rs
//!
//! This is the WebAssembly entry point. It exposes:
//!
//! ## `process_cpu`
//! Runs Sobel edge detection on the **CPU**, pixel by pixel, in a single
//! sequential loop.
//!
//! ## `process_blur_cpu`
//! Runs N-pass box blur on the **CPU**, using two Vec buffers (ping/pong) and
//! looping N times sequentially — no parallelism.
//!
//! ## `Gpu` class
//! A cached GPU context. Create it **once** with `await Gpu.create()`.
//! - `await gpu.process_sobel(pixels, w, h)` — single-pass Sobel
//! - `await gpu.process_blur(pixels, w, h, passes)` — N-pass box blur
//!
//! GPU buffers are allocated once (or when image dimensions change) and reused
//! across calls — the allocation cost is paid only on the first run or resize.

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

mod compute_pipeline;
mod gpu_context;

// ── WASM initialisation ───────────────────────────────────────────────────────

/// Called automatically when the WASM module is first imported by the browser.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn wasm_init() {
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Info).expect("console_log init failed");
}

// ── CPU: Sobel ────────────────────────────────────────────────────────────────

/// Sobel edge detection running entirely on the **CPU**.
///
/// Processes every pixel in a nested `for` loop — strictly sequential.
///
/// # Arguments
/// - `pixels` — flat RGBA bytes (`width * height * 4` bytes total)
/// - `width`  — image width  in pixels
/// - `height` — image height in pixels
///
/// Returns RGBA bytes where bright pixels are edges, black pixels are flat areas.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn process_cpu(pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;

    // Convert every RGBA pixel to a single grayscale (luminance) value.
    let gray: Vec<f32> = pixels
        .chunks_exact(4)
        .map(|c| {
            let r = c[0] as f32 / 255.0;
            let g = c[1] as f32 / 255.0;
            let b = c[2] as f32 / 255.0;
            0.299 * r + 0.587 * g + 0.114 * b
        })
        .collect();

    let sample = |x: i32, y: i32| -> f32 {
        let cx = x.clamp(0, w as i32 - 1) as usize;
        let cy = y.clamp(0, h as i32 - 1) as usize;
        gray[cy * w + cx]
    };

    let mut out = vec![0u8; pixels.len()];

    for y in 0..h {
        for x in 0..w {
            let xi = x as i32;
            let yi = y as i32;

            let tl = sample(xi - 1, yi - 1);
            let tc = sample(xi,     yi - 1);
            let tr = sample(xi + 1, yi - 1);
            let ml = sample(xi - 1, yi    );
            let mr = sample(xi + 1, yi    );
            let bl = sample(xi - 1, yi + 1);
            let bc = sample(xi,     yi + 1);
            let br = sample(xi + 1, yi + 1);

            let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;

            let mag = ((gx * gx + gy * gy).sqrt() / (4.0 * std::f32::consts::SQRT_2))
                .clamp(0.0, 1.0);
            let g = (mag * 255.0) as u8;

            let i = y * w + x;
            out[i * 4    ] = g;
            out[i * 4 + 1] = g;
            out[i * 4 + 2] = g;
            out[i * 4 + 3] = 255;
        }
    }

    out
}

// ── CPU: Box blur ─────────────────────────────────────────────────────────────

/// N-pass 3×3 box blur running entirely on the **CPU**.
///
/// Uses two Vec<u8> buffers (ping/pong) and swaps them each pass.
/// Each pass reads from one buffer and writes the averaged colour to the other.
///
/// # Arguments
/// - `pixels` — flat RGBA bytes
/// - `width`  — image width  in pixels
/// - `height` — image height in pixels
/// - `passes` — number of blur passes (more passes = more blur)
///
/// Returns blurred RGBA bytes.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn process_blur_cpu(pixels: &[u8], width: u32, height: u32, passes: u32) -> Vec<u8> {
    let w = width  as usize;
    let h = height as usize;

    let mut src = pixels.to_vec();
    let mut dst = vec![0u8; pixels.len()];

    for _ in 0..passes {
        for y in 0..h {
            for x in 0..w {
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;

                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let i  = (sy * w + sx) * 4;
                        r += src[i    ] as u32;
                        g += src[i + 1] as u32;
                        b += src[i + 2] as u32;
                    }
                }

                let i = (y * w + x) * 4;
                dst[i    ] = (r / 9) as u8;
                dst[i + 1] = (g / 9) as u8;
                dst[i + 2] = (b / 9) as u8;
                dst[i + 3] = src[i + 3]; // preserve alpha
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }

    src
}

// ── GPU class (WASM only) ─────────────────────────────────────────────────────
//
// Why a class instead of plain async functions?
//
// The expensive part of GPU work is *initialisation*: negotiating with the
// browser's WebGPU implementation to get a Device and Queue takes 50–300 ms.
// The actual compute dispatch for a 1024×1024 image takes ~2–5 ms.
//
// By holding the Device+Queue in a JS object and calling process_sobel /
// process_blur repeatedly, you pay the init cost exactly once per page load.
//
// GPU buffers (BufferSet) are also cached — allocation (~25–45 ms for a large
// image) is paid only on the first run or when image dimensions change.
//
// JavaScript usage:
//   const gpu = await Gpu.create()                           // ~200 ms, once
//   const out  = await gpu.process_sobel(pixels, w, h)       // ~3 ms each
//   const out2 = await gpu.process_blur(pixels, w, h, 10)    // ~3 ms each

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct Gpu {
    ctx:     gpu_context::GpuContext,
    /// Cached GPU buffers, allocated lazily on first use or when dimensions change.
    /// `RefCell` gives interior mutability — safe because WASM is single-threaded
    /// and no re-entrant borrow_mut can occur while an async fn is suspended.
    /// `Arc` lets us clone an owned reference (O(1)) to move into the async future
    /// without borrowing `self` across `.await` points.
    buffers: std::cell::RefCell<Option<std::sync::Arc<compute_pipeline::BufferSet>>>,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl Gpu {
    /// Initialise the wgpu stack (Instance → Adapter → Device + Queue).
    ///
    /// This is the slow step (~50–300 ms). Call it **once** at page load and
    /// cache the returned `Gpu` object for the lifetime of the session.
    pub async fn create() -> Result<Gpu, JsValue> {
        gpu_context::GpuContext::new()
            .await
            .map(|ctx| Gpu {
                ctx,
                buffers: std::cell::RefCell::new(None),
            })
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Run Sobel edge detection on the GPU using the **cached** device + buffers.
    ///
    /// Buffers are allocated once (or reallocated if dimensions change) and
    /// reused on every call — no GPU memory allocation overhead after the first run.
    pub async fn process_sobel(&self, pixels: Vec<u8>, width: u32, height: u32) -> Vec<u8> {
        self.ensure_buffers(width, height);

        // Clone Arc references (O(1)) so the future owns them and is 'static.
        let device  = self.ctx.device.clone();
        let queue   = self.ctx.queue.clone();
        let buffers = self.buffers.borrow().as_ref().unwrap().clone();

        compute_pipeline::run_sobel_gpu(device, queue, buffers, pixels, width, height)
            .await
            .unwrap_or_else(|e| {
                log::error!("GPU process_sobel failed: {e}");
                vec![0u8; (width * height * 4) as usize]
            })
    }

    /// Run N-pass box blur on the GPU.
    ///
    /// All N dispatches are recorded into a single command buffer — the GPU runs
    /// them without any CPU round-trip. Only one readback is needed regardless of N.
    pub async fn process_blur(
        &self,
        pixels: Vec<u8>,
        width:  u32,
        height: u32,
        passes: u32,
    ) -> Vec<u8> {
        self.ensure_buffers(width, height);

        let device  = self.ctx.device.clone();
        let queue   = self.ctx.queue.clone();
        let buffers = self.buffers.borrow().as_ref().unwrap().clone();

        compute_pipeline::run_blur_gpu(device, queue, buffers, pixels, width, height, passes)
            .await
            .unwrap_or_else(|e| {
                log::error!("GPU process_blur failed: {e}");
                vec![0u8; (width * height * 4) as usize]
            })
    }
}

#[cfg(target_arch = "wasm32")]
impl Gpu {
    /// Ensure `self.buffers` holds a `BufferSet` matching `width × height`.
    ///
    /// Allocates a new `BufferSet` only when the cache is empty or dimensions
    /// have changed. This is the key optimisation: a 1024×1024 image that is
    /// processed repeatedly pays the ~25–45 ms allocation cost exactly once.
    fn ensure_buffers(&self, width: u32, height: u32) {
        let needs_alloc = self.buffers
            .borrow()
            .as_ref()
            .map(|b| b.width != width || b.height != height)
            .unwrap_or(true);

        if needs_alloc {
            log::info!("Allocating GPU buffers for {width} × {height}");
            let new_buffers = compute_pipeline::allocate_buffers(
                &self.ctx.device,
                width,
                height,
            );
            *self.buffers.borrow_mut() = Some(std::sync::Arc::new(new_buffers));
        }
    }
}
