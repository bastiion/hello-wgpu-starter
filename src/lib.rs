//! # hello-wgpu-starter — lib.rs
//!
//! This is the WebAssembly entry point. It exposes:
//!
//! ## `process_cpu`
//! Runs Sobel edge detection on the **CPU**, pixel by pixel, in a single
//! sequential loop. Fast for tiny images, but does not scale with image size.
//!
//! ## `Gpu` class
//! A cached GPU context. Create it **once** with `await Gpu.create()` and
//! call `await gpu.process_sobel(pixels, w, h)` for each image.
//!
//! Separating initialisation from processing lets you see the true GPU
//! compute time without paying the wgpu setup cost every run.
//!
//! Both APIs accept flat RGBA byte arrays (same format as
//! `canvas.getImageData().data`) and return RGBA bytes.

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

mod compute_pipeline;
mod gpu_context;

// ── WASM initialisation ───────────────────────────────────────────────────────

/// Called automatically when the WASM module is first imported by the browser.
/// Sets up nicer panic messages (visible in the browser DevTools console)
/// and routes `log::info!` / `log::error!` to `console.log` / `console.error`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn wasm_init() {
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Info).expect("console_log init failed");
}

// ── CPU implementation ────────────────────────────────────────────────────────

/// Sobel edge detection running entirely on the **CPU**.
///
/// Processes every pixel in a nested `for` loop — strictly sequential.
/// For a 1024 × 1024 image that's ~1 million iterations, one after another.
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

    // ── Step 1: convert every RGBA pixel to a single grayscale (luminance) value.
    // Using the BT.601 luma coefficients — the same weights the GPU shader uses.
    let gray: Vec<f32> = pixels
        .chunks_exact(4)
        .map(|c| {
            let r = c[0] as f32 / 255.0;
            let g = c[1] as f32 / 255.0;
            let b = c[2] as f32 / 255.0;
            0.299 * r + 0.587 * g + 0.114 * b
        })
        .collect();

    // Helper: sample the grayscale value at (x, y), clamped to image bounds.
    // Out-of-bounds coordinates are mapped to the nearest valid pixel.
    let sample = |x: i32, y: i32| -> f32 {
        let cx = x.clamp(0, w as i32 - 1) as usize;
        let cy = y.clamp(0, h as i32 - 1) as usize;
        gray[cy * w + cx]
    };

    // ── Step 2: apply the Sobel 3 × 3 kernels to every pixel.
    //
    //   Gx (detects vertical edges):    Gy (detects horizontal edges):
    //   ┌─────────────────────────┐     ┌─────────────────────────┐
    //   │  -1    0   +1           │     │  -1   -2   -1           │
    //   │  -2    0   +2           │     │   0    0    0           │
    //   │  -1    0   +1           │     │  +1   +2   +1           │
    //   └─────────────────────────┘     └─────────────────────────┘
    //
    // Edge magnitude = sqrt(Gx² + Gy²), normalised to [0, 1].
    //
    // This loop is the bottleneck: on the CPU every pixel waits for the
    // previous one. On the GPU every pixel runs in its own thread, in parallel.
    let mut out = vec![0u8; pixels.len()];

    for y in 0..h {
        for x in 0..w {
            let xi = x as i32;
            let yi = y as i32;

            let tl = sample(xi - 1, yi - 1);
            let tc = sample(xi,     yi - 1);
            let tr = sample(xi + 1, yi - 1);
            let ml = sample(xi - 1, yi    );
            // centre pixel (xi, yi) is not used in the Sobel kernel
            let mr = sample(xi + 1, yi    );
            let bl = sample(xi - 1, yi + 1);
            let bc = sample(xi,     yi + 1);
            let br = sample(xi + 1, yi + 1);

            let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;

            // Maximum possible value is 4 * sqrt(2) ≈ 5.657; divide to normalise.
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

// ── GPU class (WASM only) ─────────────────────────────────────────────────────
//
// Why a class instead of a plain async function?
//
// The expensive part of GPU work is *initialisation*: negotiating with the
// browser's WebGPU implementation to get a Device and Queue takes 50–300 ms.
// The actual compute dispatch for a 1024×1024 image takes ~2–5 ms.
//
// By holding the Device+Queue in a JS object and calling `process_sobel`
// repeatedly, you pay the init cost exactly once per page load.
//
// JavaScript usage:
//   const gpu = await Gpu.create()          // ~200 ms, one-time
//   const out  = await gpu.process_sobel(pixels, w, h)  // ~3 ms each call

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct Gpu {
    ctx: gpu_context::GpuContext,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl Gpu {
    /// Initialise the wgpu stack (Instance → Adapter → Device + Queue).
    ///
    /// This is the slow step (~50–300 ms). Call it **once** at page load and
    /// cache the returned `Gpu` object for the lifetime of the session.
    ///
    /// Returns a `Promise<Gpu>` in JavaScript; rejects if WebGPU is unavailable.
    pub async fn create() -> Result<Gpu, JsValue> {
        gpu_context::GpuContext::new()
            .await
            .map(|ctx| Gpu { ctx })
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Run Sobel edge detection on the GPU using the **cached** device.
    ///
    /// This is the fast step (~2–10 ms):
    ///   upload pixels → dispatch shader → copy → map → download
    ///
    /// The device and queue are cloned cheaply (Arc reference increment) so
    /// the future can own them without borrowing from `self` across `.await`.
    pub async fn process_sobel(&self, pixels: Vec<u8>, width: u32, height: u32) -> Vec<u8> {
        // wgpu::Device and Queue are Arc-backed — clone is O(1).
        // Moving the owned clones into the future avoids lifetime issues
        // that would arise from borrowing `&self` across multiple `.await` points.
        let device = self.ctx.device.clone();
        let queue  = self.ctx.queue.clone();

        compute_pipeline::run_sobel_gpu(device, queue, pixels, width, height)
            .await
            .unwrap_or_else(|e| {
                log::error!("GPU process_sobel failed: {e}");
                vec![0u8; (width * height * 4) as usize]
            })
    }
}
