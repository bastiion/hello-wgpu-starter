//! # hello-wgpu-starter — lib.rs
//!
//! This is the WebAssembly entry point. It exposes two functions to JavaScript:
//!
//! ## `process_cpu`
//! Runs Sobel edge detection on the **CPU**, pixel by pixel, in a single
//! sequential loop. Fast for tiny images, but does not scale with image size.
//!
//! ## `process_gpu`
//! Uploads the image to the **GPU**, dispatches a WGSL compute shader that
//! runs one GPU thread per pixel (all in parallel), then downloads the result.
//! On a modern GPU thousands of pixels are processed simultaneously.
//!
//! Both functions accept flat RGBA byte arrays — the same format as
//! `canvas.getImageData().data` — and return RGBA bytes in the same format.
//!
//! In JavaScript, `process_gpu` is an `async function` (it returns a Promise)
//! because wgpu GPU init and buffer readback are inherently asynchronous.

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

// ── GPU implementation ────────────────────────────────────────────────────────

/// Sobel edge detection running on the **GPU** via wgpu + WebGPU.
///
/// 1. Initialise wgpu (Instance → Adapter → Device + Queue)
/// 2. Upload the pixel data to a GPU storage buffer
/// 3. Dispatch the WGSL compute shader — one GPU thread per pixel
/// 4. Copy the output buffer to a CPU-readable staging buffer
/// 5. Map the staging buffer asynchronously and read the result back
///
/// The function is `async` because GPU initialisation (`request_adapter`,
/// `request_device`) and buffer readback (`map_async`) are async operations in
/// both WebGPU (browser) and the underlying native graphics APIs.
///
/// In JavaScript this function becomes `async process_gpu(...)` and returns a
/// `Promise<Uint8Array>`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn process_gpu(pixels: Vec<u8>, width: u32, height: u32) -> Vec<u8> {
    compute_pipeline::run_sobel_gpu(pixels, width, height)
        .await
        .unwrap_or_else(|e| {
            log::error!("GPU processing failed: {e}");
            // Return a black image on error so the UI doesn't break
            vec![0u8; (width * height * 4) as usize]
        })
}
