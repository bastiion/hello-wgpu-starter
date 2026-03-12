//! # Compute Pipeline — GPU image processing
//!
//! Provides:
//! - [`BufferSet`] — a cached set of GPU buffers for a given image size
//! - [`allocate_buffers`] — allocate a fresh `BufferSet` on the device
//! - [`run_sobel_gpu`] — single-pass Sobel edge detection
//! - [`run_blur_gpu`] — multi-pass box blur using ping-pong buffers
//!
//! ## Buffer layout
//!
//! ```text
//!  ping_buf   STORAGE | COPY_SRC | COPY_DST  ← initial upload; alternates as input
//!  pong_buf   STORAGE | COPY_SRC | COPY_DST  ← alternates as output
//!  params_buf UNIFORM | COPY_DST             ← image width / height
//!  staging_buf MAP_READ | COPY_DST           ← CPU-readable readback
//! ```
//!
//! ## Sobel pass (single)
//!   ping (input) → [sobel.wgsl] → pong (output) → staging → CPU
//!
//! ## Blur passes (N-pass ping-pong, single command buffer)
//!   ping → pong → ping → pong … (N times)
//!   Final result is in pong if N is odd, ping if N is even.
//!   Only one copy to staging + one readback regardless of N.

use std::sync::Arc;
use bytemuck;

// ── Buffer set ────────────────────────────────────────────────────────────────

/// A set of GPU buffers sized for a specific image resolution.
/// Allocate once with [`allocate_buffers`] and reuse across multiple calls to
/// avoid paying the allocation cost on every frame.
pub struct BufferSet {
    pub width:       u32,
    pub height:      u32,
    /// Alternates between input and output during ping-pong blur passes.
    /// Usages: `STORAGE | COPY_SRC | COPY_DST`
    pub ping_buf:    wgpu::Buffer,
    /// Alternates between output and input during ping-pong blur passes.
    /// Usages: `STORAGE | COPY_SRC | COPY_DST`
    pub pong_buf:    wgpu::Buffer,
    /// Holds image dimensions (width, height) as a uniform.
    /// Usages: `UNIFORM | COPY_DST`
    pub params_buf:  wgpu::Buffer,
    /// CPU-readable readback buffer.
    /// Usages: `MAP_READ | COPY_DST`
    pub staging_buf: wgpu::Buffer,
}

/// Allocate a fresh [`BufferSet`] for images of size `width × height`.
///
/// Called once when `Option<BufferSet>` is `None` or when image dimensions
/// change. Does not upload any data — just reserves GPU memory.
pub fn allocate_buffers(device: &wgpu::Device, width: u32, height: u32) -> BufferSet {
    let pixel_count = (width * height) as usize;
    let buf_size    = (pixel_count * std::mem::size_of::<u32>()) as u64;

    // Both ping and pong need all three usage flags:
    //   STORAGE  — accessible from a compute shader (both read and read_write)
    //   COPY_SRC — can be copied to staging for readback
    //   COPY_DST — can receive data from queue.write_buffer (initial upload)
    let storage_usages = wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_SRC
        | wgpu::BufferUsages::COPY_DST;

    let ping_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("ping"),
        size:               buf_size,
        usage:              storage_usages,
        mapped_at_creation: false,
    });

    let pong_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("pong"),
        size:               buf_size,
        usage:              storage_usages,
        mapped_at_creation: false,
    });

    let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("params"),
        size:               std::mem::size_of::<[u32; 2]>() as u64,
        usage:              wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("staging"),
        size:               buf_size,
        usage:              wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    BufferSet { width, height, ping_buf, pong_buf, params_buf, staging_buf }
}

// ── Shared helpers ────────────────────────────────────────────────────────────

/// GPU params uniform — must match the `Params` struct in every WGSL shader.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width:  u32,
    height: u32,
}

/// Pack flat RGBA bytes into one `u32` per pixel:
///   bits 0..7 = R,  8..15 = G,  16..23 = B,  24..31 = A
fn pack_pixels(pixels: &[u8]) -> Vec<u32> {
    pixels
        .chunks_exact(4)
        .map(|c| {
            (c[0] as u32)
                | ((c[1] as u32) <<  8)
                | ((c[2] as u32) << 16)
                | ((c[3] as u32) << 24)
        })
        .collect()
}

/// Unpack a `u32` slice back to flat RGBA bytes.
fn unpack_pixels(src: &[u32]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 4];
    for (i, &px) in src.iter().enumerate() {
        out[i * 4    ] = (px        & 0xFF) as u8;
        out[i * 4 + 1] = (px >>  8  & 0xFF) as u8;
        out[i * 4 + 2] = (px >> 16  & 0xFF) as u8;
        out[i * 4 + 3] = (px >> 24  & 0xFF) as u8;
    }
    out
}

/// Map `staging_buf` for CPU reading, wait for the GPU, and unpack to RGBA.
///
/// `device` is borrowed from an owned clone in the caller — valid for the
/// duration of the enclosing async function's state machine.
async fn readback(
    device:      &wgpu::Device,
    staging_buf: &wgpu::Buffer,
    pixel_count: usize,
) -> Result<Vec<u8>, String> {
    let (tx, rx) =
        futures_channel::oneshot::channel::<Result<(), wgpu::BufferAsyncError>>();

    staging_buf.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        tx.send(result).ok();
    });

    // Drive the GPU forward (no-op on WASM; blocking poll on native).
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::Maintain::Wait);

    #[cfg(target_arch = "wasm32")]
    device.poll(wgpu::Maintain::Poll);

    rx.await
        .map_err(|_| "Readback channel dropped unexpectedly".to_string())?
        .map_err(|e| format!("Buffer mapping failed: {e:?}"))?;

    let mapped = staging_buf.slice(..).get_mapped_range();
    let output_u32: &[u32] = bytemuck::cast_slice(&*mapped);
    let result = unpack_pixels(&output_u32[..pixel_count]);
    drop(mapped);
    staging_buf.unmap();

    Ok(result)
}

// ── Sobel ─────────────────────────────────────────────────────────────────────

/// Run Sobel edge detection on the GPU using a cached [`BufferSet`].
///
/// Data flow: pixels → ping_buf → [sobel.wgsl] → pong_buf → staging_buf → CPU
///
/// `device` and `queue` are Arc-clones (O(1)) passed as owned values so the
/// returned future is `'static`. `buffers` is an Arc so it is also `'static`.
pub async fn run_sobel_gpu(
    device:  wgpu::Device,
    queue:   wgpu::Queue,
    buffers: Arc<BufferSet>,
    pixels:  Vec<u8>,
    width:   u32,
    height:  u32,
) -> Result<Vec<u8>, String> {
    let pixel_count = (width * height) as usize;
    let buf_size    = (pixel_count * std::mem::size_of::<u32>()) as u64;

    // ── Upload ────────────────────────────────────────────────────────────────
    let input_u32 = pack_pixels(&pixels);
    queue.write_buffer(&buffers.ping_buf,   0, bytemuck::cast_slice(&input_u32));
    queue.write_buffer(&buffers.params_buf, 0, bytemuck::bytes_of(&Params { width, height }));

    // ── Shader + pipeline ─────────────────────────────────────────────────────
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label:  Some("sobel.wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sobel.wgsl").into()),
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label:               Some("sobel_pipeline"),
        layout:              None,
        module:              &shader,
        entry_point:         None,
        compilation_options: Default::default(),
        cache:               None,
    });

    // ── Bind group: ping → pong ───────────────────────────────────────────────
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label:   Some("sobel_bg"),
        layout:  &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding:  0,
                resource: buffers.ping_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  1,
                resource: buffers.pong_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  2,
                resource: buffers.params_buf.as_entire_binding(),
            },
        ],
    });

    // ── Record + submit ───────────────────────────────────────────────────────
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sobel_encoder"),
    });

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label:            Some("sobel_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);

        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);
        log::info!(
            "Sobel: dispatching {} × {} workgroups ({} parallel threads)",
            wg_x, wg_y, wg_x * wg_y * 256
        );
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    encoder.copy_buffer_to_buffer(&buffers.pong_buf, 0, &buffers.staging_buf, 0, buf_size);
    queue.submit(Some(encoder.finish()));

    readback(&device, &buffers.staging_buf, pixel_count).await
}

// ── Box blur ─────────────────────────────────────────────────────────────────

/// Run N-pass box blur on the GPU using ping-pong [`BufferSet`] buffers.
///
/// All N dispatches are recorded into a **single command buffer** — the GPU
/// runs them without any CPU round-trip between passes.  Only one
/// staging-buffer readback is needed regardless of N.
///
/// Pass parity determines which buffer holds the final result:
///   - Even pass (0, 2, …): reads ping, writes pong  →  result in pong
///   - Odd  pass (1, 3, …): reads pong, writes ping  →  result in ping
///   After N total passes: result in pong if N is odd, ping if N is even.
pub async fn run_blur_gpu(
    device:  wgpu::Device,
    queue:   wgpu::Queue,
    buffers: Arc<BufferSet>,
    pixels:  Vec<u8>,
    width:   u32,
    height:  u32,
    passes:  u32,
) -> Result<Vec<u8>, String> {
    let pixel_count = (width * height) as usize;
    let buf_size    = (pixel_count * std::mem::size_of::<u32>()) as u64;

    // ── Upload ────────────────────────────────────────────────────────────────
    let input_u32 = pack_pixels(&pixels);
    queue.write_buffer(&buffers.ping_buf,   0, bytemuck::cast_slice(&input_u32));
    queue.write_buffer(&buffers.params_buf, 0, bytemuck::bytes_of(&Params { width, height }));

    // ── Shader + pipeline ─────────────────────────────────────────────────────
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label:  Some("box_blur.wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/box_blur.wgsl").into()),
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label:               Some("blur_pipeline"),
        layout:              None,
        module:              &shader,
        entry_point:         None,
        compilation_options: Default::default(),
        cache:               None,
    });

    let layout = pipeline.get_bind_group_layout(0);

    // bg_even: binding 0 = ping (read), binding 1 = pong (write)
    let bg_even = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label:   Some("blur_bg_even"),
        layout:  &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding:  0,
                resource: buffers.ping_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  1,
                resource: buffers.pong_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  2,
                resource: buffers.params_buf.as_entire_binding(),
            },
        ],
    });

    // bg_odd: binding 0 = pong (read), binding 1 = ping (write)
    let bg_odd = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label:   Some("blur_bg_odd"),
        layout:  &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding:  0,
                resource: buffers.pong_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  1,
                resource: buffers.ping_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  2,
                resource: buffers.params_buf.as_entire_binding(),
            },
        ],
    });

    let wg_x = width.div_ceil(16);
    let wg_y = height.div_ceil(16);

    // ── Record all N passes into one command buffer ───────────────────────────
    //
    // Commands in a single command buffer execute in submission order.
    // WebGPU guarantees that writes from pass N are visible to pass N+1,
    // so no explicit barriers are needed between these sequential compute passes.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("blur_encoder"),
    });

    for i in 0..passes {
        let bg = if i % 2 == 0 { &bg_even } else { &bg_odd };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label:            Some("blur_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        // Pass is dropped here, ending the compute pass scope before the next one.
    }

    // After N passes the result is in:
    //   pong  when N is odd  (last even pass wrote to pong)
    //   ping  when N is even (last odd  pass wrote to ping)
    // Edge case N=0: no passes ran, copy original ping.
    let final_buf = if passes % 2 == 1 {
        &buffers.pong_buf
    } else {
        &buffers.ping_buf
    };

    log::info!(
        "Blur: {} passes, {} × {} workgroups, result in {}",
        passes, wg_x, wg_y,
        if passes % 2 == 1 { "pong" } else { "ping" }
    );

    encoder.copy_buffer_to_buffer(final_buf, 0, &buffers.staging_buf, 0, buf_size);
    queue.submit(Some(encoder.finish()));

    readback(&device, &buffers.staging_buf, pixel_count).await
}
