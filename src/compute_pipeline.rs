//! # Compute Pipeline — Sobel edge detection on the GPU
//!
//! This module wires together all the wgpu building blocks needed to run
//! a compute shader on image data.
//!
//! ## Data flow
//!
//! ```text
//!  CPU: Vec<u8>  RGBA bytes
//!        │
//!        │  pack into u32 (R | G<<8 | B<<16 | A<<24)
//!        ▼
//!  [input_buf]   STORAGE | COPY_DST   ─┐
//!  [output_buf]  STORAGE | COPY_SRC   ─┤── Bind Group 0 ──► sobel.wgsl
//!  [params_buf]  UNIFORM              ─┘     (dispatch_workgroups)
//!        │
//!        │  encoder.copy_buffer_to_buffer(output_buf → staging_buf)
//!        ▼
//!  [staging_buf] MAP_READ | COPY_DST
//!        │
//!        │  map_async + await
//!        ▼
//!  CPU: Vec<u8>  RGBA bytes  ← unpack u32 back to bytes
//! ```
//!
//! ## Why a staging buffer?
//!
//! GPU buffers with `STORAGE` usage cannot be directly mapped for CPU reading —
//! the GPU needs them in a layout optimised for shader access.  The solution is
//! a two-step copy:
//!
//!   output_buf (STORAGE | COPY_SRC)
//!       → copy_buffer_to_buffer →
//!   staging_buf (COPY_DST | MAP_READ)
//!       → map_async →
//!   CPU memory

use bytemuck;
use wgpu::util::DeviceExt as _;

/// Run Sobel edge detection on the GPU.
///
/// `device` and `queue` are passed in rather than created here so that the
/// caller (e.g. `Gpu::process_sobel`) can hold a long-lived context and reuse
/// it across multiple calls, paying the expensive wgpu initialisation cost
/// only once.
///
/// Both `device` and `queue` are owned values so this function's Future is
/// `'static` — no lifetime hazards across `.await` points.
pub async fn run_sobel_gpu(
    device: wgpu::Device,
    queue:  wgpu::Queue,
    pixels: Vec<u8>,
    width:  u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let pixel_count = (width * height) as usize;
    let buf_size    = (pixel_count * std::mem::size_of::<u32>()) as u64;

    // ── Pack pixels ───────────────────────────────────────────────────────────
    //
    // The shader reads `array<u32>` — one u32 per pixel, with RGBA packed into
    // the four bytes of each u32:
    //   bits  0.. 7 = R
    //   bits  8..15 = G
    //   bits 16..23 = B
    //   bits 24..31 = A
    let input_u32: Vec<u32> = pixels
        .chunks_exact(4)
        .map(|c| {
            (c[0] as u32)
                | ((c[1] as u32) <<  8)
                | ((c[2] as u32) << 16)
                | ((c[3] as u32) << 24)
        })
        .collect();

    // ── Buffers ───────────────────────────────────────────────────────────────
    //
    // Buffers are regions of GPU-visible memory.  The `usage` flags tell the
    // driver *how* the buffer will be used — each use case requires a flag:
    //
    //   STORAGE   → accessible from a compute shader
    //   UNIFORM   → small read-only data (struct of constants)
    //   COPY_SRC  → can be the source of a copy command
    //   COPY_DST  → can be the destination of a copy command
    //   MAP_READ  → can be mapped so the CPU reads from it

    // Input: pre-filled with our pixel data.  The shader reads it as
    // `var<storage, read>`.  COPY_DST is needed by create_buffer_init internally.
    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label:    Some("input"),
        contents: bytemuck::cast_slice(&input_u32),
        usage:    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    // Output: the shader writes its result here (`var<storage, read_write>`).
    // COPY_SRC lets us copy it to the staging buffer afterwards.
    let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("output"),
        size:               buf_size,
        usage:              wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // Params: a tiny struct with the image dimensions, read by the shader as a
    // `var<uniform>`.  Uniforms are small, read-only, and identical for every
    // GPU thread — perfect for global constants like width and height.
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        width:  u32,
        height: u32,
    }

    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label:    Some("params"),
        contents: bytemuck::bytes_of(&Params { width, height }),
        usage:    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    // Staging: the only buffer the CPU can read back.
    // STORAGE cannot be combined with MAP_READ — hence this two-step approach.
    // After the compute pass: output_buf → [copy] → staging_buf → [map] → CPU.
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("staging"),
        size:               buf_size,
        usage:              wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // ── Shader module ─────────────────────────────────────────────────────────
    //
    // `include_str!` embeds the WGSL source file at *compile time*.
    // The driver compiles WGSL to native GPU code at runtime the first time
    // the pipeline is created.
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label:  Some("sobel.wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sobel.wgsl").into()),
    });

    // ── Compute pipeline ──────────────────────────────────────────────────────
    //
    // The pipeline bundles the shader with its resource layout.
    //
    // `layout: None` — wgpu *reflects* on the shader's `@group`/`@binding`
    //   annotations and infers the BindGroupLayout automatically.  This is the
    //   easiest way to get started; in production you'd specify it explicitly
    //   for better error messages and to share layouts across pipelines.
    //
    // `entry_point: None` — use the sole `@compute` function in the shader.
    //   If your shader has multiple entry points, name the one you want here.
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label:               Some("sobel_pipeline"),
        layout:              None,
        module:              &shader,
        entry_point:         None,
        compilation_options: Default::default(),
        cache:               None,
    });

    // ── Bind group ────────────────────────────────────────────────────────────
    //
    // A bind group connects concrete GPU buffers to the shader's @binding slots.
    // The layout (which binding has what type) is derived from the pipeline.
    //
    //   binding 0 → input_buf   (matches @group(0) @binding(0) in WGSL)
    //   binding 1 → output_buf  (matches @group(0) @binding(1) in WGSL)
    //   binding 2 → params_buf  (matches @group(0) @binding(2) in WGSL)
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label:   Some("sobel_bg"),
        layout:  &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding:  0,
                resource: input_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  1,
                resource: output_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding:  2,
                resource: params_buf.as_entire_binding(),
            },
        ],
    });

    // ── Command encoding ──────────────────────────────────────────────────────
    //
    // A CommandEncoder records GPU commands into a CommandBuffer.
    // Nothing runs yet — the GPU only sees work when you submit the finished
    // CommandBuffer to the Queue.  This lets you batch many operations together
    // and reduces driver overhead.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sobel_encoder"),
    });

    {
        // Begin a compute pass — a scope inside the command buffer where you
        // can set pipelines and dispatch work.
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label:            Some("sobel_pass"),
            timestamp_writes: None,
        });

        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);

        // ── Dispatch ──────────────────────────────────────────────────────────
        //
        // The shader uses @workgroup_size(16, 16):
        //   each workgroup  = 16 × 16 = 256 threads
        //   each thread     = processes exactly one pixel
        //
        // We need ⌈width/16⌉ × ⌈height/16⌉ workgroups to cover the full image.
        //
        // Example — a 1024 × 1024 image:
        //   64 × 64 = 4 096 workgroups
        //   4 096  × 256 = 1 048 576 threads launched simultaneously
        //
        // The GPU schedules these across all available compute units in parallel.
        // That is the fundamental difference from the CPU version which processes
        // one pixel at a time in a loop.
        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);

        log::info!(
            "Dispatching {} × {} workgroups ({} parallel threads)",
            wg_x,
            wg_y,
            wg_x * wg_y * 256
        );

        pass.dispatch_workgroups(wg_x, wg_y, 1);
    } // ← compute pass ends here (dropped, finalized into the encoder)

    // Copy the output buffer to the staging buffer so the CPU can read it.
    // This must happen *after* the compute pass in the same command buffer.
    encoder.copy_buffer_to_buffer(&output_buf, 0, &staging_buf, 0, buf_size);

    // Submit the fully recorded command buffer to the GPU queue.
    // The GPU starts executing asynchronously from this point.
    queue.submit(Some(encoder.finish()));

    // ── Async readback ────────────────────────────────────────────────────────
    //
    // `map_async` schedules a buffer mapping: once the GPU finishes all
    // previously submitted work *and* the buffer is ready, our callback fires.
    //
    // We bridge the callback into async/await with a oneshot channel:
    //   callback fires → tx.send(result) → rx.await resolves → we read
    //
    // Platform behaviour:
    //   Native: device.poll(wait_indefinitely) *blocks* the thread until the
    //           GPU is done and the callback has fired.  Then rx.await returns
    //           immediately (the message is already in the channel).
    //
    //   WASM:   device.poll is a no-op (the browser owns the GPU scheduler).
    //           rx.await *yields* to the JS event loop.  The browser's WebGPU
    //           backend calls our callback when the GPU finishes, which sends
    //           on the channel.  The next tick, rx.await resolves.
    let (tx, rx) =
        futures_channel::oneshot::channel::<Result<(), wgpu::BufferAsyncError>>();

    staging_buf.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        // This closure is called by wgpu (or the browser) when the GPU is done.
        tx.send(result).ok();
    });

    // Drive the GPU forward.
    // wgpu 24 uses `Maintain` (PollType was introduced in a later version).
    //   Native: Maintain::Wait blocks the thread until all submitted work is done,
    //           so rx.await returns immediately (message already in channel).
    //   WASM:   Maintain::Poll is a no-op — the browser WebGPU backend manages
    //           scheduling. rx.await below yields to the JS event loop, which
    //           lets the browser call our callback when the GPU is ready.
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::Maintain::Wait);

    #[cfg(target_arch = "wasm32")]
    device.poll(wgpu::Maintain::Poll);

    // Wait for the mapping to complete (see platform notes above).
    rx.await
        .map_err(|_| "Readback channel was dropped unexpectedly".to_string())?
        .map_err(|e| format!("Buffer mapping failed: {e:?}"))?;

    // ── Read and unpack ───────────────────────────────────────────────────────

    let mapped_range = staging_buf.slice(..).get_mapped_range();
    let output_u32: &[u32] = bytemuck::cast_slice(&mapped_range);

    // Unpack each u32 back into four RGBA bytes.
    let mut result = vec![0u8; pixel_count * 4];
    for (i, &px) in output_u32.iter().enumerate() {
        result[i * 4    ] = (px        & 0xFF) as u8; // R
        result[i * 4 + 1] = (px >>  8  & 0xFF) as u8; // G
        result[i * 4 + 2] = (px >> 16  & 0xFF) as u8; // B
        result[i * 4 + 3] = (px >> 24  & 0xFF) as u8; // A
    }

    // Must drop the mapped range view before calling unmap.
    drop(mapped_range);
    staging_buf.unmap();

    Ok(result)
}
