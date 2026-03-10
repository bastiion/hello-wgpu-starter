// =============================================================================
// sobel.wgsl  —  Sobel Edge Detection Compute Shader
// =============================================================================
//
// The Sobel operator detects edges by computing the *gradient* of pixel
// intensity at each location in the image.
//
// For every pixel (x, y) we look at its 8 neighbours in a 3×3 window and
// apply two convolution kernels:
//
//   Gx  (amplifies vertical edges — changes left↔right):
//   ┌──────────────────┐
//   │  -1    0   +1    │
//   │  -2    0   +2    │    ← centre column is zero (no contribution)
//   │  -1    0   +1    │
//   └──────────────────┘
//
//   Gy  (amplifies horizontal edges — changes top↔bottom):
//   ┌──────────────────┐
//   │  -1   -2   -1    │
//   │   0    0    0    │    ← middle row is zero (no contribution)
//   │  +1   +2   +1    │
//   └──────────────────┘
//
//   edge magnitude = sqrt(Gx² + Gy²),  normalised to [0, 1]
//
// ─── Why this is a perfect fit for GPU compute ───────────────────────────────
//
// Every pixel's output depends only on its 8 neighbours — never on the
// output of any other pixel.  This means:
//   • No data hazards between threads
//   • Every thread can run completely independently
//   → The GPU can compute ALL pixels simultaneously
//
// On a modern GPU with thousands of shader cores a 1024×1024 image
// (~1 million pixels) is processed in a handful of milliseconds.
// On a single CPU core the same nested loop takes 10–100× longer.
//
// =============================================================================


// ── Bind group 0 ──────────────────────────────────────────────────────────────
// These @binding indices must match the entries in compute_pipeline.rs.

/// Image dimensions — identical for every GPU thread.
/// `var<uniform>` is read-only and stored in fast constant memory.
struct Params {
    width:  u32,
    height: u32,
}

/// Flat input pixel array.  One u32 per pixel, RGBA packed as:
///   bits  0.. 7 = R,  8..15 = G,  16..23 = B,  24..31 = A
/// `read` means the shader cannot write to this buffer.
@group(0) @binding(0) var<storage, read>       input:  array<u32>;

/// Flat output pixel array.  Same packing as input.
/// `read_write` means the shader both reads and writes (here we only write).
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

/// Image dimensions.
@group(0) @binding(2) var<uniform>             params: Params;


// ── Helper functions ──────────────────────────────────────────────────────────

/// Unpack a u32 RGBA pixel into a vec4<f32> with each component in [0.0, 1.0].
fn unpack_rgba(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32( packed        & 0xFFu) / 255.0,   // R
        f32((packed >>  8) & 0xFFu) / 255.0,   // G
        f32((packed >> 16) & 0xFFu) / 255.0,   // B
        f32((packed >> 24) & 0xFFu) / 255.0,   // A
    );
}

/// Convert RGBA to a single grayscale luminance value.
/// BT.601 luma coefficients — the same weights used in the CPU version.
fn luminance(rgba: vec4<f32>) -> f32 {
    return dot(rgba.rgb, vec3<f32>(0.299, 0.587, 0.114));
}

/// Pack a grayscale float back into an RGBA u32 (grey, grey, grey, 255).
fn pack_gray(gray: f32) -> u32 {
    let g = u32(clamp(gray, 0.0, 1.0) * 255.0);
    return g | (g << 8u) | (g << 16u) | (0xFFu << 24u);
}

/// Sample the grayscale value at pixel (x, y), clamping to the image border.
/// Threads near the edge of the image will read border pixels instead of going
/// out of bounds — same as the `clamp` in the CPU version's closure.
fn sample_gray(x: i32, y: i32) -> f32 {
    let cx  = clamp(x, 0, i32(params.width)  - 1);
    let cy  = clamp(y, 0, i32(params.height) - 1);
    let idx = u32(cy) * params.width + u32(cx);
    return luminance(unpack_rgba(input[idx]));
}


// ── Compute entry point ───────────────────────────────────────────────────────
//
// @workgroup_size(16, 16)
//   Each workgroup is a 2D grid of 16×16 = 256 GPU threads.
//   Using two dimensions maps naturally to image rows and columns.
//
// @builtin(global_invocation_id)
//   The absolute thread index across the entire dispatch grid.
//   id.x = image column  (0 … width-1)
//   id.y = image row     (0 … height-1)
//
// Every thread independently computes ONE output pixel:
//   1. Sample the 3×3 neighbourhood
//   2. Apply the Sobel Gx and Gy kernels
//   3. Write the edge magnitude to the output buffer
//
// Because there are no dependencies between pixels, every thread runs in
// parallel — that is the entire point of a compute shader.

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {

    // Guard: threads dispatched beyond the image boundary do nothing.
    // This occurs when the image dimensions are not multiples of 16
    // (e.g. a 100-pixel-wide image dispatches ⌈100/16⌉ = 7 workgroups = 112
    // threads in X; the 12 extra threads beyond column 99 are skipped here).
    if id.x >= params.width || id.y >= params.height {
        return;
    }

    let x = i32(id.x);
    let y = i32(id.y);

    // ── Sample the 3×3 neighbourhood ─────────────────────────────────────────
    //
    // Each sample_gray call reads from the *input* buffer (read-only).
    // Reading neighbouring pixels is safe because threads don't modify input.
    //
    //   tl  tc  tr         top-left   top-centre    top-right
    //   ml  ··  mr    →    mid-left   (this pixel)  mid-right
    //   bl  bc  br         bot-left   bot-centre    bot-right
    //
    let tl = sample_gray(x - 1, y - 1);
    let tc = sample_gray(x,     y - 1);
    let tr = sample_gray(x + 1, y - 1);
    let ml = sample_gray(x - 1, y    );
    // centre pixel (x, y) is not used in the Sobel kernel
    let mr = sample_gray(x + 1, y    );
    let bl = sample_gray(x - 1, y + 1);
    let bc = sample_gray(x,     y + 1);
    let br = sample_gray(x + 1, y + 1);

    // ── Apply Sobel kernels ───────────────────────────────────────────────────
    //
    //  Gx = (-1)·tl + 0·tc + (+1)·tr
    //       (-2)·ml + 0··· + (+2)·mr
    //       (-1)·bl + 0·bc + (+1)·br
    //
    //  Gy = (-1)·tl + (-2)·tc + (-1)·tr
    //        0 ·ml +   0 ··· +   0 ·mr
    //       (+1)·bl + (+2)·bc + (+1)·br
    //
    let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
    let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;

    // ── Compute edge magnitude ────────────────────────────────────────────────
    //
    // The maximum possible |gx| when all coefficients align is:
    //   1·1 + 2·1 + 1·1 = 4  (using normalised grayscale values in [0,1])
    // Similarly for |gy|.  The maximum magnitude is therefore 4·sqrt(2) ≈ 5.66.
    // Dividing by that value normalises the result to [0, 1].
    let magnitude = clamp(
        sqrt(gx * gx + gy * gy) / (4.0 * 1.41421356),
        0.0,
        1.0,
    );

    // ── Write output ──────────────────────────────────────────────────────────
    //
    // Each thread writes exactly one element of the output array.
    // Because all threads write to *different* indices there are no races.
    let out_idx     = id.y * params.width + id.x;
    output[out_idx] = pack_gray(magnitude);
}
