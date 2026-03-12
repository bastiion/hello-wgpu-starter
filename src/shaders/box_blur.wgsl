// box_blur.wgsl — 3×3 average (box) blur, colour output
//
// Same binding layout as sobel.wgsl so the Rust bind-group code is reusable.
// Used in ping-pong multi-pass mode: pass 0 reads ping → writes pong,
// pass 1 reads pong → writes ping, etc.

struct Params { width: u32, height: u32 }

@group(0) @binding(0) var<storage, read>       input:  array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<uniform>             params: Params;

// Unpack an RGBA u32 into an RGB vec3<f32> in [0, 1]
fn unpack_rgb(p: u32) -> vec3<f32> {
    return vec3<f32>(
        f32( p        & 0xFFu) / 255.0,
        f32((p >>  8u) & 0xFFu) / 255.0,
        f32((p >> 16u) & 0xFFu) / 255.0,
    );
}

// Pack an RGB vec3<f32> and an alpha u32 back into a single RGBA u32
fn pack_rgba(rgb: vec3<f32>, a: u32) -> u32 {
    let r = u32(clamp(rgb.x * 255.0 + 0.5, 0.0, 255.0));
    let g = u32(clamp(rgb.y * 255.0 + 0.5, 0.0, 255.0));
    let b = u32(clamp(rgb.z * 255.0 + 0.5, 0.0, 255.0));
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

// Sample the input at (x, y) clamped to image bounds (border-replication)
fn sample_rgb(x: i32, y: i32) -> vec3<f32> {
    let cx = clamp(x, 0, i32(params.width)  - 1);
    let cy = clamp(y, 0, i32(params.height) - 1);
    return unpack_rgb(input[u32(cy) * params.width + u32(cx)]);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.width || id.y >= params.height { return; }

    // 3×3 neighbourhood sum
    var sum = vec3<f32>(0.0);
    for (var dy: i32 = -1; dy <= 1; dy++) {
        for (var dx: i32 = -1; dx <= 1; dx++) {
            sum += sample_rgb(i32(id.x) + dx, i32(id.y) + dy);
        }
    }

    // Preserve original alpha; write averaged colour
    let alpha = (input[id.y * params.width + id.x] >> 24u) & 0xFFu;
    output[id.y * params.width + id.x] = pack_rgba(sum / 9.0, alpha);
}
