# hello-wgpu-starter

A browser-based tech demo that runs the same image-processing algorithms on both the **CPU** (sequential Rust code compiled to WebAssembly) and the **GPU** (WGSL compute shaders via WebGPU), then shows you the timing side by side.

Upload an image, click **Run CPU & GPU**, and watch the speedup badge.

**Live demo** → deployed automatically to GitHub Pages on every push to `main`.

---

## What you will learn

This project is intentionally small and heavily commented. Every file is meant to be read.

| Topic | Where |
|---|---|
| Writing a WGSL compute shader | `src/shaders/sobel.wgsl`, `src/shaders/box_blur.wgsl` |
| Building a wgpu compute pipeline in Rust | `src/compute_pipeline.rs` |
| GPU buffer management (ping-pong, staging, readback) | `src/compute_pipeline.rs` |
| Exposing async Rust to JavaScript with `wasm-bindgen` | `src/lib.rs` |
| Caching the GPU context and buffers to avoid repeated init cost | `src/lib.rs` — the `Gpu` struct |
| Running wgpu on native **and** in the browser from the same codebase | `src/gpu_context.rs` + `Cargo.toml` |
| Compiling Rust to WebAssembly with `wasm-pack` | `Makefile`, this README |
| Bundling WASM + JS with Vite and Bun | `web/vite.config.js`, `web/package.json` |
| Automated build & deploy to GitHub Pages | `.github/workflows/deploy.yml` |

---

## Tech stack

| Layer | Technology |
|---|---|
| GPU API | [wgpu 24](https://wgpu.rs) — safe, cross-platform (Vulkan / Metal / DX12 / WebGPU) |
| Shader language | [WGSL](https://www.w3.org/TR/WGSL/) — the native shader language for WebGPU |
| Language | Rust (2021 edition) |
| WASM toolchain | [wasm-pack](https://rustwasm.github.io/wasm-pack/) + [wasm-bindgen](https://rustwasm.github.io/wasm-bindgen/) |
| Frontend bundler | [Vite 5](https://vitejs.dev) |
| Package manager | [Bun](https://bun.sh) |
| CI / CD | GitHub Actions → GitHub Pages |

---

## Prerequisites

| Tool | Install |
|---|---|
| Rust (stable) | `curl https://sh.rustup.rs -sSf \| sh` |
| wasm32 target | `rustup target add wasm32-unknown-unknown` |
| wasm-pack | `curl https://rustwasm.github.io/wasm-pack/installer/init.sh -sSf \| sh` |
| Bun | `curl -fsSL https://bun.sh/install \| bash` |

---

## Quick start

```bash
# 1. Clone the repo
git clone https://github.com/bastiion/hello-wgpu-starter
cd hello-wgpu-starter

# 2. Install JS dependencies + compile Rust → WASM + start dev server
make start
```

Open <http://localhost:5173> — WebGPU requires either `localhost` or HTTPS.

### Individual make targets

```
make install      # bun install in web/
make build        # wasm-pack build --release  (optimised, slower compile)
make build-dev    # wasm-pack build --dev      (fast compile, no wasm-opt)
make dev          # vite dev server on :5173
make watch        # cargo-watch: recompile Rust on every .rs / .wgsl save
make clean        # remove web/pkg, target/, web/node_modules
```

**Typical dev loop** — two terminals:

```
Terminal 1:  make watch   ← auto-recompiles Rust on save
Terminal 2:  make dev     ← Vite picks up the new .wasm automatically
```

---

## Project structure

```
hello-wgpu-starter/
├── src/
│   ├── lib.rs                  # WASM entry point; exposes Gpu class + CPU functions
│   ├── gpu_context.rs          # wgpu init: Instance → Adapter → Device + Queue
│   ├── compute_pipeline.rs     # BufferSet, run_sobel_gpu, run_blur_gpu
│   └── shaders/
│       ├── sobel.wgsl          # Sobel edge detection compute shader
│       └── box_blur.wgsl       # 3×3 box blur compute shader (ping-pong)
├── web/
│   ├── src/
│   │   └── main.js             # JS glue: loads WASM, wires UI, measures timing
│   ├── index.html              # Single-page app shell + explainer sections
│   ├── vite.config.js          # Vite config with vite-plugin-wasm
│   └── package.json
├── .github/
│   └── workflows/
│       └── deploy.yml          # Build WASM + Vite, deploy to GitHub Pages
├── Makefile                    # Dev workflow shortcuts
└── Cargo.toml
```

---

## How it works

### The two demos

#### Sobel edge detection

Each pixel's output depends only on the grayscale values of its 8 neighbours — never on any other pixel's output. This means every pixel can be computed **completely independently**.

```
CPU:  one for-loop processes ~1 million pixels one by one
GPU:  one dispatch sends ~65 000 workgroups of 256 threads each
      → all pixels run simultaneously across thousands of shader cores
```

The Sobel operator applies two 3×3 convolution kernels (Gx, Gy) to detect intensity gradients, then computes `edge = √(Gx² + Gy²)`.

#### Multi-pass box blur

Each pass replaces every pixel with the average of its 3×3 neighbourhood. Running N passes produces progressively stronger blur.

```
CPU:  N sequential passes, each iterating over the full image (ping-pong Vec swap)
GPU:  N dispatches recorded into a single command buffer
      → the GPU executes all N passes without any CPU round-trip
      → only one staging-buffer readback regardless of N
```

At N=1 the advantage is modest (upload + readback overhead dominates). At N=10 the GPU typically runs ~10× faster.

### GPU buffer layout

```
ping_buf    STORAGE | COPY_SRC | COPY_DST   ← initial pixel upload; alternates as input
pong_buf    STORAGE | COPY_SRC | COPY_DST   ← alternates as output
params_buf  UNIFORM | COPY_DST              ← image width / height (read by shader)
staging_buf MAP_READ | COPY_DST             ← CPU-readable readback target
```

Pixels are packed as one `u32` per pixel (R in bits 0–7, G in 8–15, B in 16–23, A in 24–31) to match WGSL's `array<u32>` storage buffers.

### Buffer caching — why the first run is slower

Creating a wgpu `Device + Queue` takes 50–300 ms. Allocating GPU buffers for a large image takes 25–45 ms. Both costs are paid **once** at page load:

```rust
// Expensive (~200 ms) — call once, cache the result
let gpu = await Gpu.create();

// Fast (~1–5 ms each) — buffers are reused across calls
let out = await gpu.process_sobel(pixels, w, h);
```

The `Gpu` struct holds the device/queue in an `Arc` and the `BufferSet` in a `RefCell<Option<Arc<BufferSet>>>`, reallocating only when image dimensions change.

---

## Why Rust + WASM instead of JavaScript?

- The CPU path is pure sequential Rust — no Web Workers, no SIMD, no tricks. It is intentionally slow so the GPU speedup is visible and meaningful.
- Rust's ownership model makes the async GPU readback safe without a garbage collector.
- The same Rust codebase compiles to native (Vulkan/Metal) for development and debugging without a browser.
- `wasm-bindgen` generates zero-overhead JS bindings; there is no JSON serialisation or copying beyond the pixel buffers themselves.

---

## Deploying to GitHub Pages

The included workflow (`.github/workflows/deploy.yml`) runs on every push to `main`:

1. Installs Rust + the `wasm32-unknown-unknown` target
2. Caches the Cargo registry with `Swatinem/rust-cache`
3. Installs `wasm-pack` and runs a release build
4. Installs JS dependencies with Bun and runs `vite build`
5. Deploys `web/dist/` to GitHub Pages

**To enable it in your fork:**

1. Go to **Settings → Pages → Source** and select **GitHub Actions**
2. Push to `main` — the workflow will run and print the live URL

The Vite build automatically sets `--base=/<repo-name>/` so all assets resolve correctly under the Pages subdirectory.

---

## Browser requirements

WebGPU is available in:

- Chrome / Edge 113+
- Firefox Nightly (behind a flag)
- Safari 18+ (macOS Sonoma)

The page shows an error status if `navigator.gpu` is not available.

---

## Further reading

- [WebGPU specification](https://www.w3.org/TR/webgpu/)
- [WGSL specification](https://www.w3.org/TR/WGSL/)
- [wgpu guide](https://sotrh.github.io/learn-wgpu/)
- [Rust and WebAssembly book](https://rustwasm.github.io/book/)
- [wasm-bindgen reference](https://rustwasm.github.io/wasm-bindgen/)
