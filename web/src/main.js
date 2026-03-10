/**
 * main.js — orchestrates the CPU vs GPU comparison in the browser.
 *
 * Flow:
 *   1. Import and initialise the WASM module (compiled from Rust via wasm-pack)
 *   2. User selects an image → draw to the "original" canvas
 *   3. "Run CPU & GPU" button:
 *       a. Extract raw RGBA pixels from the canvas
 *       b. Call process_cpu() — sync Rust function, times the loop
 *       c. Call process_gpu() — async Rust/wgpu function, times the full round-trip
 *       d. Paint results onto the CPU and GPU canvases
 *       e. Display timings and speedup
 */

// ── Import the wasm-pack output ───────────────────────────────────────────────
//
// wasm-pack build --target web  produces:
//   web/pkg/hello_wgpu_starter.js          — ES module with the JS bindings
//   web/pkg/hello_wgpu_starter_bg.wasm     — the compiled WebAssembly binary
//
// `init` must be called once before using any exported Rust functions.
// vite-plugin-wasm + vite-plugin-top-level-await handle the async loading.
import init, { process_cpu, process_gpu } from '../pkg/hello_wgpu_starter.js'

// ── DOM references ────────────────────────────────────────────────────────────
const uploadZone   = document.getElementById('upload-zone')
const fileInput    = document.getElementById('file-input')
const btnProcess   = document.getElementById('btn-process')
const btnClear     = document.getElementById('btn-clear')
const speedupBadge = document.getElementById('speedup-badge')
const statusEl     = document.getElementById('status')

const canvasOrig = document.getElementById('canvas-original')
const canvasCpu  = document.getElementById('canvas-cpu')
const canvasGpu  = document.getElementById('canvas-gpu')

const badgeDims       = document.getElementById('badge-dims')
const badgeGpuThreads = document.getElementById('badge-gpu-threads')
const footerOrig      = document.getElementById('footer-original')
const footerCpu       = document.getElementById('footer-cpu')
const footerGpu       = document.getElementById('footer-gpu')

// Current image data — set when the user loads an image
let imageDataCache = null

// ── Initialise WASM ───────────────────────────────────────────────────────────
//
// `init()` fetches the .wasm binary and compiles it in the browser.
// After this resolves, process_cpu() and process_gpu() are available.
setStatus('Loading WebAssembly module…')

await init()

setStatus('Ready — upload an image to begin.')
btnProcess.disabled = false   // will be re-enabled after image load

// ── File input handling ───────────────────────────────────────────────────────
uploadZone.addEventListener('click', () => fileInput.click())
fileInput.addEventListener('change', e => loadFile(e.target.files[0]))

uploadZone.addEventListener('dragover', e => {
  e.preventDefault()
  uploadZone.classList.add('drag-over')
})
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'))
uploadZone.addEventListener('drop', e => {
  e.preventDefault()
  uploadZone.classList.remove('drag-over')
  loadFile(e.dataTransfer.files[0])
})

// ── Load and draw the image ───────────────────────────────────────────────────
function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    setStatus('Please select an image file.', true)
    return
  }

  const url = URL.createObjectURL(file)
  const img  = new Image()

  img.onload = () => {
    const { naturalWidth: w, naturalHeight: h } = img

    // Draw the image onto the original canvas
    canvasOrig.width  = w
    canvasOrig.height = h
    const ctx = canvasOrig.getContext('2d')
    ctx.drawImage(img, 0, 0)

    // Cache the pixel data so we don't re-read the canvas on every run
    imageDataCache = ctx.getImageData(0, 0, w, h)

    // Reset result canvases
    canvasCpu.width  = w; canvasCpu.height  = h
    canvasGpu.width  = w; canvasGpu.height  = h

    badgeDims.textContent       = `${w} × ${h}`
    badgeGpuThreads.textContent = `${w * h} threads`
    footerOrig.innerHTML        = `<span class="time">${(w * h).toLocaleString()} pixels</span>`
    footerCpu.textContent       = '—'
    footerGpu.textContent       = '—'
    speedupBadge.style.display  = 'none'

    URL.revokeObjectURL(url)
    btnProcess.disabled = false
    btnClear.disabled   = false
    setStatus(`Image loaded: ${w} × ${h} — press "Run CPU & GPU" to process.`)
  }

  img.onerror = () => setStatus('Failed to load image.', true)
  img.src = url
}

// ── Clear ─────────────────────────────────────────────────────────────────────
btnClear.addEventListener('click', () => {
  imageDataCache = null
  ;[canvasOrig, canvasCpu, canvasGpu].forEach(c => {
    c.width = 0; c.height = 0
  })
  footerOrig.textContent      = '—'
  footerCpu.textContent       = '—'
  footerGpu.textContent       = '—'
  badgeDims.textContent       = 'no image'
  badgeGpuThreads.textContent = 'parallel threads'
  speedupBadge.style.display  = 'none'
  btnProcess.disabled         = true
  btnClear.disabled           = true
  fileInput.value             = ''
  setStatus('Cleared.')
})

// ── Process ───────────────────────────────────────────────────────────────────
btnProcess.addEventListener('click', runProcessing)

async function runProcessing() {
  if (!imageDataCache) {
    setStatus('Load an image first.', true)
    return
  }

  const { data, width, height } = imageDataCache

  // wasm-bindgen expects Uint8Array; ImageData.data is Uint8ClampedArray.
  // Both have the same memory layout — a Uint8Array view over the same buffer
  // avoids any copying.
  const pixels = new Uint8Array(data.buffer)

  btnProcess.disabled = true
  speedupBadge.style.display = 'none'
  setStatus('Running…')

  // ── CPU ────────────────────────────────────────────────────────────────────
  //
  // process_cpu is a synchronous Rust function exposed via wasm-bindgen.
  // It runs the sequential Sobel loop in WebAssembly.
  // We time it with performance.now() on the JS side.
  footerCpu.textContent = 'Running…'
  const t0  = performance.now()
  const cpuResult = process_cpu(pixels, width, height)
  const cpuMs = performance.now() - t0

  // Paint CPU result onto its canvas
  paintResult(canvasCpu, cpuResult, width, height)
  footerCpu.innerHTML = `<span class="time">${cpuMs.toFixed(1)} ms</span>
    <span class="threads">(1 thread, sequential)</span>`

  setStatus('CPU done. Starting GPU…')

  // ── GPU ────────────────────────────────────────────────────────────────────
  //
  // process_gpu is an async Rust function — it returns a JS Promise because:
  //   • wgpu's request_adapter / request_device are async (browser negotiation)
  //   • buffer map_async is async (waits for GPU to finish the dispatch)
  //
  // The timing here includes the full round-trip:
  //   upload pixels → dispatch shader → copy → map → download
  //
  // Note: first call includes GPU initialisation overhead.  Subsequent calls
  // on a cached device would be faster — this shows the worst-case latency.
  footerGpu.textContent = 'Waiting for GPU…'
  const t1  = performance.now()
  const gpuResult = await process_gpu(pixels, width, height)
  const gpuMs = performance.now() - t1

  // Paint GPU result onto its canvas
  paintResult(canvasGpu, gpuResult, width, height)

  const workgroups = `${Math.ceil(width/16)} × ${Math.ceil(height/16)}`
  footerGpu.innerHTML = `<span class="time">${gpuMs.toFixed(1)} ms</span>
    <span class="threads">(${workgroups} workgroups, ${(width*height).toLocaleString()} threads)</span>`

  // ── Speedup badge ──────────────────────────────────────────────────────────
  const speedup = cpuMs / gpuMs
  speedupBadge.textContent   = `${speedup.toFixed(1)}× speedup`
  speedupBadge.style.display = 'inline-block'

  setStatus(
    `Done. CPU: ${cpuMs.toFixed(1)} ms — GPU: ${gpuMs.toFixed(1)} ms ` +
    `(${speedup.toFixed(1)}× speedup incl. init + upload + download)`
  )
  btnProcess.disabled = false
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/**
 * Paint a flat Uint8Array of RGBA bytes onto a canvas element.
 * @param {HTMLCanvasElement} canvas
 * @param {Uint8Array}        bytes   — flat RGBA, length = width * height * 4
 * @param {number}            width
 * @param {number}            height
 */
function paintResult(canvas, bytes, width, height) {
  canvas.width  = width
  canvas.height = height
  const ctx     = canvas.getContext('2d')

  // ImageData requires Uint8ClampedArray — same layout, values are clamped to
  // [0, 255].  We copy once here (required by the ImageData constructor).
  const clamped = new Uint8ClampedArray(bytes)
  const imgData = new ImageData(clamped, width, height)
  ctx.putImageData(imgData, 0, 0)
}

/**
 * Update the status bar.
 * @param {string}  msg
 * @param {boolean} [isError]
 */
function setStatus(msg, isError = false) {
  statusEl.textContent = msg
  statusEl.className   = isError ? 'error' : ''
}
