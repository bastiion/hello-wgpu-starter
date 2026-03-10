/**
 * main.js — orchestrates the CPU vs GPU comparison in the browser.
 *
 * Key insight on timing:
 *   wgpu initialisation (Instance → Adapter → Device + Queue) costs ~50–300 ms
 *   and only needs to happen ONCE. The actual compute dispatch for a typical
 *   image is ~2–10 ms. Previously both were lumped together, making GPU look
 *   slow. Now we separate them:
 *
 *   Page load:  `await Gpu.create()`         ← one-time init, timed once
 *   Per image:  `await gpu.process_sobel()`  ← pure compute, timed each run
 */

// ── Import the wasm-pack output ───────────────────────────────────────────────
//
// `Gpu`         — cached GPU context class (create once, reuse many times)
// `process_cpu` — synchronous CPU Sobel function
import init, { process_cpu, Gpu } from '../pkg/hello_wgpu_starter.js'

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

// ── State ─────────────────────────────────────────────────────────────────────
let imageDataCache = null
let gpu            = null   // Gpu instance — null until Gpu.create() resolves
let gpuInitMs      = null   // one-time init cost, shown in the GPU panel footer

// ── Step 1: Load WASM module ──────────────────────────────────────────────────
setStatus('Loading WebAssembly module…')
await init()

// ── Step 2: Initialise the GPU context ───────────────────────────────────────
//
// `Gpu.create()` runs the expensive one-time wgpu setup:
//   Instance → request_adapter → request_device  (~50–300 ms)
//
// We do this immediately after WASM loads — before the user uploads an image —
// so the cost is hidden in page-load time, not charged to the first run.
setStatus('Initialising GPU (Instance → Adapter → Device)…')
footerGpu.textContent = 'Initialising…'

try {
  const t0 = performance.now()
  gpu       = await Gpu.create()
  gpuInitMs = (performance.now() - t0).toFixed(1)

  // Show the one-time init cost in the GPU panel footer permanently
  footerGpu.innerHTML =
    `<span class="time">Init: ${gpuInitMs} ms</span>` +
    `<span class="threads"> (one-time · device cached)</span>`

  setStatus('Ready — upload an image to begin.')
} catch (e) {
  setStatus(`WebGPU unavailable: ${e}. Try Chrome 113+ or enable dom.webgpu.enabled in Firefox.`, true)
  footerGpu.innerHTML = '<span style="color:var(--red)">WebGPU not available</span>'
}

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

    // Draw onto the "Original" canvas
    canvasOrig.width  = w
    canvasOrig.height = h
    const ctx = canvasOrig.getContext('2d')
    ctx.drawImage(img, 0, 0)

    // Cache pixel data so we don't re-read on every run
    imageDataCache = ctx.getImageData(0, 0, w, h)

    // Reset result canvases
    canvasCpu.width  = w; canvasCpu.height  = h
    canvasGpu.width  = w; canvasGpu.height  = h

    badgeDims.textContent       = `${w} × ${h}`
    badgeGpuThreads.textContent = `${w * h} threads`
    footerOrig.innerHTML =
      `<span class="time">${(w * h).toLocaleString()} pixels</span>`
    footerCpu.textContent = '—'
    // Keep GPU footer showing init time — process_sobel will update it
    speedupBadge.style.display = 'none'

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
  ;[canvasOrig, canvasCpu, canvasGpu].forEach(c => { c.width = 0; c.height = 0 })
  footerOrig.textContent      = '—'
  footerCpu.textContent       = '—'
  // Restore GPU init time in footer after clearing
  footerGpu.innerHTML = gpuInitMs
    ? `<span class="time">Init: ${gpuInitMs} ms</span><span class="threads"> (one-time · device cached)</span>`
    : '—'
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
  if (!imageDataCache) { setStatus('Load an image first.', true); return }
  if (!gpu) { setStatus('GPU not available — check the console for details.', true); return }

  const { data, width, height } = imageDataCache

  // wasm-bindgen expects Uint8Array; ImageData.data is Uint8ClampedArray.
  // A Uint8Array view over the same buffer avoids copying.
  const pixels = new Uint8Array(data.buffer)

  btnProcess.disabled        = true
  speedupBadge.style.display = 'none'
  setStatus('Running…')

  // ── CPU ────────────────────────────────────────────────────────────────────
  //
  // process_cpu is a synchronous Rust/WASM function: it runs the sequential
  // Sobel loop and returns when done. We measure wall-clock time around it.
  footerCpu.textContent = 'Running…'
  const t0        = performance.now()
  const cpuResult = process_cpu(pixels, width, height)
  const cpuMs     = performance.now() - t0

  paintResult(canvasCpu, cpuResult, width, height)
  footerCpu.innerHTML =
    `<span class="time">${cpuMs.toFixed(1)} ms</span>` +
    `<span class="threads"> (1 thread · sequential loop)</span>`

  setStatus('CPU done. Dispatching GPU compute shader…')

  // ── GPU ────────────────────────────────────────────────────────────────────
  //
  // gpu.process_sobel is an async Rust method. The `Gpu` object was created
  // once at page load and cached; calling process_sobel reuses the existing
  // Device and Queue — no re-initialisation.
  //
  // This timing measures only the actual GPU work:
  //   pack pixels into u32 → upload to storage buffer →
  //   dispatch_workgroups → copy output → map_async → download
  //
  // The one-time init cost (shown in the GPU panel footer) is NOT included.
  footerGpu.textContent = 'Dispatching…'
  const t1        = performance.now()
  const gpuResult = await gpu.process_sobel(pixels, width, height)
  const gpuMs     = performance.now() - t1

  paintResult(canvasGpu, gpuResult, width, height)

  const wgX      = Math.ceil(width  / 16)
  const wgY      = Math.ceil(height / 16)
  const threads  = (wgX * wgY * 256).toLocaleString()
  footerGpu.innerHTML =
    `<span class="time">${gpuMs.toFixed(1)} ms</span>` +
    `<span class="threads"> (${wgX}×${wgY} workgroups · ${threads} threads)</span>` +
    `<br><span class="threads">GPU init was ${gpuInitMs} ms (one-time, cached)</span>`

  // ── Speedup ────────────────────────────────────────────────────────────────
  const speedup = cpuMs / gpuMs
  speedupBadge.textContent   = `${speedup.toFixed(1)}× speedup`
  speedupBadge.style.display = 'inline-block'

  setStatus(
    `CPU: ${cpuMs.toFixed(1)} ms (sequential) — ` +
    `GPU: ${gpuMs.toFixed(1)} ms compute + ${gpuInitMs} ms init (cached) — ` +
    `${speedup.toFixed(1)}× speedup on pure compute`
  )
  btnProcess.disabled = false
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function paintResult(canvas, bytes, width, height) {
  canvas.width  = width
  canvas.height = height
  const ctx     = canvas.getContext('2d')
  // ImageData requires Uint8ClampedArray — copy once
  ctx.putImageData(new ImageData(new Uint8ClampedArray(bytes), width, height), 0, 0)
}

function setStatus(msg, isError = false) {
  statusEl.textContent = msg
  statusEl.className   = isError ? 'error' : ''
}
