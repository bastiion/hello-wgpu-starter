/**
 * main.js — orchestrates the CPU vs GPU comparison in the browser.
 *
 * Two demos, switchable via tabs:
 *
 *  Sobel edges  — single-pass edge detection, grayscale output.
 *                 GPU advantage: buffer caching means allocation cost is paid
 *                 only once; subsequent runs are pure ~1 ms compute.
 *
 *  Box blur     — N-pass 3×3 average blur, colour output.
 *                 GPU advantage: all N dispatches go into one command buffer;
 *                 the CPU must loop N times sequentially. At N=10 the GPU
 *                 is ~10× faster.
 */

// ── Import the wasm-pack output ───────────────────────────────────────────────
import init, { process_cpu, process_blur_cpu, Gpu } from '../pkg/hello_wgpu_starter.js'

// ── DOM references ────────────────────────────────────────────────────────────
const uploadZone   = document.getElementById('upload-zone')
const fileInput    = document.getElementById('file-input')
const btnProcess   = document.getElementById('btn-process')
const btnClear     = document.getElementById('btn-clear')
const speedupBadge = document.getElementById('speedup-badge')
const statusEl     = document.getElementById('status')
const blurControls = document.getElementById('blur-controls')
const passesInput  = document.getElementById('passes')
const passesLabel  = document.getElementById('passes-label')

const canvasOrig = document.getElementById('canvas-original')
const canvasCpu  = document.getElementById('canvas-cpu')
const canvasGpu  = document.getElementById('canvas-gpu')

const badgeDims       = document.getElementById('badge-dims')
const badgeGpuThreads = document.getElementById('badge-gpu-threads')
const footerOrig      = document.getElementById('footer-original')
const footerCpu       = document.getElementById('footer-cpu')
const footerGpu       = document.getElementById('footer-gpu')
const labelCpu        = document.getElementById('label-cpu')
const labelGpu        = document.getElementById('label-gpu')

const explainerSobel = document.getElementById('explainer-sobel')
const explainerBlur  = document.getElementById('explainer-blur')

// ── State ─────────────────────────────────────────────────────────────────────
let imageDataCache = null
let gpu            = null   // Gpu instance — null until Gpu.create() resolves
let gpuInitMs      = null   // one-time init cost, shown in the GPU panel footer
let activeTab      = 'sobel'

// ── Step 1: Load WASM module ──────────────────────────────────────────────────
setStatus('Loading WebAssembly module…')
await init()

// ── Step 2: Initialise the GPU context ───────────────────────────────────────
setStatus('Initialising GPU (Instance → Adapter → Device)…')
footerGpu.textContent = 'Initialising…'

try {
  const t0 = performance.now()
  gpu       = await Gpu.create()
  gpuInitMs = (performance.now() - t0).toFixed(1)

  footerGpu.innerHTML =
    `<span class="time">Init: ${gpuInitMs} ms</span>` +
    `<span class="threads"> (one-time · device cached)</span>`

  setStatus('Ready — upload an image to begin.')
} catch (e) {
  setStatus(`WebGPU unavailable: ${e}. Try Chrome 113+ or enable dom.webgpu.enabled in Firefox.`, true)
  footerGpu.innerHTML = '<span style="color:var(--red)">WebGPU not available</span>'
}

// ── Tab switching ─────────────────────────────────────────────────────────────
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab

    // Update tab button styles
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'))
    btn.classList.add('active')

    // Show / hide passes slider
    blurControls.style.display = activeTab === 'blur' ? 'flex' : 'none'

    // Update panel labels
    updatePanelLabels()

    // Update explainer
    explainerSobel.classList.toggle('active', activeTab === 'sobel')
    explainerBlur.classList.toggle('active',  activeTab === 'blur')

    // Update process button text
    updateButtonText()

    // Clear result canvases when switching tabs to avoid showing stale output
    clearResultCanvases()
    speedupBadge.style.display = 'none'
    footerCpu.textContent = '—'
    if (gpuInitMs) {
      footerGpu.innerHTML =
        `<span class="time">Init: ${gpuInitMs} ms</span>` +
        `<span class="threads"> (one-time · device cached)</span>`
    }
  })
})

// ── Passes slider ─────────────────────────────────────────────────────────────
passesInput.addEventListener('input', () => {
  passesLabel.textContent = passesInput.value
  updateButtonText()
})

function updateButtonText() {
  if (activeTab === 'blur') {
    btnProcess.textContent = `⚡ Run CPU & GPU (${passesInput.value} passes)`
  } else {
    btnProcess.textContent = '⚡ Run CPU & GPU'
  }
}

function updatePanelLabels() {
  if (activeTab === 'sobel') {
    labelCpu.textContent = 'CPU — sequential loop'
    labelGpu.textContent = 'GPU — compute shader'
  } else {
    labelCpu.textContent = `CPU — ${passesInput.value}-pass blur loop`
    labelGpu.textContent = `GPU — ${passesInput.value}-pass blur (1 command buffer)`
  }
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

    canvasOrig.width  = w
    canvasOrig.height = h
    const ctx = canvasOrig.getContext('2d')
    ctx.drawImage(img, 0, 0)

    imageDataCache = ctx.getImageData(0, 0, w, h)

    canvasCpu.width  = w; canvasCpu.height  = h
    canvasGpu.width  = w; canvasGpu.height  = h

    badgeDims.textContent       = `${w} × ${h}`
    badgeGpuThreads.textContent = `${w * h} threads`
    footerOrig.innerHTML =
      `<span class="time">${(w * h).toLocaleString()} pixels</span>`
    footerCpu.textContent = '—'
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
  footerOrig.textContent = '—'
  footerCpu.textContent  = '—'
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
  const pixels = new Uint8Array(data.buffer)
  const passes = parseInt(passesInput.value, 10)

  btnProcess.disabled        = true
  speedupBadge.style.display = 'none'
  setStatus('Running…')

  updatePanelLabels()

  if (activeTab === 'sobel') {
    await runSobel(pixels, width, height)
  } else {
    await runBlur(pixels, width, height, passes)
  }

  btnProcess.disabled = false
}

async function runSobel(pixels, width, height) {
  // ── CPU ─────────────────────────────────────────────────────────────────────
  footerCpu.textContent = 'Running…'
  const t0        = performance.now()
  const cpuResult = process_cpu(pixels, width, height)
  const cpuMs     = performance.now() - t0

  paintResult(canvasCpu, cpuResult, width, height)
  footerCpu.innerHTML =
    `<span class="time">${cpuMs.toFixed(1)} ms</span>` +
    `<span class="threads"> (1 thread · sequential loop)</span>`

  setStatus('CPU Sobel done. Dispatching GPU compute shader…')

  // ── GPU ─────────────────────────────────────────────────────────────────────
  footerGpu.textContent = 'Dispatching…'
  const t1        = performance.now()
  const gpuResult = await gpu.process_sobel(pixels, width, height)
  const gpuMs     = performance.now() - t1

  paintResult(canvasGpu, gpuResult, width, height)

  const wgX     = Math.ceil(width  / 16)
  const wgY     = Math.ceil(height / 16)
  const threads = (wgX * wgY * 256).toLocaleString()
  footerGpu.innerHTML =
    `<span class="time">${gpuMs.toFixed(1)} ms</span>` +
    `<span class="threads"> (${wgX}×${wgY} workgroups · ${threads} threads)</span>` +
    `<br><span class="threads">GPU init was ${gpuInitMs} ms (one-time, cached)</span>`

  showSpeedup(cpuMs, gpuMs,
    `CPU: ${cpuMs.toFixed(1)} ms (sequential) — ` +
    `GPU: ${gpuMs.toFixed(1)} ms compute + ${gpuInitMs} ms init (cached) — `
  )
}

async function runBlur(pixels, width, height, passes) {
  // ── CPU ─────────────────────────────────────────────────────────────────────
  footerCpu.textContent = 'Running…'
  const t0        = performance.now()
  const cpuResult = process_blur_cpu(pixels, width, height, passes)
  const cpuMs     = performance.now() - t0

  paintResult(canvasCpu, cpuResult, width, height)
  footerCpu.innerHTML =
    `<span class="time">${cpuMs.toFixed(1)} ms</span>` +
    `<span class="threads"> (${passes} passes · sequential)</span>`

  setStatus(`CPU blur (${passes}×) done. Dispatching GPU…`)

  // ── GPU ─────────────────────────────────────────────────────────────────────
  footerGpu.textContent = 'Dispatching…'
  const t1        = performance.now()
  const gpuResult = await gpu.process_blur(pixels, width, height, passes)
  const gpuMs     = performance.now() - t1

  paintResult(canvasGpu, gpuResult, width, height)

  const wgX     = Math.ceil(width  / 16)
  const wgY     = Math.ceil(height / 16)
  const threads = (wgX * wgY * 256).toLocaleString()
  footerGpu.innerHTML =
    `<span class="time">${gpuMs.toFixed(1)} ms</span>` +
    `<span class="threads"> (${passes} passes · 1 cmd buf · ${threads} threads)</span>` +
    `<br><span class="threads">GPU init was ${gpuInitMs} ms (one-time, cached)</span>`

  showSpeedup(cpuMs, gpuMs,
    `${passes} passes — CPU: ${cpuMs.toFixed(1)} ms — GPU: ${gpuMs.toFixed(1)} ms — `
  )
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function showSpeedup(cpuMs, gpuMs, statusPrefix) {
  const speedup = cpuMs / gpuMs
  speedupBadge.textContent   = `${speedup.toFixed(1)}× speedup`
  speedupBadge.style.display = 'inline-block'
  setStatus(statusPrefix + `${speedup.toFixed(1)}× speedup on pure compute`)
}

function clearResultCanvases() {
  const w = imageDataCache ? imageDataCache.width  : 0
  const h = imageDataCache ? imageDataCache.height : 0
  canvasCpu.width = w; canvasCpu.height = h
  canvasGpu.width = w; canvasGpu.height = h
}

function paintResult(canvas, bytes, width, height) {
  canvas.width  = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  ctx.putImageData(new ImageData(new Uint8ClampedArray(bytes), width, height), 0, 0)
}

function setStatus(msg, isError = false) {
  statusEl.textContent = msg
  statusEl.className   = isError ? 'error' : ''
}
