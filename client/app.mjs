import { createEnhancer, enhanceSupported, hasWasmSimd, prepareEnhance, peakOf, preferredBackend, getActiveBackend, releaseEnhance } from '../src/browser.mjs'
import { prepareFast, enhanceFast } from '../src/fast-engine.mjs'
import { decodeWav, encodeWav } from '../src/wav.mjs'
import { resampleAt } from '../src/resample.mjs'
import { CONFIG } from './config.mjs'

const RATE = 48000
const MAX_RECORD_SECONDS = 600
const $ = (id) => document.getElementById(id)

/* ------------------------------------------------------------- carousel --- */
const track = $('sceneTrack')
const viewport = track.parentElement
const dots = $('sceneDots')
const scenes = [...track.querySelectorAll('.scene')]
let activeScene = 0

scenes.forEach((_, i) => {
  const b = document.createElement('button')
  b.setAttribute('aria-label', `Example ${i + 1}`)
  b.onclick = () => goTo(i)
  dots.appendChild(b)
})

function slideWidth() {
  // offsetWidth ignores the CSS transform, so scaled neighbours do not skew this
  return scenes[0].offsetWidth
}
function slideStep() {
  const gap = parseFloat(getComputedStyle(track).columnGap || getComputedStyle(track).gap) || 0
  return slideWidth() + gap
}

function paint() {
  scenes.forEach((s, i) => s.classList.toggle('is-center', i === activeScene))
  void track.offsetWidth // layout with the new active width before measuring
  const scene = scenes[activeScene]
  const w = scene.offsetWidth
  if (!w) { requestAnimationFrame(paint); return } // layout not ready yet
  const x = scene.offsetLeft - scenes[0].offsetLeft
  const offset = (viewport.clientWidth - w) / 2
  track.style.transform = `translateX(${offset - x}px)`
  ;[...dots.children].forEach((d, i) => d.setAttribute('aria-current', String(i === activeScene)))
}

function goTo(i) {
  activeScene = Math.max(0, Math.min(scenes.length - 1, i))
  paint()
}

$('scenePrev').onclick = () => goTo(activeScene - 1)
$('sceneNext').onclick = () => goTo(activeScene + 1)
window.addEventListener('resize', paint)
window.addEventListener('load', paint)
document.fonts?.ready.then(paint).catch(() => {})
requestAnimationFrame(paint)
paint()

/* ------------------------------------------------------------- demo modal --- */
const demo = {
  ctx: null,
  buffers: { normal: null, enhanced: null },
  peaks: { normal: null, enhanced: null },
  mode: 'normal',
  src: null,
  offset: 0,
  startAt: 0,
  playing: false,
  raf: 0,
  duration: 0,
  loaded: false,
}

function demoCtx() {
  if (!demo.ctx) demo.ctx = new AudioContext({ sampleRate: RATE })
  if (demo.ctx.state === 'suspended') demo.ctx.resume()
  return demo.ctx
}

function demoPosition() {
  if (!demo.playing) return demo.offset
  return Math.min(demo.duration, demo.offset + (demoCtx().currentTime - demo.startAt))
}

function demoDraw() {
  const c = $('demoWave')
  if (!c) return
  const dpr = window.devicePixelRatio || 1
  const w = c.clientWidth || 560
  const h = 110
  if (c.width !== Math.round(w * dpr)) {
    c.width = Math.round(w * dpr)
    c.height = Math.round(h * dpr)
  }
  const g = c.getContext('2d')
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.clearRect(0, 0, w, h)
  const peaks = demo.peaks[demo.mode]
  if (!peaks) return
  const n = peaks.length
  const mid = h / 2
  const prog = demo.duration ? Math.min(1, demoPosition() / demo.duration) : 0
  const bw = Math.max(1, (w / n) * 0.72)
  for (let i = 0; i < n; i++) {
    const x = (i + 0.5) * (w / n)
    const amp = Math.max(0.8, peaks[i] * (h * 0.44))
    g.fillStyle = i / n <= prog ? '#000' : '#cfcfcf'
    g.fillRect(x - bw / 2, mid - amp, bw, amp * 2)
  }
  g.fillStyle = '#000'
  g.fillRect(prog * w, 0, 1.5, h)
  $('demoTime').textContent = `${fmt(demoPosition())} / ${fmt(demo.duration)}`
}

function demoStop() {
  if (demo.src) {
    try { demo.src.stop() } catch { /* stopped */ }
    try { demo.src.disconnect() } catch { /* noop */ }
    demo.src = null
  }
}

function demoPlay() {
  const buf = demo.buffers[demo.mode]
  if (!buf) return
  const ctx = demoCtx()
  if (demo.offset >= demo.duration - 0.01) demo.offset = 0
  demoStop()
  const src = ctx.createBufferSource()
  src.buffer = buf
  src.connect(ctx.destination)
  src.start(0, demo.offset)
  demo.src = src
  demo.startAt = ctx.currentTime
  demo.playing = true
  $('demoIcon').innerHTML = '<path d="M6 5h4v14H6zM14 5h4v14h-4z"></path>'
  demoLoop()
}

function demoPause(atEnd = false) {
  const pos = atEnd ? 0 : demoPosition()
  demoStop()
  demo.playing = false
  cancelAnimationFrame(demo.raf)
  demo.offset = Math.min(pos, demo.duration)
  $('demoIcon').innerHTML = '<path d="M8 5v14l11-7z"></path>'
  demoDraw()
}

function demoLoop() {
  if (!demo.playing) return
  if (demoPosition() >= demo.duration) { demoPause(true); return }
  demoDraw()
  demo.raf = requestAnimationFrame(demoLoop)
}

function demoSetMode(on) {
  const next = on ? 'enhanced' : 'normal'
  if (demo.mode === next) return
  const wasPlaying = demo.playing
  const pos = demoPosition()
  if (wasPlaying) { demoStop(); demo.playing = false; cancelAnimationFrame(demo.raf) }
  demo.mode = next
  demo.offset = Math.min(pos, Math.max(0, demo.duration - 0.01))
  $('demoToggle').setAttribute('aria-checked', String(on))
  demoDraw()
  if (wasPlaying) demoPlay()
}

const assetBytes = new Map()
function fetchAsset(path) {
  if (!assetBytes.has(path)) {
    const p = fetch(new URL(path, import.meta.url)).then((r) => {
      if (!r.ok) throw new Error(`fetch ${path} failed: ${r.status}`)
      return r.arrayBuffer()
    })
    assetBytes.set(path, p)
    p.catch(() => assetBytes.delete(path))
  }
  return assetBytes.get(path)
}

// The sample in the main box is the same take as the Try it modal, so preload it
// once and reuse it. No model load is involved in fetching it.
fetchAsset('./assets/demo-before.wav').catch(() => {})

async function loadDemo() {
  if (demo.loaded) return
  const [b, a] = await Promise.all([
    fetchAsset('./assets/demo-before.wav'),
    fetchAsset('./assets/demo-after.wav'),
  ])
  const ctx = demoCtx()
  const mk = (buf) => {
    const { audio } = decodeWav(buf)
    const ab = ctx.createBuffer(1, audio.length, RATE)
    ab.copyToChannel(audio, 0)
    return { buf: ab, peaks: peaksOf(audio) }
  }
  const before = mk(b)
  const after = mk(a)
  demo.buffers.normal = before.buf
  demo.buffers.enhanced = after.buf
  demo.peaks.normal = before.peaks
  demo.peaks.enhanced = after.peaks
  demo.duration = after.buf.duration
  demo.loaded = true
  $('demoLoading').classList.add('hidden')
  $('demoBody').classList.remove('hidden')
  demoDraw()
  log('demo modal: pre-rendered pair ready')
}

let demoOpening = false
$('tryDemo').onclick = async () => {
  $('demoModal').classList.remove('hidden')
  document.body.style.overflow = 'hidden'
  if (demo.loaded) return
  demoOpening = true
  try { await loadDemo() } catch (err) {
    $('demoLoading').textContent = `Could not load the demo: ${err.message}`
    log(`demo load failed: ${err.message}`)
  } finally { demoOpening = false }
}

function closeDemo() {
  demoPause()
  $('demoModal').classList.add('hidden')
  document.body.style.overflow = ''
}
$('demoClose').onclick = closeDemo
$('demoModal').addEventListener('click', (e) => { if (e.target === $('demoModal')) closeDemo() })
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !$('demoModal').classList.contains('hidden')) closeDemo()
})
$('demoPlay').onclick = () => (demo.playing ? demoPause() : demoPlay())
$('demoToggle').onclick = () => demoSetMode(demo.mode !== 'enhanced')
$('demoWave').onclick = (e) => {
  const r = e.currentTarget.getBoundingClientRect()
  const t = ((e.clientX - r.left) / r.width) * demo.duration
  const wasPlaying = demo.playing
  if (wasPlaying) { demoStop(); demo.playing = false; cancelAnimationFrame(demo.raf) }
  demo.offset = Math.max(0, Math.min(demo.duration - 0.01, t))
  demoDraw()
  if (wasPlaying) demoPlay()
}
$('demoCta').onclick = () => {
  closeDemo()
  $('dropZone').scrollIntoView({ block: 'center', behavior: 'smooth' })
  setTimeout(() => $('pick').focus(), 400)
}

/* ------------------------------------------------------------------ logger --- */
const logBuf = []

function log(msg) {
  const line = `${new Date().toISOString().slice(11, 23)}  ${msg}`
  logBuf.push(line)
  if (logBuf.length > 300) logBuf.shift()
  $('log').textContent = logBuf.join('\n')
  console.info('[speechenhance]', msg)
}

window.addEventListener('error', (e) => log(`ERROR ${e.message} at ${e.filename}:${e.lineno}`))
window.addEventListener('unhandledrejection', (e) => log(`REJECTION ${e.reason?.message ?? e.reason}`))

$('copyLog').onclick = async () => {
  try {
    await navigator.clipboard.writeText(logBuf.join('\n'))
    $('copyLog').textContent = 'Copied'
    setTimeout(() => { $('copyLog').textContent = 'Copy log' }, 1200)
  } catch (err) {
    log(`clipboard failed: ${err.message}`)
  }
}
$('clearLog').onclick = () => { logBuf.length = 0; $('log').textContent = '' }

log(`page ${location.pathname}${location.search}`)
log(`browser ${navigator.userAgent.slice(0, 90)}`)
log(`secure context: ${isSecureContext}, online: ${navigator.onLine}`)

/* ------------------------------------------------------------ status pill --- */
function setStatus(state, text) {
  const el = $('status')
  el.classList.remove('ready', 'loading', 'error', 'cloud')
  if (['ready', 'loading', 'error', 'cloud'].includes(state)) el.classList.add(state)
  $('statusText').textContent = text
}

/* --------------------------------------------------- load animation (once) --- */
function mulberry32(seed) {
  return function () {
    seed |= 0
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function envelope(n) {
  const r = mulberry32(7)
  const out = new Array(n).fill(0)
  let i = 0
  while (i < n) {
    const burst = 10 + Math.floor(r() * 26)
    const gap = 3 + Math.floor(r() * 9)
    for (let k = 0; k < burst && i < n; k++, i++) out[i] = Math.sin((Math.PI * k) / burst) * (0.55 + 0.45 * r())
    i += gap
  }
  return out
}

function drawViz() {
  const n = 240
  const step = 720 / (n - 1)
  const env = envelope(n)
  const r = mulberry32(21)
  const noisy = []
  const clean = []
  for (let i = 0; i < n; i++) {
    const x = i * step
    const grit = 0.52 * Math.sin(i * 1.9) + 0.48 * (r() * 2 - 1)
    noisy.push([x, 64 - env[i] * grit * 34])
    clean.push([x, 172 - env[i] * Math.sin(i * 0.62) * 30])
  }
  const toPath = (pts) => pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`).join(' ')
  $('noisyPath').setAttribute('d', toPath(noisy))
  $('cleanGhost').setAttribute('d', toPath(clean))
  $('cleanPath').setAttribute('d', toPath(clean))
}
drawViz()

/* ------------------------------------------------------------------ model --- */
let modelReady = false
let modelPromise = null
let allowUi = false // nomodel=1: UI usable before the model is fetched

let recording = false
let busy = false
let recCtx = null
let recNode = null
let recMic = null
let recChunks = []
let recSamples = 0
let recRaf = 0

/* ------------------------------------------------- estimated progress model --- */
let estTimer = null
let estFrom = 0
let estTo = 0
let estStart = 0
let estSeconds = 1
let currentDuration = 0
let bytesStart = 0

function setBar(pct, seconds) {
  const bar = $('bar')
  if (seconds) bar.style.transition = `transform ${seconds}s linear`
  else bar.style.transition = 'transform .25s ease'
  bar.style.transform = `scaleX(${Math.max(0, Math.min(100, pct)) / 100})`
  $('vizPct').textContent = `${Math.round(pct)}%`
}
function stopEstimate() {
  if (estTimer) clearInterval(estTimer)
  estTimer = null
  setWarm(false)
}

function setWarm(on) {
  const el = $('warmSpin')
  if (el) el.hidden = !on
}
function startEstimate(label, from, to, seconds) {
  stopEstimate()
  $('track').classList.remove('loading', 'busy')
  estFrom = from; estTo = to; estSeconds = Math.max(0.3, seconds)
  estStart = performance.now()
  // Let CSS drive the fill to the target over the estimated duration. It keeps
  // moving on the compositor even while WASM blocks the main thread.
  setBar(to, estSeconds)
  estTimer = setInterval(() => {
    const p = Math.min(1, (performance.now() - estStart) / (estSeconds * 1000))
    $('vizDetail').textContent = `${label} - about ${Math.max(0, Math.ceil(estSeconds * (1 - p)))}s left`
  }, 250)
}

function planFor(label) {
  if (label.startsWith('Preparing')) return { from: 35, to: 48, sec: label.includes('CPU') ? 5 : 2 }
  if (label.startsWith('Runtime loaded')) return { from: 48, to: 50, sec: 1 }
  if (label.startsWith('Session created')) return { from: 50, to: 55, sec: 1 }
  if (label.startsWith('Warming up')) return { slide: true }
  if (label.startsWith('Probe passed')) return { from: 78, to: 80, sec: 1 }
  if (label.startsWith('Enhancing speech')) {
    const rtf = backend === 'wasm' ? 3 : 0.6
    return { from: 80, to: 99, sec: Math.max(2, currentDuration * rtf) }
  }
  return null
}
function startSliding(label) {
  stopEstimate()
  setWarm(true)
  $('track').classList.remove('loading', 'busy')
  $('track').classList.add('loading') // indeterminate slide, we cannot see inside ORT
  const start = performance.now()
  estTimer = setInterval(() => {
    const s = Math.floor((performance.now() - start) / 1000)
    const mins = s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`
    const friendly = label.startsWith('Warming up')
      ? 'Getting the engine ready. The first run takes a moment on slower devices, later runs are much faster.'
      : `${label}. Still working, this can take a moment on slower devices.`
    $('vizDetail').textContent = `${friendly} ${mins} elapsed.`
  }, 250)
}

function onPhase(t) {
  $('vizPhase').textContent = t
  log(`phase: ${t}`)
  const plan = planFor(t)
  if (plan?.slide) startSliding(t)
  else if (plan) startEstimate(t, plan.from, plan.to, plan.sec)
  else { stopEstimate(); $('track').classList.add('loading') }
}

function progress(done, total, unit) {
  stopEstimate()
  $('track').classList.remove('loading', 'busy')
  const ratio = total > 0 ? Math.min(1, done / total) : 0
  const now = performance.now()
  if (unit === 'bytes') {
    if (!bytesStart) bytesStart = now
    setBar(5 + 30 * ratio)
    const rate = done / Math.max(0.1, (now - bytesStart) / 1000)
    const left = rate > 0 ? Math.ceil((total - done) / rate) : 0
    $('vizDetail').textContent = `${(done / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB - about ${Math.max(0, left)}s left`
  } else {
    setBar(80 + 19 * ratio)
    const rtf = backend === 'wasm' ? 3 : 0.6
    const totalSec = Math.max(2, total / RATE * rtf)
    const left = Math.max(0, Math.ceil(totalSec * (1 - ratio)))
    $('vizDetail').textContent = `${(done / RATE).toFixed(1)} / ${(total / RATE).toFixed(1)} s of audio - about ${left}s left`
  }
}

function ensureModel() {
  if (modelReady) return Promise.resolve()
  if (modelPromise) return modelPromise
  setStatus('loading', 'LOADING MODEL')
  $('track').classList.add('loading')
  bytesStart = 0
  log('loading model (offline)')
  modelPromise = prepareEnhance({
    ortUrl: CONFIG.ortUrl ?? undefined,
    wasmOrtUrl: CONFIG.wasmOrtUrl ?? undefined,
    assetBase: CONFIG.assetBase ?? undefined,
    backend: forcedBackend ?? backend,
    onPhase,
    onProgress: (done, total) => progress(done, total, 'bytes'),
  }).then(() => {
    modelReady = true
    stopEstimate()
    $('track').classList.remove('loading')
    // Never overwrite the cloud UI when the user switched modes while loading.
    if (procMode === 'offline') {
      setStatus('ready', backend === 'webgpu' ? 'MODEL READY · WEBGPU' : 'MODEL READY · CPU')
      $('viz').classList.add('hidden')
      $('vizPhase').textContent = 'Ready'
      setBar(100)
      $('vizDetail').textContent = backend === 'webgpu'
        ? 'Model cached on this device. Nothing is uploaded.'
        : 'CPU backend: works everywhere, but much slower than WebGPU.'
    }
    log(`model ready, backend=${getActiveBackend() ?? backend}`)
    enableButtons()
  }).catch((err) => {
    $('track').classList.remove('loading')
    diagFail('The model failed to load on this device.', err.message)
    if (procMode === 'offline') setStatus('error', 'MODEL ERROR')
    log(`model error: ${err.message}`)
    modelPromise = null
    throw err
  })
  return modelPromise
}

/* ------------------------------------------------------------- capability --- */
const offlineCapable = await enhanceSupported()
const backend = offlineCapable ? await preferredBackend() : 'wasm'
let procMode = 'offline'
let engine = new URLSearchParams(location.search).get('engine') === 'fast' ? 'fast' : 'full'
let fastReady = false
let cloudToken = sessionStorage.getItem('se_cloud_token') || ''
let forcedBackend = null

const ok = (v) => v ? 'yes' : 'NO'
const preflight = {
  secure: !!isSecureContext,
  wasm: typeof WebAssembly !== 'undefined',
  simd: hasWasmSimd(),
  gpuApi: typeof navigator !== 'undefined' && !!navigator.gpu,
  adapter: false,
}
if (preflight.gpuApi) {
  try { preflight.adapter = !!(await navigator.gpu.requestAdapter()) } catch { /* none */ }
}
log(`preflight secure=${ok(preflight.secure)} wasm=${ok(preflight.wasm)} simd=${ok(preflight.simd)} gpuApi=${ok(preflight.gpuApi)} adapter=${ok(preflight.adapter)}`)
if (preflight.adapter) {
  try {
    const a = await navigator.gpu.requestAdapter()
    const i = a?.info ?? {}
    log(`webgpu adapter: ${i.vendor ?? '?'} ${i.architecture ?? ''} ${i.description ?? ''}`.trim())
  } catch { /* already logged */ }
}
if (preflight.gpuApi && !preflight.adapter) log('webgpu: navigator.gpu exists but no adapter (blocklisted, headless, or no GPU)')

// Static hosts (for example a Hugging Face Space) have no enhance API, so do
// not offer a cloud toggle that could never work.
let apiAvailable = false
try {
  const probe = await fetch('/api/health', { cache: 'no-store' })
  apiAvailable = probe.ok
} catch { apiAvailable = false }
if (!apiAvailable) {
  $('cloudToggle').hidden = true
  log('no /api/health here, cloud toggle hidden')
}
if (!preflight.simd) log('wasm: no SIMD support, ORT 1.23.2 cannot run on this CPU')

function diagFail(reason, detail) {
  $('offlineFail').classList.remove('hidden')
  $('failReason').textContent = `${reason}${detail ? ` ${detail}` : ''}`
  $('diag').open = true
  $('vizPhase').textContent = 'Offline unavailable'
  $('vizDetail').textContent = reason
  log(`OFFLINE FAILED: ${reason}${detail ? ` | ${detail}` : ''}`)
}
function clearFail() { $('offlineFail').classList.add('hidden') }

$('retryOffline').onclick = () => {
  clearFail()
  modelReady = false
  modelPromise = null
  setProcMode('offline', true)
  ensureModel().catch(() => {})
}
$('failCloud').onclick = () => { clearFail(); setProcMode('cloud') }
$('forceCpu').onclick = () => {
  clearFail()
  forcedBackend = 'wasm'
  modelReady = false
  modelPromise = null
  log('retrying offline with forced CPU backend')
  setProcMode('offline', true)
  ensureModel().catch(() => {})
}

// A tab restored from the back/forward cache keeps a dead GPU device.
window.addEventListener('pageshow', (e) => {
  if (!e.persisted) return
  log('restored from back/forward cache, re-initialising the model')
  modelReady = false
  modelPromise = null
  if (procMode === 'offline') ensureModel().catch(() => {})
})

function enableButtons() {
  const ready = procMode === 'cloud' ? !!cloudToken : (offlineCapable && (modelReady || fastReady || allowUi))
  const canUse = ready && !busy && !recording
  $('pick').disabled = !canUse
  $('sample').disabled = !canUse
  $('start').disabled = !canUse
  const cancel = $('fileCancel')
  if (cancel) cancel.disabled = busy
  const zone = $('dropZone')
  if (zone) zone.classList.toggle('disabled', !canUse)
}

/** Should the drop zone currently accept anything? */
function canAccept() {
  return !$('pick').disabled && !busy && !recording
}

function showCloudGate(show, message) {
  $('cloudGate').classList.toggle('hidden', !show)
  document.querySelector('.panel').classList.toggle('locked', !!show)
  if (message) $('gateErr').textContent = message
  enableButtons()
}

function setProcMode(next, quiet = false) {
  procMode = next
  // Every switch starts clean: no stale password, no stale error.
  $('cloudPass').value = ''
  $('gateErr').textContent = ''
  $('modeOffline').setAttribute('aria-pressed', String(next === 'offline'))
  $('modeCloud').setAttribute('aria-pressed', String(next === 'cloud'))
  $('cloudToggle').setAttribute('aria-pressed', String(next === 'cloud'))
  log(`mode -> ${next}`)
  if (next === 'cloud') {
    if (player.playing) pause()
    stopEstimate()
    setStatus('cloud', 'CLOUD MODE')
    $('track').classList.remove('loading')
    $('viz').classList.add('hidden')
    $('track').classList.remove('busy')
    $('bar').style.width = '0%'
    $('vizPct').textContent = ''
    $('vizPhase').textContent = cloudToken ? 'Cloud mode' : 'Cloud locked'
    $('vizDetail').textContent = cloudToken
      ? 'Files are sent to our server for enhancement. No model download needed.'
      : 'Enter the access password, or self-host the repo instead.'
    showCloudGate(!cloudToken)
  } else {
    clearFail()
    showCloudGate(false)
    $('vizPhase').textContent = modelReady ? 'Ready' : 'Loading model…'
    $('vizDetail').textContent = modelReady
      ? (backend === 'webgpu' ? 'Model cached on this device. Nothing is uploaded.' : 'CPU backend: works everywhere, but much slower than WebGPU.')
      : 'Downloading the speech restoration model once, then it is cached'
    if (modelReady) setStatus('ready', backend === 'webgpu' ? 'MODEL READY · WEBGPU' : 'MODEL READY · CPU')
    else { setStatus('loading', 'LOADING MODEL'); if (!quiet) ensureModel().catch(() => {}) }
  }
  enableButtons()
}

$('modeOffline').onclick = () => setProcMode('offline')
$('modeCloud').onclick = () => setProcMode('cloud')
$('cloudToggle').onclick = () => setProcMode(procMode === 'cloud' ? 'offline' : 'cloud')
$('cloudCancel').onclick = () => setProcMode('offline')

const fastBackend = () => new URLSearchParams(location.search).get('fastwasm') === '1' ? 'wasm' : undefined

function setEngine(next) {
  engine = next
  $('engineFull').setAttribute('aria-pressed', String(next === 'full'))
  $('engineFast').setAttribute('aria-pressed', String(next === 'fast'))
  resultCache.clear()
  log(`engine -> ${next}`)
  if (procMode !== 'offline') return
  if (next === 'fast') {
    $('vizPhase').textContent = 'Loading fast engine'
    $('vizDetail').textContent = 'ModVC plus NovaSR, about 27 MB. Fast denoise and bandwidth, no dereverb.'
    prepareFast({ backend: fastBackend(), ortUrl: CONFIG.ortUrl ?? undefined, wasmOrtUrl: CONFIG.wasmOrtUrl ?? undefined })
      .then(() => {
        fastReady = true
        enableButtons()
        $('vizPhase').textContent = 'Fast engine ready'
        $('vizDetail').textContent = 'Nothing is uploaded. Denoise and bandwidth run on this device.'
        setStatus('ready', 'FAST ENGINE READY')
      })
      .catch((err) => log(`fast engine load failed: ${err.message}`))
  } else if (modelReady) {
    $('vizPhase').textContent = 'Ready'
    $('vizDetail').textContent = backend === 'webgpu'
      ? 'Model cached on this device. Nothing is uploaded.'
      : 'CPU backend: works everywhere, but much slower than WebGPU.'
    setStatus('ready', backend === 'webgpu' ? 'MODEL READY · WEBGPU' : 'MODEL READY · CPU')
  }
}
$('engineFull').onclick = () => setEngine('full')
$('engineFast').onclick = () => setEngine('fast')
$('engineFull').setAttribute('aria-pressed', String(engine === 'full'))
$('engineFast').setAttribute('aria-pressed', String(engine === 'fast'))

$('cloudForm').onsubmit = async (e) => {
  e.preventDefault()
  $('gateErr').textContent = ''
  try {
    const res = await fetch('/api/auth', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: $('cloudPass').value }),
    })
    if (!res.ok) throw new Error('Wrong password')
    const data = await res.json()
    cloudToken = data.token
    sessionStorage.setItem('se_cloud_token', cloudToken)
    $('cloudPass').value = ''
    log('cloud access granted')
    showCloudGate(false)
    $('vizPhase').textContent = 'Cloud mode'
    $('vizDetail').textContent = 'Files are sent to our server for enhancement. No model download needed.'
  } catch (err) {
    $('gateErr').textContent = err.message
    log(`cloud unlock failed: ${err.message}`)
  }
}

if (!offlineCapable) {
  const why = !preflight.secure
    ? 'Not a secure context. Open this page over https or localhost.'
    : (!preflight.adapter && !preflight.simd)
      ? 'No WebGPU adapter and no WASM SIMD. This device cannot run the model locally.'
      : 'Offline capability check failed.'
  diagFail(why)
  log('no offline backend available, switching to cloud mode')
  setProcMode('cloud', true)
  $('vizPhase').textContent = 'Cloud mode'
  $('vizDetail').textContent = 'Offline is unavailable here, so cloud mode is active.'
} else if (new URLSearchParams(location.search).get('nomodel') === '1') {
  // Screenshots and embeds: skip the 223 MB preload, load lazily on first use.
  log('nomodel=1, skipping background model download')
  allowUi = true
  $('viz').classList.add('hidden')
  $('track').classList.remove('loading')
  $('vizPhase').textContent = 'Ready when you are'
  $('vizDetail').textContent = 'The model loads on first use.'
} else if (engine === 'fast') {
  prepareFast({ backend: fastBackend(), ortUrl: CONFIG.ortUrl ?? undefined, wasmOrtUrl: CONFIG.wasmOrtUrl ?? undefined })
    .then(() => {
      fastReady = true
      enableButtons()
      $('vizPhase').textContent = 'Fast engine ready'
      $('vizDetail').textContent = 'ModVC plus NovaSR, cached on this device. Nothing is uploaded.'
      setStatus('ready', 'FAST ENGINE READY')
    })
    .catch((err) => log(`fast engine load failed: ${err.message}`))
} else {
  ensureModel().catch(() => {})
}
enableButtons()

/* --------------------------------------------------- waveform + A/B player --- */
const player = {
  ctx: null,
  src: null,
  buffers: { normal: null, enhanced: null },
  peaks: { normal: null, enhanced: null },
  mode: 'enhanced',
  offset: 0,
  startAt: 0,
  playing: false,
  raf: 0,
  duration: 0,
}

function audioCtx() {
  if (!player.ctx) player.ctx = new AudioContext({ sampleRate: RATE })
  if (player.ctx.state === 'suspended') player.ctx.resume()
  return player.ctx
}

function peaksOf(samples, buckets = 700) {
  const out = new Float32Array(buckets)
  const per = Math.max(1, Math.floor(samples.length / buckets))
  for (let b = 0; b < buckets; b++) {
    let p = 0
    const start = b * per
    const end = Math.min(samples.length, start + per)
    for (let i = start; i < end; i++) {
      const a = Math.abs(samples[i])
      if (a > p) p = a
    }
    out[b] = p
  }
  return out
}

function position() {
  if (!player.playing) return player.offset
  return Math.min(player.duration, player.offset + (audioCtx().currentTime - player.startAt))
}

const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

function updateTime() {
  $('time').textContent = `${fmt(position())} / ${fmt(player.duration)}`
}

function draw() {
  const c = $('wave')
  const dpr = window.devicePixelRatio || 1
  const w = c.clientWidth || 600
  const h = 120
  if (c.width !== Math.round(w * dpr)) {
    c.width = Math.round(w * dpr)
    c.height = Math.round(h * dpr)
  }
  const g = c.getContext('2d')
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.clearRect(0, 0, w, h)
  const peaks = player.peaks[player.mode]
  if (!peaks) return
  const n = peaks.length
  const mid = h / 2
  const prog = player.duration ? Math.min(1, position() / player.duration) : 0
  const bw = Math.max(1, (w / n) * 0.72)
  for (let i = 0; i < n; i++) {
    const x = (i + 0.5) * (w / n)
    const amp = Math.max(0.8, peaks[i] * (h * 0.45))
    g.fillStyle = i / n <= prog ? '#000' : '#cfcfcf'
    g.fillRect(x - bw / 2, mid - amp, bw, amp * 2)
  }
  g.fillStyle = '#000'
  g.fillRect(prog * w, 0, 1.5, h)
  updateTime()
}

function stopSource() {
  if (player.src) {
    try { player.src.onended = null; player.src.stop() } catch { /* already stopped */ }
    try { player.src.disconnect() } catch { /* noop */ }
    player.src = null
  }
}

function start() {
  const buf = player.buffers[player.mode]
  if (!buf) return
  const ctx = audioCtx()
  if (player.offset >= player.duration - 0.01) player.offset = 0
  stopSource()
  const src = ctx.createBufferSource()
  src.buffer = buf
  src.connect(ctx.destination)
  src.start(0, player.offset)
  player.src = src
  player.startAt = ctx.currentTime
  player.playing = true
  $('playIcon').innerHTML = '<path d="M6 5h4v14H6zM14 5h4v14h-4z"></path>'
  $('playBtn').setAttribute('aria-label', 'Pause')
  tick()
}

function tick() {
  if (!player.playing) return
  if (position() >= player.duration) { pause(true); return }
  draw()
  player.raf = requestAnimationFrame(tick)
}

function pause(atEnd = false) {
  const pos = atEnd ? 0 : position()
  stopSource()
  player.playing = false
  cancelAnimationFrame(player.raf)
  player.offset = Math.min(pos, player.duration)
  $('playIcon').innerHTML = '<path d="M8 5v14l11-7z"></path>'
  $('playBtn').setAttribute('aria-label', 'Play')
  draw()
}

function seek(t) {
  const wasPlaying = player.playing
  if (wasPlaying) { stopSource(); player.playing = false; cancelAnimationFrame(player.raf) }
  player.offset = Math.max(0, Math.min(player.duration - 0.01, t))
  draw()
  if (wasPlaying) start()
}

function setMode(mode) {
  if (player.mode === mode) return
  const wasPlaying = player.playing
  const pos = position()
  if (wasPlaying) { stopSource(); player.playing = false; cancelAnimationFrame(player.raf) }
  player.mode = mode
  player.offset = Math.min(pos, Math.max(0, player.duration - 0.01))
  $('enhToggle').setAttribute('aria-checked', String(mode === 'enhanced'))
  draw()
  if (wasPlaying) start()
}

function normalizeForPlayback(samples, target = 0.9) {
  const peak = peakOf(samples)
  if (!(peak > 1e-6)) return samples
  const gain = target / peak
  if (gain > 0.98 && gain < 1.02) return samples
  const out = new Float32Array(samples.length)
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i] * gain
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v
  }
  return out
}

/** p90 frame loudness: robust target that ignores silence between words. */
function frameP90(samples, frame = 2048) {
  const vals = []
  for (let i = 0; i + frame <= samples.length; i += frame) {
    let s = 0
    for (let j = i; j < i + frame; j++) s += samples[j] * samples[j]
    vals.push(Math.sqrt(s / frame))
  }
  if (!vals.length) return peakOf(samples) || 1e-9
  vals.sort((a, b) => a - b)
  return vals[Math.floor(vals.length * 0.9)] || 1e-9
}

/** Match the restored take to the input's speech loudness, then soft-limit. */
function loudnessMatch(reference, samples) {
  const target = frameP90(reference)
  const current = frameP90(samples)
  const gain = Math.max(0.2, Math.min(8, target / (current || 1e-9)))
  const out = new Float32Array(samples.length)
  for (let i = 0; i < samples.length; i++) {
    let v = samples[i] * gain
    const a = Math.abs(v)
    if (a > 0.85) v = Math.sign(v) * (0.85 + 0.13 * Math.tanh((a - 0.85) / 0.13))
    out[i] = v
  }
  log(`loudness: gain ${(20 * Math.log10(gain)).toFixed(1)} dB`)
  return out
}

/* ------------------------------------------------------------- fine-tune --- */
const ftState = { brightness: 100, pause: 100, smooth: 0, music: 0, noise: 0 }
let ftTimer = 0

function processFineTune(raw, beforeRef) {
  const out = new Float32Array(raw)
  const b01 = ftState.brightness / 100
  const p01 = ftState.pause / 100
  const s01 = ftState.smooth / 100
  // Brightness: one-pole lowpass, 100% ~ 16 kHz (near-transparent), 0% ~ 1.8 kHz
  if (b01 < 0.999) {
    const fc = 1800 * Math.pow(16000 / 1800, b01)
    const a = 1 - Math.exp((-2 * Math.PI * fc) / RATE)
    let y = 0
    for (let i = 0; i < out.length; i++) { y += a * (out[i] - y); out[i] = y }
  }
  // Smooth level: gentle compressor (envelope follower, threshold 0.25)
  if (s01 > 0.001) {
    const ratio = 1 + s01 * 3
    const atk = Math.exp(-1 / (0.005 * RATE))
    const rel = Math.exp(-1 / (0.12 * RATE))
    let env = 0
    for (let i = 0; i < out.length; i++) {
      const v = Math.abs(out[i])
      env = v > env ? atk * env + (1 - atk) * v : rel * env + (1 - rel) * v
      const g = env > 0.25 ? Math.pow(0.25 / env, 1 - 1 / ratio) : 1
      out[i] *= g
    }
  }
  // Pause cleanup: amount 100 = deep-clean as enhanced; lower = blend the
  // original bed back into pauses only (mask where enhanced is quiet).
  if (p01 < 0.999 && beforeRef) {
    const bedGain = (1 - p01) * 0.4
    let env = 0
    const rel = Math.exp(-1 / (0.05 * RATE))
    for (let i = 0; i < out.length; i++) {
      const v = Math.abs(out[i])
      env = rel * env + (1 - rel) * v
      const pauseMask = Math.max(0, Math.min(1, (0.09 - env) / 0.07))
      const b = i < beforeRef.length ? beforeRef[i] : 0
      out[i] += b * bedGain * pauseMask
    }
  }
  // Music bed: approximate a separate music stem by blending the
  // residual (before - enhanced) back wherever speech is NOT dominant.
  const m01 = ftState.music / 100
  if (m01 > 0.001 && beforeRef) {
    const mg = m01 * 0.5
    let env = 0
    const rel = Math.exp(-1 / (0.05 * RATE))
    for (let i = 0; i < out.length; i++) {
      const v = Math.abs(raw[i])
      env = rel * env + (1 - rel) * v
      const speechMask = Math.max(0, Math.min(1, (env - 0.03) / 0.1))
      const resid = (i < beforeRef.length ? beforeRef[i] : 0) - raw[i]
      out[i] += resid * mg * (1 - speechMask)
    }
  }
  // White noise: blend back only the high-frequency residual (hiss/air)
  // outside speech, like a separate noise stem level.
  const n01 = ftState.noise / 100
  if (n01 > 0.001 && beforeRef) {
    const ng = n01 * 0.6
    const aLp = 1 - Math.exp((-2 * Math.PI * 6000) / RATE)
    let env = 0
    let lp = 0
    const rel = Math.exp(-1 / (0.05 * RATE))
    for (let i = 0; i < out.length; i++) {
      const resid = (i < beforeRef.length ? beforeRef[i] : 0) - raw[i]
      lp += aLp * (resid - lp)
      const v = Math.abs(raw[i])
      env = rel * env + (1 - rel) * v
      const speechMask = Math.max(0, Math.min(1, (env - 0.03) / 0.1))
      out[i] += (resid - lp) * ng * (1 - speechMask)
    }
  }
  let peak = 0
  for (let i = 0; i < out.length; i++) peak = Math.max(peak, Math.abs(out[i]))
  if (peak > 0.98) { const g = 0.95 / peak; for (let i = 0; i < out.length; i++) out[i] *= g }
  return out
}

function applyFineTune() {
  if (!player.rawEnhanced) return
  pause()
  const ctx = audioCtx()
  const processed = processFineTune(player.rawEnhanced, player.rawNormal)
  const b = ctx.createBuffer(1, processed.length, RATE)
  b.copyToChannel(processed, 0)
  player.buffers.enhanced = b
  player.peaks.enhanced = peaksOf(processed)
  const link = $('dlLink')
  const old = link.href
  if (old && old.startsWith('blob:')) URL.revokeObjectURL(old)
  link.href = URL.createObjectURL(new Blob([encodeWav(processed, RATE)], { type: 'audio/wav' }))
  if (player.mode === 'enhanced') draw()
}

function ftSyncLabels() {
  $('ftBrightVal').textContent = `${ftState.brightness}%`
  $('ftPauseVal').textContent = `${ftState.pause}%`
  $('ftSmoothVal').textContent = `${ftState.smooth}%`
  const mv = $('ftMusicVal'); if (mv) mv.textContent = `${ftState.music}%`
  const nv = $('ftNoiseVal'); if (nv) nv.textContent = `${ftState.noise}%`
}

function ftSet(bright, pauseAmt, smooth, music = 0, noise = 0) {
  ftState.brightness = bright; ftState.pause = pauseAmt; ftState.smooth = smooth; ftState.music = music; ftState.noise = noise
  $('ftBright').value = String(bright); $('ftPause').value = String(pauseAmt); $('ftSmooth').value = String(smooth)
  const me = $('ftMusic'); if (me) me.value = String(music)
  const ne = $('ftNoise'); if (ne) ne.value = String(noise)
  ftSyncLabels()
  clearTimeout(ftTimer); ftTimer = setTimeout(applyFineTune, 120)
}

for (const [id, key] of [['ftBright', 'brightness'], ['ftPause', 'pause'], ['ftSmooth', 'smooth'], ['ftMusic', 'music'], ['ftNoise', 'noise']]) {
  const el = $(id)
  if (el) el.addEventListener('input', () => {
    ftState[key] = Number(el.value); ftSyncLabels()
    clearTimeout(ftTimer); ftTimer = setTimeout(applyFineTune, 120)
  })
}
for (const btn of document.querySelectorAll('[data-preset]')) {
  btn.addEventListener('click', () => {
    if (btn.dataset.preset === 'gentle') ftSet(35, 30, 60, 0, 0)
    else if (btn.dataset.preset === 'balanced') ftSet(85, 30, 60, 20, 10)
    else if (btn.dataset.preset === 'sparkle') ftSet(100, 100, 15, 0, 0)
    else ftSet(100, 100, 0, 0, 0)
  })
}
ftSyncLabels()

function setResult(beforeSamples, afterSamples, filename) {
  const ctx = audioCtx()
  const before = normalizeForPlayback(beforeSamples)
  const after = loudnessMatch(before, afterSamples)
  player.rawNormal = before
  player.rawEnhanced = after
  ftSet(100, 100, 0)

  const mk = (samples) => {
    const b = ctx.createBuffer(1, samples.length, RATE)
    b.copyToChannel(samples, 0)
    return b
  }
  player.buffers.normal = mk(before)
  player.buffers.enhanced = mk(after)
  player.peaks.normal = peaksOf(before)
  player.peaks.enhanced = peaksOf(after)
  player.duration = after.length / RATE
  player.offset = 0
  player.playing = false
  player.mode = 'enhanced'
  $('enhToggle').setAttribute('aria-checked', 'true')

  const link = $('dlLink')
  link.href = URL.createObjectURL(new Blob([encodeWav(after, RATE)], { type: 'audio/wav' }))
  link.setAttribute('download', filename)
  link.title = `Download ${filename}`
  $('dlMeta').textContent = `${filename} · ${player.duration.toFixed(2)} s · 48 kHz mono WAV`

  $('players').classList.remove('hidden')
  draw()
  updateTime()
}

$('playBtn').onclick = () => (player.playing ? pause() : start())
$('enhToggle').onclick = () => setMode(player.mode === 'enhanced' ? 'normal' : 'enhanced')
$('wave').onclick = (e) => {
  const r = e.currentTarget.getBoundingClientRect()
  seek(((e.clientX - r.left) / r.width) * player.duration)
}
window.addEventListener('resize', () => draw())

/* ------------------------------------------------------------------ cloud --- */
async function enhanceInCloud(x) {
  stopEstimate()
  $('track').classList.add('busy')
  $('bar').style.width = ''
  $('vizPhase').textContent = 'Enhancing in the cloud'
  const t0 = performance.now()
  const updateCloudProgress = () => {
    const s = ((performance.now() - t0) / 1000).toFixed(0)
    $('vizPct').textContent = `${s}s`
    $('vizDetail').textContent = `Uploading and enhancing on the server, ${s}s elapsed. No model download.`
  }
  updateCloudProgress()
  const timer = setInterval(updateCloudProgress, 250)
  try {
    const bytes = encodeWav(x, RATE)
    log(`cloud: uploading ${(bytes.byteLength / 1048576).toFixed(2)} MB`)
    const res = await fetch('/api/enhance', {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav', 'Authorization': `Bearer ${cloudToken}` },
      body: bytes,
    })
    if (res.status === 401) {
      cloudToken = ''
      sessionStorage.removeItem('se_cloud_token')
      showCloudGate(true, 'Cloud access expired. Enter the password again.')
      throw new Error('Cloud access required')
    }
    if (!res.ok) {
      const text = await res.text().catch(() => '')
      throw new Error(`Cloud enhance failed (${res.status}). ${text.slice(0, 160)}`)
    }
    const out = await res.arrayBuffer()
    const ms = Math.round(performance.now() - t0)
    log(`cloud: got ${(out.byteLength / 1024).toFixed(0)} kB in ${ms} ms`)
    const decoded = decodeWav(out)
    return decoded.audio
  } finally {
    clearInterval(timer)
    $('track').classList.remove('busy')
  }
}

/* --------------------------------------------------------------- enhancing --- */
/** Detect a GPU that "succeeded" but produced silence or unrelated noise.
 *  VoiceFixer regenerates phase, so sample correlation is meaningless (it is
 *  often negative on good output). Compare the energy envelope instead. */
function rms(a) {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * a[i]
  return Math.sqrt(s / Math.max(1, a.length))
}
function envelopeOf(a, buckets = 200) {
  const per = Math.max(1, Math.floor(a.length / buckets))
  const out = []
  for (let i = 0; i < a.length; i += per) {
    let s = 0
    const end = Math.min(a.length, i + per)
    for (let j = i; j < end; j++) s += a[j] * a[j]
    out.push(Math.sqrt(s / (end - i)))
  }
  return out
}
function corrOf(a, b) {
  const n = Math.min(a.length, b.length)
  let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0
  for (let i = 0; i < n; i++) {
    sa += a[i]; sb += b[i]; saa += a[i] * a[i]; sbb += b[i] * b[i]; sab += a[i] * b[i]
  }
  const den = Math.sqrt(Math.max(1e-12, (n * saa - sa * sa) * (n * sbb - sb * sb)))
  return (n * sab - sa * sb) / den
}
function qualityOk(x, y) {
  if (y.length < x.length * 0.5) return false
  const ip = peakOf(x)
  const op = peakOf(y)
  if (op < 1e-4 || op < ip * 0.02) return false
  const ec = corrOf(envelopeOf(x), envelopeOf(y))
  const ratio = rms(y) / (rms(x) + 1e-9)
  log(`quality: outPeak=${op.toFixed(3)} envCorr=${ec.toFixed(3)} rmsRatio=${ratio.toFixed(2)}`)
  return ec > 0.35 && ratio > 0.03 && ratio < 30
}

async function runLocal(x, choice) {
  forcedBackend = choice
  modelReady = false
  modelPromise = null
  await releaseEnhance()
  await ensureModel()

  $('vizPhase').textContent = `Enhancing speech (${choice})`
  const enhancer = await createEnhancer({
    peak: peakOf(x),
    ortUrl: CONFIG.ortUrl ?? undefined,
    wasmOrtUrl: CONFIG.wasmOrtUrl ?? undefined,
    assetBase: CONFIG.assetBase ?? undefined,
    backend: choice,
  })
  const pieces = []
  const step = Math.round(0.25 * RATE)
  for (let i = 0; i < x.length; i += step) {
    const out = await enhancer.push(x.subarray(i, Math.min(i + step, x.length)))
    if (out.length) pieces.push(out)
    progress(Math.min(i + step, x.length), x.length, 'samples')
  }
  const tail = await enhancer.flush()
  if (tail.length) pieces.push(tail)
  const y = new Float32Array(pieces.reduce((n, p) => n + p.length, 0))
  let off = 0
  for (const p of pieces) { y.set(p, off); off += p.length }
  log(`local: ${x.length} samples in, ${y.length} out (${choice})`)
  return y
}

/* Content-keyed cache so repeated or already-seen audio returns instantly. */
const resultCache = new Map()

function hashSamples(x) {
  let h = 2166136261
  for (let i = 0; i < x.length; i += 499) {
    const v = Math.round(Math.max(-1, Math.min(1, x[i])) * 32767)
    h ^= v
    h = Math.imul(h, 16777619)
  }
  return `${x.length}:${(h >>> 0).toString(36)}`
}

function serveCached(key, x, label, filename) {
  const cached = resultCache.get(key)
  setResult(x, cached.slice(), filename)
  stopEstimate()
  $('progress').classList.add('done')
  $('vizPhase').textContent = 'Done'
  setBar(100)
  $('vizDetail').textContent = `${label} · ${(x.length / RATE).toFixed(2)} s · 48 kHz mono · cached (instant)`
  $('genTime').textContent = 'Generated instantly, this take was already processed.'
  log(`cache hit, skipped inference`)
}

async function runFast(x) {
  return enhanceFast(x, {
    backend: fastBackend(),
    ortUrl: CONFIG.ortUrl ?? undefined,
    wasmOrtUrl: CONFIG.wasmOrtUrl ?? undefined,
    onPhase: (p) => { $('vizPhase').textContent = p },
  })
}

async function enhanceBuffer(x, label, filename) {
  if (!x.length) throw new Error('Nothing to enhance, the input was empty.')
  if (peakOf(x) < 1e-3) throw new Error('That input is silent, so there is nothing to restore.')
  const startedAt = performance.now()

  const key = `${procMode}:${engine}:${forcedBackend ?? getActiveBackend() ?? backend}:${hashSamples(x)}`
  if (resultCache.has(key)) { serveCached(key, x, label, filename); return }

  let y = null
  let via = procMode
  if (procMode === 'cloud') {
    y = await enhanceInCloud(x)
  } else {
    const runs = []
    if (engine === 'fast') runs.push(['fast (ModVC + NovaSR)', () => runFast(x)])
    const first = forcedBackend ?? getActiveBackend() ?? backend
    const attempts = [first]
    if (!attempts.includes('wasm')) attempts.push('wasm')
    for (const choice of attempts) runs.push([choice, () => runLocal(x, choice)])
    for (const [name, run] of runs) {
      try {
        y = await run()
        if (!qualityOk(x, y)) throw new Error('output failed the quality check')
        via = name
        break
      } catch (err) {
        log(`local ${name} unusable: ${err.message}`)
        y = null
      }
    }
    if (!y) {
      y = await enhanceInCloud(x)
      via = 'cloud fallback'
      $('vizDetail').textContent = 'Local backends produced unusable audio, result came from the cloud.'
    }
  }

  if (y.length < RATE * 0.1) throw new Error(`Output was too short (${y.length} samples).`)
  if (peakOf(y) < 1e-3) throw new Error('The enhancement returned silence. Try another file.')

  if (resultCache.size > 24) resultCache.delete(resultCache.keys().next().value)
  resultCache.set(key, y.slice())

  setResult(x, y, filename)
  stopEstimate()
  $('progress').classList.add('done')
  $('vizPhase').textContent = 'Done'
  setBar(100)
  $('vizDetail').textContent = `${label} · ${(y.length / RATE).toFixed(2)} s · 48 kHz mono · ${via}`
  const took = (performance.now() - startedAt) / 1000
  $('genTime').textContent = `Generation time: ${took.toFixed(1)} s for ${(x.length / RATE).toFixed(1)} s of audio (${(x.length / RATE / Math.max(took, 0.01)).toFixed(1)}x realtime).`
}

/* ---------------------------------------------------------------- file mode --- */
async function to48k(bytes) {
  let audio, sr, channel = 0
  try {
    ({ audio, sampleRate: sr, channel } = decodeWav(bytes))
  } catch {
    const ctx = new AudioContext()
    const decoded = await ctx.decodeAudioData(bytes.slice(0))
    sr = decoded.sampleRate
    let best = 0
    let bestEnergy = -1
    for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
      const d = decoded.getChannelData(ch)
      let e = 0
      for (let i = 0; i < d.length; i += 16) e += d[i] * d[i]
      if (e > bestEnergy) { bestEnergy = e; best = ch }
    }
    audio = decoded.getChannelData(best)
    channel = best
    await ctx.close()
  }
  if (channel > 0) log(`using channel ${channel} (loudest)`)
  if (sr === RATE) return new Float32Array(audio)
  return resampleAt(new Float32Array(audio), sr, RATE, 0, Math.round((audio.length * RATE) / sr))
}

/* ---------------------------------------------------------------- file mode --- */
async function runFile(bytes, label) {
  if (busy) return
  busy = true
  $('players').classList.add('hidden')
  $('progress').classList.remove('done')
  $('genTime').textContent = ''
  enableButtons()
  try {
    log(`file: ${label} (${(bytes.byteLength / 1024).toFixed(0)} kB)`)
    $('vizPhase').textContent = 'Decoding audio'
    $('vizDetail').textContent = label
    const x = await to48k(bytes)
    currentDuration = x.length / RATE
    await enhanceBuffer(x, label, 'audio-enhanced.wav')
  } catch (err) {
    $('track').classList.remove('busy')
    $('vizPhase').textContent = 'Error'
    $('vizDetail').textContent = err.message
    log(`error: ${err.message}`)
  } finally {
    busy = false
    enableButtons()
  }
}

/* ------------------------------------------------- file drop / pick (1 file) --- */
const zone = $('dropZone')
const isAudio = (f) => f.type.startsWith('audio/') || /\.(wav|mp3|m4a|flac|ogg|aac|opus|aiff?)$/i.test(f.name)

async function acceptFile(f) {
  $('fileError').textContent = ''
  if (!f) return
  if (!canAccept()) {
    $('fileError').textContent = 'Busy - wait for the current run to finish.'
    return
  }
  if (!isAudio(f)) {
    $('fileError').textContent = 'That is not an audio file. Use WAV, MP3, M4A, FLAC or OGG.'
    return
  }
  showFileChip(f.name)
  await runFile(await f.arrayBuffer(), f.name)
}
function resetZone() { zone.classList.remove('hover') }

function showFileChip(name) {
  $('fileChipName').textContent = name
  $('fileChip').classList.remove('hidden')
  $('dropZone').classList.add('hidden')
  $('sample').classList.add('hidden')
}
function clearFileChip() {
  $('fileChip').classList.add('hidden')
  $('dropZone').classList.remove('hidden')
  $('sample').classList.remove('hidden')
  $('file').value = ''
  $('fileError').textContent = ''
}
$('fileCancel').onclick = () => {
  if (busy) return
  clearFileChip()
  $('players').classList.add('hidden')
  $('progress').classList.remove('done')
  setBar(0)
  $('genTime').textContent = ''
  $('vizPhase').textContent = 'Ready'
  $('vizDetail').textContent = 'Choose a file or drop it in the box.'
  enableButtons()
}

$('pick').onclick = (e) => { e.stopPropagation(); if (canAccept()) $('file').click() }
zone.onclick = () => { if (canAccept()) $('file').click() }
zone.onkeydown = (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (canAccept()) $('file').click() }
}
for (const ev of ['dragenter', 'dragover']) {
  zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add('hover') })
}
for (const ev of ['dragleave', 'dragend']) {
  zone.addEventListener(ev, (e) => { e.preventDefault(); resetZone() })
}
zone.addEventListener('drop', async (e) => {
  e.preventDefault()
  resetZone()
  if (!canAccept()) return
  const files = [...(e.dataTransfer?.files ?? [])]
  if (files.length === 0) return
  if (files.length > 1) {
    $('fileError').textContent = 'One file at a time. Drop a single audio file.'
    return
  }
  await acceptFile(files[0])
})
$('file').onchange = async (e) => {
  const files = [...(e.target.files ?? [])]
  e.target.value = ''
  if (files.length > 1) {
    $('fileError').textContent = 'One file at a time.'
    return
  }
  await acceptFile(files[0])
}
$('sample').onclick = async () => {
  $('fileError').textContent = ''
  $('vizPhase').textContent = 'Loading sample'
  try {
    const bytes = await fetchAsset('./assets/demo-before.wav')
    showFileChip('Sample voice note')
    await runFile(bytes.slice(0), 'Sample voice note')
  } catch (err) {
    $('vizDetail').textContent = err.message
    log(`sample load failed: ${err.message}`)
  }
}

/* -------------------------------------------------------------- record mode --- */
function workletURL() {
  const code = `
class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.buf = new Float32Array(0)
    this.port.onmessage = (e) => {
      if (e.data.type === 'reset') this.buf = new Float32Array(0)
    }
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0]
    if (input && input.length) {
      const block = ${Math.round(0.25 * RATE)}
      const next = new Float32Array(this.buf.length + input.length)
      next.set(this.buf); next.set(input, this.buf.length)
      this.buf = next
      while (this.buf.length >= block) {
        const piece = this.buf.slice(0, block)
        this.buf = this.buf.slice(block)
        this.port.postMessage({ type: 'capture', samples: piece })
      }
    }
    return true
  }
}
registerProcessor('vf-capture', Capture)
`
  return URL.createObjectURL(new Blob([code], { type: 'text/javascript' }))
}

const clock = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`

async function startRecording() {
  if (recording) return
  if (procMode === 'offline') await ensureModel()
  $('players').classList.add('hidden')
  try {
    $('vizPhase').textContent = 'Requesting microphone'
    $('vizDetail').textContent = 'Allow microphone access to record'
    recMic = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, sampleRate: RATE, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    })
    recCtx = new AudioContext({ sampleRate: RATE })
    if (recCtx.state === 'suspended') await recCtx.resume()
    await recCtx.audioWorklet.addModule(workletURL())

    const src = recCtx.createMediaStreamSource(recMic)
    recNode = new AudioWorkletNode(recCtx, 'vf-capture', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 })
    recNode.port.onmessage = (e) => {
      if (e.data.type !== 'capture' || !recording) return
      const chunk = new Float32Array(e.data.samples)
      recChunks.push(chunk)
      recSamples += chunk.length
    }
    const sink = recCtx.createGain()
    sink.gain.value = 0
    src.connect(recNode).connect(sink).connect(recCtx.destination)

    const analyser = recCtx.createAnalyser()
    analyser.fftSize = 1024
    src.connect(analyser)
    const data = new Float32Array(analyser.fftSize)

    recChunks = []
    recSamples = 0
    recording = true
    $('start').disabled = true
    $('stop').disabled = false
    $('recTime').classList.add('on')
    $('recTime').textContent = '00:00'
    $('vizPhase').textContent = 'Recording'
    $('vizDetail').textContent = 'Speak now, press Stop when you are done'
    $('bar').style.width = '0%'
    $('vizPct').textContent = 'REC'
    log('recording started')

    const loop = () => {
      if (!recording) return
      analyser.getFloatTimeDomainData(data)
      let peak = 0
      for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i]))
      $('level').style.width = `${Math.min(100, peak * 140).toFixed(0)}%`
      const secs = recSamples / RATE
      $('recTime').textContent = clock(secs)
      $('vizPct').textContent = clock(secs)
      if (secs >= MAX_RECORD_SECONDS) { stopRecording(); return }
      recRaf = requestAnimationFrame(loop)
    }
    loop()
  } catch (err) {
    $('vizPhase').textContent = 'Microphone error'
    $('vizDetail').textContent = err.message
    log(`mic error: ${err.message}`)
    teardownRecording()
  }
}

function teardownRecording() {
  recording = false
  cancelAnimationFrame(recRaf)
  if (recNode) { try { recNode.disconnect() } catch { /* noop */ } recNode = null }
  if (recMic) { for (const t of recMic.getTracks()) t.stop(); recMic = null }
  if (recCtx) { recCtx.close().catch(() => {}); recCtx = null }
  $('level').style.width = '0%'
  $('recTime').classList.remove('on')
  $('stop').disabled = true
  enableButtons()
}

async function stopRecording() {
  if (!recording) return
  const seconds = recSamples / RATE
  teardownRecording()

  const chunks = recChunks
  recChunks = []
  const total = chunks.reduce((n, c) => n + c.length, 0)
  const x = new Float32Array(total)
  let off = 0
  for (const c of chunks) { x.set(c, off); off += c.length }
  log(`recording stopped: ${seconds.toFixed(1)} s`)

  if (total < RATE * 0.3) {
    $('vizPhase').textContent = 'Recording too short'
    $('vizDetail').textContent = `Captured ${seconds.toFixed(1)} s, record at least half a second.`
    return
  }

  busy = true
  $('players').classList.add('hidden')
  try {
    await enhanceBuffer(x, `Recording · ${seconds.toFixed(1)} s`, 'recording-enhanced.wav')
  } catch (err) {
    setResult(x, x, 'recording-raw.wav')
    $('vizPhase').textContent = 'Enhancement failed'
    $('vizDetail').textContent = `${err.message} Raw recording kept.`
    log(`record enhance error: ${err.message}`)
  } finally {
    $('track').classList.remove('busy')
    busy = false
    enableButtons()
  }
}

$('start').onclick = startRecording
$('stop').onclick = stopRecording

/* ------------------------------------------------------------------- modes --- */
function selectMode(live) {
  if (!live && recording) stopRecording()
  if (player.playing) pause()
  $('modeFile').setAttribute('aria-selected', String(!live))
  $('modeLive').setAttribute('aria-selected', String(live))
  $('filePane').classList.toggle('hidden', live)
  $('recordPane').classList.toggle('hidden', !live)
  $('players').classList.add('hidden')
}

$('modeFile').onclick = () => selectMode(false)
$('modeLive').onclick = () => selectMode(true)
