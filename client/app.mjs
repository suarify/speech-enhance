import { createEnhancer, enhanceSupported, prepareEnhance, peakOf } from '../src/browser.mjs'
import { decodeWav, encodeWav } from '../src/wav.mjs'
import { resampleAt } from '../src/resample.mjs'
import { CONFIG } from './config.mjs'

const RATE = 48000
const $ = (id) => document.getElementById(id)

/* ------------------------------------------------------------ status pill --- */
function setStatus(state, text) {
  const el = $('status')
  el.classList.remove('ready', 'loading', 'error')
  if (state === 'ready') el.classList.add('ready')
  if (state === 'loading') el.classList.add('loading')
  if (state === 'error') el.classList.add('error')
  $('statusText').textContent = text
}

/* --------------------------------------------------- before/after waveform --- */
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
    for (let k = 0; k < burst && i < n; k++, i++) {
      out[i] = Math.sin((Math.PI * k) / burst) * (0.55 + 0.45 * r())
    }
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

function progress(done, total, unit) {
  const pct = total > 0 ? Math.min(100, (done / total) * 100) : 0
  $('bar').style.width = `${pct.toFixed(1)}%`
  $('vizPct').textContent = `${Math.round(pct)}%`
  $('vizDetail').textContent = unit === 'bytes'
    ? `${(done / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB downloaded`
    : `${(done / RATE).toFixed(1)} / ${(total / RATE).toFixed(1)} s of audio`
}

function ensureModel() {
  if (modelReady) return Promise.resolve()
  if (modelPromise) return modelPromise
  setStatus('loading', 'LOADING MODEL')
  modelPromise = prepareEnhance({
    ortUrl: CONFIG.ortUrl ?? undefined,
    assetBase: CONFIG.assetBase ?? undefined,
    onPhase: (t) => { $('vizPhase').textContent = t },
    onProgress: (done, total) => progress(done, total, 'bytes'),
  }).then(() => {
    modelReady = true
    setStatus('ready', 'MODEL READY')
    $('viz').classList.add('ready')
    $('vizPhase').textContent = 'Ready'
    $('vizPct').textContent = '100%'
    $('bar').style.width = '100%'
    $('vizDetail').textContent = 'Model cached on this device — nothing is uploaded'
    enableButtons()
  }).catch((err) => {
    setStatus('error', 'MODEL ERROR')
    $('vizPhase').textContent = 'Model failed to load'
    $('vizDetail').textContent = err.message
    modelPromise = null
    throw err
  })
  return modelPromise
}

/* ------------------------------------------------------------- capability --- */
const enableButtons = () => {
  $('pick').disabled = !(canRun && modelReady)
  $('sample').disabled = !(canRun && modelReady)
}

const canRun = await enhanceSupported()
if (!canRun) {
  setStatus('error', 'WEBGPU UNAVAILABLE')
  $('vizPhase').textContent = 'This browser has no WebGPU'
  $('vizDetail').textContent = 'Use Chrome or Edge 113+ on a device with a GPU adapter.'
} else {
  // Start loading immediately on page load; no user gesture is needed.
  ensureModel().catch(() => {})
}
enableButtons()

/* ------------------------------------------------------------ file mode --- */
function showBefore(samples) {
  const a = $('before')
  a.src = URL.createObjectURL(new Blob([encodeWav(samples, RATE)], { type: 'audio/wav' }))
  a.muted = false
  a.volume = 1
  a.load()
}

function showAfter(samples) {
  const a = $('after')
  a.src = URL.createObjectURL(new Blob([encodeWav(samples, RATE)], { type: 'audio/wav' }))
  a.muted = false
  a.volume = 1
  a.load()
  const link = $('dlLink')
  link.href = a.src
  link.setAttribute('download', 'audio-enhanced.wav')
}

async function to48k(bytes) {
  let audio, sr
  try {
    ({ audio, sampleRate: sr } = decodeWav(bytes))
  } catch {
    const ctx = new AudioContext()
    const decoded = await ctx.decodeAudioData(bytes.slice(0))
    audio = decoded.getChannelData(0)
    sr = decoded.sampleRate
    await ctx.close()
  }
  if (sr === RATE) return new Float32Array(audio)
  return resampleAt(new Float32Array(audio), sr, RATE, 0, Math.round((audio.length * RATE) / sr))
}

let busy = false

async function runFile(bytes, label) {
  if (busy) return
  busy = true
  $('players').classList.add('hidden')
  $('pick').disabled = true
  $('sample').disabled = true
  try {
    $('vizPhase').textContent = 'Decoding audio'
    $('vizDetail').textContent = label
    const x = await to48k(bytes)
    if (!x.length) throw new Error('That file decoded to no audio.')

    await ensureModel()

    $('vizPhase').textContent = 'Enhancing speech'
    const enhancer = await createEnhancer({
      peak: peakOf(x),
      ortUrl: CONFIG.ortUrl ?? undefined,
      assetBase: CONFIG.assetBase ?? undefined,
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

    // Never hand back a silent file.
    const outPeak = peakOf(y)
    if (y.length < RATE * 0.1) throw new Error(`Output was too short (${y.length} samples).`)
    if (outPeak < 1e-3) throw new Error('The model returned silence. Reload the page and try again.')

    showBefore(x)
    showAfter(y)
    $('players').classList.remove('hidden')
    $('vizPhase').textContent = 'Done'
    $('vizPct').textContent = '100%'
    $('vizDetail').textContent = `${(y.length / RATE).toFixed(2)} s · 48 kHz mono · peak ${outPeak.toFixed(2)}`
  } catch (err) {
    $('vizPhase').textContent = 'Error'
    $('vizDetail').textContent = err.message
    console.error(err)
  } finally {
    busy = false
    enableButtons()
  }
}

$('pick').onclick = () => $('file').click()
$('file').onchange = async (e) => {
  const f = e.target.files[0]
  if (f) await runFile(await f.arrayBuffer(), f.name)
}
$('sample').onclick = async () => {
  $('vizPhase').textContent = 'Fetching sample'
  const res = await fetch(new URL('../samples/sean-degraded.wav', import.meta.url))
  if (!res.ok) {
    $('vizDetail').textContent = `Sample fetch failed: ${res.status}`
    return
  }
  await runFile(await res.arrayBuffer(), 'Sean sample')
}
