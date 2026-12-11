import { createEnhancer, enhanceSupported, prepareEnhance, peakOf, preferredBackend } from '../src/browser.mjs'
import { decodeWav, encodeWav } from '../src/wav.mjs'
import { resampleAt } from '../src/resample.mjs'
import { CONFIG } from './config.mjs'

const RATE = 48000
const MAX_RECORD_SECONDS = 600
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

/* Record state is declared here because enableButtons() reads it. */
let recording = false
let recCtx = null
let recNode = null
let recMic = null
let recChunks = []
let recSamples = 0
let recRaf = 0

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
    backend,
    onPhase: (t) => { $('vizPhase').textContent = t },
    onProgress: (done, total) => progress(done, total, 'bytes'),
  }).then(() => {
    modelReady = true
    setStatus('ready', backend === 'webgpu' ? 'MODEL READY · WEBGPU' : 'MODEL READY · CPU')
    $('viz').classList.add('ready')
    $('vizPhase').textContent = 'Ready'
    $('vizPct').textContent = '100%'
    $('bar').style.width = '100%'
    $('vizDetail').textContent = backend === 'webgpu'
      ? 'Model cached on this device. Nothing is uploaded.'
      : 'CPU backend: works everywhere, but much slower than WebGPU.'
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
const canRun = await enhanceSupported()
const backend = canRun ? await preferredBackend() : 'wasm'

function enableButtons() {
  const on = canRun && modelReady
  $('pick').disabled = !on
  $('sample').disabled = !on
  $('start').disabled = !on || recording
}

if (!canRun) {
  setStatus('error', 'UNSUPPORTED BROWSER')
  $('vizPhase').textContent = 'This browser cannot run the model'
  $('vizDetail').textContent = 'Use Chrome or Edge 113+, or any browser with WebAssembly.'
} else {
  if (backend === 'wasm') {
    $('vizPhase').textContent = 'Loading model (CPU mode, slow)'
    $('vizDetail').textContent = 'No WebGPU here, using the CPU backend. Expect minutes per minute of audio.'
  }
  ensureModel().catch(() => {})
}
enableButtons()

/* ------------------------------------------------------------------- views --- */
const revealPlayers = () => $('players').classList.remove('hidden')
const hidePlayers = () => $('players').classList.add('hidden')

/* ------------------------------------------------------------ audio output --- */
/**
 * Replace the <audio> node instead of mutating a reused one.
 *
 * Chrome can leave a media element silent (currentTime advances, no output)
 * when `src` is assigned while its container is display:none, or after several
 * blob swaps on the same element. A brand-new element each time avoids it.
 */
function mountAudio(id, samples) {
  const old = $(id)
  const el = document.createElement('audio')
  el.id = id
  el.controls = true
  el.preload = 'auto'
  el.playsInline = true
  el.muted = false
  el.volume = 1
  el.src = URL.createObjectURL(new Blob([encodeWav(samples, RATE)], { type: 'audio/wav' }))
  el.addEventListener('error', () => {
    const e = el.error
    $('vizPhase').textContent = 'Playback error'
    $('vizDetail').textContent = `Audio error ${e ? e.code : '?'} on the ${id} player - reload and try again.`
  })
  old.replaceWith(el)
  return el
}

function showBefore(samples) {
  mountAudio('before', samples)
}

function showAfter(samples, filename) {
  const a = mountAudio('after', samples)
  const link = $('dlLink')
  link.href = a.src
  link.setAttribute('download', filename)
  link.title = `Download ${filename}`
  $('dlMeta').textContent = `${filename} · ${(samples.length / RATE).toFixed(2)} s · 48 kHz mono WAV`
}

/* --------------------------------------------------------------- enhancing --- */
/**
 * Peak-normalise a clip so both BEFORE and AFTER play back at a usable level.
 */
function normalizeForPlayback(samples, target = 0.9) {
  const peak = peakOf(samples)
  if (!(peak > 1e-6)) return { samples, gain: 1 }
  const gain = target / peak
  if (gain > 0.98 && gain < 1.02) return { samples, gain: 1 }
  const out = new Float32Array(samples.length)
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i] * gain
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v
  }
  return { samples: out, gain }
}

async function enhanceBuffer(x, label, filename) {
  if (!x.length) throw new Error('Nothing to enhance, the input was empty.')
  await ensureModel()
  if (peakOf(x) < 1e-3) throw new Error('That input is silent, so there is nothing to restore.')

  $('vizPhase').textContent = 'Enhancing speech'
  const enhancer = await createEnhancer({
    peak: peakOf(x),
    ortUrl: CONFIG.ortUrl ?? undefined,
    assetBase: CONFIG.assetBase ?? undefined,
    backend,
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

  if (y.length < RATE * 0.1) throw new Error(`Output was too short (${y.length} samples).`)
  if (peakOf(y) < 1e-3) throw new Error('The model returned silence. Reload the page and try again.')

  // Normalise both clips to the same peak so A/B is fair and both are audible.
  const before = normalizeForPlayback(x)
  const after = normalizeForPlayback(y)

  // Reveal the container BEFORE assigning src: a media element created inside a
  // display:none subtree can end up silent in Chrome.
  revealPlayers()
  showBefore(before.samples)
  showAfter(after.samples, filename)
  $('vizPhase').textContent = 'Done'
  $('vizPct').textContent = '100%'
  const peak = peakOf(after.samples).toFixed(2)
  $('vizDetail').textContent = `${label} · ${(y.length / RATE).toFixed(2)} s · 48 kHz mono · peak ${peak}`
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
    // Downmix by picking the loudest channel, never channel 0 blindly.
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
  if (channel > 0) console.info(`using channel ${channel} (loudest)`)
  if (sr === RATE) return new Float32Array(audio)
  return resampleAt(new Float32Array(audio), sr, RATE, 0, Math.round((audio.length * RATE) / sr))
}

let busy = false

async function runFile(bytes, label) {
  if (busy) return
  busy = true
  hidePlayers()
  enableButtons()
  try {
    $('vizPhase').textContent = 'Decoding audio'
    $('vizDetail').textContent = label
    const x = await to48k(bytes)
    await enhanceBuffer(x, label, 'audio-enhanced.wav')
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
  if (recording || !modelReady) return
  hidePlayers()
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
    // A muted sink keeps the graph pulling audio without monitoring it.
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
    $('vizDetail').textContent = 'Speak now - press Stop when you are done'
    $('bar').style.width = '0%'
    $('vizPct').textContent = 'REC'

    const tick = () => {
      if (!recording) return
      analyser.getFloatTimeDomainData(data)
      let peak = 0
      for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i]))
      $('level').style.width = `${Math.min(100, peak * 140).toFixed(0)}%`
      const secs = recSamples / RATE
      $('recTime').textContent = clock(secs)
      $('vizPct').textContent = clock(secs)
      if (secs >= MAX_RECORD_SECONDS) {
        stopRecording()
        return
      }
      recRaf = requestAnimationFrame(tick)
    }
    tick()
  } catch (err) {
    $('vizPhase').textContent = 'Microphone error'
    $('vizDetail').textContent = err.message
    console.error(err)
    teardownRecording()
  }
}

function teardownRecording() {
  recording = false
  cancelAnimationFrame(recRaf)
  if (recNode) { try { recNode.disconnect() } catch {} recNode = null }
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

  if (total < RATE * 0.3) {
    $('vizPhase').textContent = 'Recording too short'
    $('vizDetail').textContent = `Captured ${seconds.toFixed(1)} s - record at least half a second.`
    return
  }

  busy = true
  hidePlayers()
  try {
    await enhanceBuffer(x, `Recording · ${seconds.toFixed(1)} s`, 'recording-enhanced.wav')
  } catch (err) {
    // Never lose a take: keep the raw recording available.
    revealPlayers()
    showBefore(x)
    showAfter(x, 'recording-raw.wav')
    $('vizPhase').textContent = 'Enhancement failed'
    $('vizDetail').textContent = `${err.message} - raw recording kept, use the download button.`
    console.error(err)
  } finally {
    busy = false
    enableButtons()
  }
}

$('start').onclick = startRecording
$('stop').onclick = stopRecording

/* ------------------------------------------------------------------- modes --- */
function selectMode(live) {
  if (!live && recording) stopRecording()
  $('modeFile').setAttribute('aria-selected', String(!live))
  $('modeLive').setAttribute('aria-selected', String(live))
  $('filePane').classList.toggle('hidden', live)
  $('recordPane').classList.toggle('hidden', !live)
  hidePlayers()
  if (!recording) {
    $('vizPhase').textContent = modelReady ? 'Ready' : $('vizPhase').textContent
    $('vizDetail').textContent = modelReady
      ? 'Model cached on this device - nothing is uploaded'
      : $('vizDetail').textContent
  }
}

$('modeFile').onclick = () => selectMode(false)
$('modeLive').onclick = () => selectMode(true)
