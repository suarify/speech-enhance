import { createEnhancer, enhanceSupported, prepareEnhance, peakOf } from '../src/browser.mjs'
import { createStreamFilter } from '../src/stream-filter.mjs'
import { decodeWav, encodeWav } from '../src/wav.mjs'
import { resampleAt } from '../src/resample.mjs'
import { CONFIG } from './config.mjs'

const RATE = 48000
const $ = (id) => document.getElementById(id)

/* ---------------------------------------------------------------- status --- */
let modelState = 'idle' // idle | loading | ready | error

function setStatus(state, text) {
  modelState = state
  const el = $('status')
  el.classList.remove('ready', 'loading', 'error')
  if (state === 'ready') el.classList.add('ready')
  if (state === 'loading') el.classList.add('loading')
  if (state === 'error') el.classList.add('error')
  $('statusText').textContent = text
}

/* ------------------------------------------------------------- visualiser --- */
const wave = $('wave')
for (let i = 0; i < 44; i++) {
  const bar = document.createElement('i')
  bar.style.height = `${10 + Math.round(Math.random() * 54)}px`
  bar.style.animationDelay = `${(Math.random() * -0.9).toFixed(2)}s`
  bar.style.animationDuration = `${(0.55 + Math.random() * 0.8).toFixed(2)}s`
  wave.appendChild(bar)
}

function busy(phase, detail = '') {
  $('loader').classList.remove('hidden')
  $('phase').textContent = phase
  $('detail').textContent = detail
  $('bar').style.width = '0%'
  $('pct').textContent = '0%'
  wave.style.opacity = '1'
}
const setPhase = (text) => { $('phase').textContent = text; if (modelState !== 'ready') setStatus('loading', 'LOADING MODEL') }

function progress(done, total, unit) {
  const pct = total > 0 ? Math.min(100, (done / total) * 100) : 0
  $('bar').style.width = `${pct.toFixed(1)}%`
  $('pct').textContent = `${Math.round(pct)}%`
  $('detail').textContent = unit === 'bytes'
    ? `${(done / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`
    : `${(done / RATE).toFixed(1)} / ${(total / RATE).toFixed(1)} s of audio`
}

function finish(phase, detail) {
  $('phase').textContent = phase
  $('detail').textContent = detail
  $('pct').textContent = '100%'
  $('bar').style.width = '100%'
  wave.style.opacity = '0.25'
}

/* -------------------------------------------------------------- the model --- */
let modelPromise = null

function ensureModel() {
  if (modelState === 'ready') return Promise.resolve()
  if (modelPromise) return modelPromise
  setStatus('loading', 'LOADING MODEL')
  modelPromise = prepareEnhance({
    ortUrl: CONFIG.ortUrl ?? undefined,
    assetBase: CONFIG.assetBase ?? undefined,
    onPhase: setPhase,
    onProgress: (done, total) => progress(done, total, 'bytes'),
  }).then(() => {
    setStatus('ready', 'MODEL READY')
  }).catch((err) => {
    setStatus('error', 'MODEL ERROR')
    $('detail').textContent = err.message
    modelPromise = null
    throw err
  })
  return modelPromise
}

/* -------------------------------------------------------------- capability --- */
const canRun = await enhanceSupported()
$('pick').disabled = !canRun
$('sample').disabled = !canRun
$('start').disabled = !canRun
if (!canRun) {
  setStatus('error', 'WEBGPU UNAVAILABLE')
  $('detail').textContent = 'This browser or device has no WebGPU adapter.'
}

/* ---------------------------------------------------------------- file mode --- */
function showBefore(samples) {
  $('before').src = URL.createObjectURL(new Blob([encodeWav(samples, RATE)], { type: 'audio/wav' }))
}
function showAfter(samples) {
  $('after').src = URL.createObjectURL(new Blob([encodeWav(samples, RATE)], { type: 'audio/wav' }))
  $('download').innerHTML = `<a href="${$('after').src}" download="voicefixer-enhanced.wav">Download enhanced WAV ↓</a>`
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
  return resampleAt(new Float32Array(audio), sr, RATE, 0, Math.round(audio.length * RATE / sr))
}

let fileBusy = false

async function runFile(bytes, label) {
  if (fileBusy) return
  fileBusy = true
  $('players').classList.add('hidden')
  $('pick').disabled = true
  $('sample').disabled = true
  try {
    busy('Decoding audio', label)
    const x = await to48k(bytes)

    busy('Loading model', 'First run caches ~224 MB')
    await ensureModel()

    busy('Enhancing speech')
    const enhancer = await createEnhancer({
      peak: peakOf(x),
      ortUrl: CONFIG.ortUrl ?? undefined,
      assetBase: CONFIG.assetBase ?? undefined,
      onPhase: setPhase,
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

    showBefore(x)
    showAfter(y)
    $('players').classList.remove('hidden')
    finish(`Done · ${label}`, `${y.length} samples @ 48 kHz`)
  } catch (err) {
    $('phase').textContent = 'Error'
    $('detail').textContent = err.message
    console.error(err)
  } finally {
    fileBusy = false
    $('pick').disabled = !canRun
    $('sample').disabled = !canRun
  }
}

$('pick').onclick = () => $('file').click()
$('file').onchange = async (e) => {
  const f = e.target.files[0]
  if (f) await runFile(await f.arrayBuffer(), f.name)
}
$('sample').onclick = async () => {
  busy('Fetching sample', 'Sean · Kecil TTS')
  const res = await fetch(new URL('../samples/sean-degraded.wav', import.meta.url))
  if (!res.ok) { $('detail').textContent = `Sample fetch failed: ${res.status}`; return }
  await runFile(await res.arrayBuffer(), 'Sean sample')
}

/* ---------------------------------------------------------------- live mode --- */
let ctx = null, node = null, mic = null, filter = null, running = false, raf = 0

function workletURL() {
  const code = `
class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.buf = new Float32Array(0)
    this.play = new Float32Array(0)
    this.port.onmessage = (e) => {
      if (e.data.type === 'audio') {
        const chunk = e.data.samples
        const next = new Float32Array(this.play.length + chunk.length)
        next.set(this.play); next.set(chunk, this.play.length)
        this.play = next
      } else if (e.data.type === 'reset') {
        this.play = new Float32Array(0)
        this.buf = new Float32Array(0)
      }
    }
  }
  process(inputs, outputs) {
    const input = inputs[0] && inputs[0][0]
    const output = outputs[0] && outputs[0][0]
    if (input && input.length) {
      const next = new Float32Array(this.buf.length + input.length)
      next.set(this.buf); next.set(input, this.buf.length)
      this.buf = next
      const block = ${Math.round(0.25 * RATE)}
      while (this.buf.length >= block) {
        const piece = this.buf.slice(0, block)
        this.buf = this.buf.slice(block)
        this.port.postMessage({ type: 'capture', samples: piece })
      }
    }
    if (output) {
      output.fill(0)
      const n = Math.min(output.length, this.play.length)
      for (let i = 0; i < n; i++) output[i] = this.play[i]
      if (n) this.play = this.play.slice(n)
    }
    return true
  }
}
registerProcessor('vf-capture', Capture)
`
  return URL.createObjectURL(new Blob([code], { type: 'text/javascript' }))
}

async function startLive() {
  $('start').disabled = true
  try {
    busy('Requesting microphone')
    mic = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, sampleRate: RATE, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    })

    busy('Loading model', 'First run caches ~224 MB')
    await ensureModel()

    ctx = new AudioContext({ sampleRate: RATE })
    if (ctx.state === 'suspended') await ctx.resume()
    await ctx.audioWorklet.addModule(workletURL())

    const enhancer = await createEnhancer({
      peak: 0.5,
      ortUrl: CONFIG.ortUrl ?? undefined,
      assetBase: CONFIG.assetBase ?? undefined,
    })
    filter = createStreamFilter({
      runChunk: (x) => enhancer.push(x),
      blockSeconds: 0.25,
      onStats: ({ buffered, latencySeconds }) => {
        $('lat').textContent = `${latencySeconds.toFixed(1)} s`
        $('buf').textContent = `${(buffered / RATE).toFixed(2)} s`
        $('chunks').textContent = String(filter.chunks)
      },
    })

    const source = ctx.createMediaStreamSource(mic)
    node = new AudioWorkletNode(ctx, 'vf-capture', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 })

    // Blocks arrive faster than the model finishes: serialise so the stitcher
    // is never re-entered and audio stays in order.
    let pipeline = Promise.resolve()
    node.port.onmessage = (e) => {
      if (e.data.type !== 'capture') return
      const block = new Float32Array(e.data.samples)
      pipeline = pipeline.then(async () => {
        if (!running) return
        const t0 = performance.now()
        const out = await filter.push(block)
        $('rtf').textContent = ((performance.now() - t0) / ((block.length / RATE) * 1000)).toFixed(2)
        if (out.length && node) node.port.postMessage({ type: 'audio', samples: out }, [out.buffer])
      }).catch((err) => {
        console.error(err)
        $('phase').textContent = `Filter error: ${err.message}`
      })
    }
    source.connect(node).connect(ctx.destination)

    const analyser = ctx.createAnalyser()
    analyser.fftSize = 1024
    source.connect(analyser)
    const data = new Float32Array(analyser.fftSize)
    const tick = () => {
      if (!running) return
      analyser.getFloatTimeDomainData(data)
      let peak = 0
      for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i]))
      $('level').style.width = `${Math.min(100, peak * 140).toFixed(0)}%`
      raf = requestAnimationFrame(tick)
    }

    running = true
    $('stop').disabled = false
    finish('Listening', 'Speak, then wait ~3.5 s for the restored voice')
    tick()
  } catch (err) {
    $('phase').textContent = 'Error'
    $('detail').textContent = err.message
    console.error(err)
    stopLive()
  }
}

function stopLive() {
  running = false
  cancelAnimationFrame(raf)
  $('stop').disabled = true
  $('start').disabled = !canRun
  if (node) { node.port.postMessage({ type: 'reset' }); node.disconnect(); node = null }
  if (mic) { for (const t of mic.getTracks()) t.stop(); mic = null }
  if (ctx) { ctx.close(); ctx = null }
  filter = null
  $('level').style.width = '0%'
  $('loader').classList.add('hidden')
  $('phase').textContent = ''
}

$('start').onclick = startLive
$('stop').onclick = stopLive

/* ------------------------------------------------------------------ modes --- */
function selectMode(live) {
  $('modeFile').setAttribute('aria-selected', String(!live))
  $('modeLive').setAttribute('aria-selected', String(live))
  $('filePane').classList.toggle('hidden', live)
  $('livePane').classList.toggle('hidden', !live)
  $('players').classList.add('hidden')
  $('loader').classList.add('hidden')
  if (!live) stopLive()
}

$('modeFile').onclick = () => selectMode(false)
$('modeLive').onclick = () => selectMode(true)
