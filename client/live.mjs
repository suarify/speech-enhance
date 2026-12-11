/**
 * Live microphone pipeline:
 *   mic -> AudioWorklet capture -> StreamFilter (WebGPU) -> scheduled playback
 *
 * The worklet posts PCM blocks up; we enhance and post blocks back for the
 * worklet's playback ring buffer. Playback is delayed by the filter's
 * lookahead so output stays aligned with input.
 */
import { prepareEnhance, enhanceSupported } from '../src/browser.mjs'
import { createStreamFilter } from '../src/stream-filter.mjs'
import { CONFIG } from './config.mjs'

const RATE = 48000
const $ = (id) => document.getElementById(id)
const setStatus = (s) => { $('status').textContent = s }

let ctx = null
let node = null
let stream = null
let filter = null
let running = false

const ready = await enhanceSupported()
$('start').disabled = !ready
if (!ready) setStatus('WebGPU unavailable — the live filter needs it.')

function buildWorklet() {
  // Inline worklet: pack input into fixed blocks, play back what comes back.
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
      const block = ${Math.round(0.25 * 48000)}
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

async function start() {
  $('start').disabled = true
  try {
    setStatus('Requesting microphone…')
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, sampleRate: RATE, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    })
    ctx = new AudioContext({ sampleRate: RATE })
    if (ctx.state === 'suspended') await ctx.resume()
    await ctx.audioWorklet.addModule(buildWorklet())

    setStatus('Loading model (first run caches ~224 MB)…')
    await prepareEnhance({ ortUrl: CONFIG.ortUrl ?? undefined, assetBase: CONFIG.assetBase ?? undefined })

    filter = createStreamFilter({
      runChunk: await makeRunChunk(),
      blockSeconds: 0.25,
      onStats: ({ buffered, latencySeconds }) => {
        $('lat').textContent = `${latencySeconds.toFixed(1)} s`
        $('buf').textContent = `${(buffered / RATE).toFixed(2)} s`
        $('chunks').textContent = String(filter.chunks)
      },
    })

    const source = ctx.createMediaStreamSource(stream)
    node = new AudioWorkletNode(ctx, 'vf-capture', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 })

    // Blocks arrive faster than the model finishes: serialise every push so the
    // stitcher is never entered twice, and keep audio in order.
    let pipeline = Promise.resolve()
    node.port.onmessage = (e) => {
      if (e.data.type !== 'capture') return
      const block = new Float32Array(e.data.samples)
      pipeline = pipeline.then(async () => {
        if (!running) return
        const t0 = performance.now()
        const out = await filter.push(block)
        const ms = performance.now() - t0
        $('rtf').textContent = (ms / ((block.length / RATE) * 1000)).toFixed(2)
        if (out.length && node) node.port.postMessage({ type: 'audio', samples: out }, [out.buffer])
      }).catch((err) => {
        console.error(err)
        setStatus(`Filter error: ${err.message}`)
      })
    }
    source.connect(node).connect(ctx.destination)

    // Input level meter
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
      requestAnimationFrame(tick)
    }

    running = true
    $('stop').disabled = false
    setStatus('Running. Wear headphones — the filter adds ~3.5 s of lookahead, so speak and wait.')
    tick()
  } catch (err) {
    setStatus(`Error: ${err.message}`)
    console.error(err)
    $('start').disabled = false
  }
}

async function makeRunChunk() {
  const { createEnhancer, peakOf } = await import('../src/browser.mjs')
  // A fixed mid-level peak keeps the stream's gain stable; the model is level-sensitive.
  const enhancer = await createEnhancer({
    peak: 0.5,
    ortUrl: CONFIG.ortUrl ?? undefined,
    assetBase: CONFIG.assetBase ?? undefined,
  })
  return (x) => enhancer.push(x)
}

function stop() {
  running = false
  $('stop').disabled = true
  $('start').disabled = !ready
  if (node) { node.port.postMessage({ type: 'reset' }); node.disconnect(); node = null }
  if (stream) { for (const t of stream.getTracks()) t.stop(); stream = null }
  if (ctx) { ctx.close(); ctx = null }
  filter = null
  $('level').style.width = '0%'
  setStatus('Stopped.')
}

$('start').onclick = start
$('stop').onclick = stop
