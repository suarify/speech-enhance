/**
 * Live microphone filter - PARKED, not loaded by the page.
 *
 * The "Live audio" tab was hidden on request (2026-12-11). The implementation
 * is kept here so it can be re-enabled later by importing this module and
 * rendering the controls again. It expects these elements to exist:
 *   #start, #stop, #level, #lat, #buf, #chunks, #rtf
 *
 * VoiceFixer is non-causal (3 s windows), so live mode is a lookahead filter
 * with ~3.5 s of added latency - not a call-grade denoiser.
 */
import { createEnhancer } from '../src/browser.mjs'
import { createStreamFilter } from '../src/stream-filter.mjs'
import { CONFIG } from './config.mjs'

const RATE = 48000
const $ = (id) => document.getElementById(id)

let ctx = null
let node = null
let mic = null
let filter = null
let running = false
let raf = 0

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

export async function startLive() {
  $('start').disabled = true
  try {
    mic = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, sampleRate: RATE, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    })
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
      }).catch((err) => console.error(err))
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
    tick()
  } catch (err) {
    console.error(err)
    stopLive()
  }
}

export function stopLive() {
  running = false
  cancelAnimationFrame(raf)
  if ($('stop')) $('stop').disabled = true
  if ($('start')) $('start').disabled = false
  if (node) { node.port.postMessage({ type: 'reset' }); node.disconnect(); node = null }
  if (mic) { for (const t of mic.getTracks()) t.stop(); mic = null }
  if (ctx) { ctx.close(); ctx = null }
  filter = null
  if ($('level')) $('level').style.width = '0%'
}
