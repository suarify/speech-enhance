/** Fast offline engine: ModVC denoiser at 16 kHz, then NovaSR to 48 kHz.
 *
 * Both models are small ONNX graphs with WebGPU and WASM support. This is a
 * denoise + bandwidth-extension chain, not a full VoiceFixer restoration: it
 * is much faster and much lighter, but it does not dereverb or repair clipping.
 */
import { resampleAt } from './resample.mjs'
import { peakOf } from './enhance-core.mjs'
import { modvcInput, modvcOutput } from './fft.mjs'
import { hasWebGPU } from './browser.mjs'

const RATE = 48000
const SRC_RATE = 16000
const ORT_VERSION = '1.23.2'
const DEFAULT_ORT_URL =
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.bundle.min.mjs`
const DEFAULT_WASM_ORT_URL =
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.wasm.bundle.min.mjs`

let ready = null

async function loadOrt(backend, opts) {
  const url = backend === 'wasm'
    ? (opts.wasmOrtUrl ?? DEFAULT_WASM_ORT_URL)
    : (opts.ortUrl ?? DEFAULT_ORT_URL)
  const ort = await import(/* @vite-ignore */ url)
  if (backend === 'wasm') {
    try { ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true } catch { /* older builds */ }
  }
  return ort
}

async function fetchModel(name) {
  const res = await fetch(new URL(`../client/assets/${name}`, import.meta.url))
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`)
  return res.arrayBuffer()
}

/** Load both models once. Returns the live sessions and their input names. */
export async function prepareFast(opts = {}) {
  if (ready) return ready
  ready = (async () => {
    let backend = opts.backend ?? (await hasWebGPU() ? 'webgpu' : 'wasm')
    let ort = await loadOrt(backend, opts)
    opts.onPhase?.(`Fast engine: downloading models (${backend})`)
    const modvcName = backend === 'wasm' ? 'modvc_denoiser_int8.onnx' : 'modvc_denoiser.onnx'
    const [modvcBytes, novaBytes] = await Promise.all([
      fetchModel(modvcName),
      fetchModel('novasr.onnx'),
    ])
    const build = (runtime) => (bytes) => runtime.InferenceSession.create(bytes, {
      executionProviders: [backend],
      graphOptimizationLevel: 'all',
      preferredOutputLocation: 'cpu',
      logSeverityLevel: 3,
    })
    let modvc
    let nova
    try {
      ;[modvc, nova] = await Promise.all([build(ort)(modvcBytes), build(ort)(novaBytes)])
    } catch (err) {
      if (backend !== 'webgpu') throw err
      console.warn('[speechenhance] fast WebGPU session failed, using WASM:', err)
      backend = 'wasm'
      ort = await loadOrt('wasm', opts)
      ;[modvc, nova] = await Promise.all([build(ort)(modvcBytes), build(ort)(novaBytes)])
    }
    const info = {
      ort,
      backend,
      modvc,
      nova,
      modvcInput: modvc.inputNames?.[0] ?? 'stft_in',
      novaInput: nova.inputNames?.[0] ?? 'audio_16k',
    }
    opts.onPhase?.(`Fast engine ready (${backend})`)
    return info
  })()
  ready.catch(() => { ready = null })
  return ready
}

/** 48 kHz mono in, 48 kHz mono out. Same length as the input. */
export async function enhanceFast(x48, opts = {}) {
  if (x48.length / RATE > 60) {
    throw new Error('Fast mode supports clips up to 60 s. Use Full mode for longer files.')
  }
  const engine = await prepareFast(opts)
  const { ort } = engine

  // The denoiser is level sensitive: feed it the same 0.8 peak VoiceFixer sees.
  const peak = peakOf(x48)
  if (peak < 1e-6) throw new Error('That input is silent, so there is nothing to restore.')
  const gain = Math.min(8, 0.8 / peak)
  const input = new Float32Array(x48.length)
  for (let i = 0; i < x48.length; i++) input[i] = Math.max(-1, Math.min(1, x48[i] * gain))

  const count = Math.round((x48.length * SRC_RATE) / RATE)
  const x16 = resampleAt(input, RATE, SRC_RATE, 0, count)

  opts.onPhase?.('Fast engine: denoising')
  const stft = modvcInput(x16)
  const maskTensor = new ort.Tensor('float32', stft.data, [1, 2, 256, stft.frames])
  const masked = await engine.modvc.run({ [engine.modvcInput]: maskTensor })
  const result = Object.values(masked)[0].data
  const clean16 = modvcOutput(stft.data, result, stft.frames, x16.length)

  opts.onPhase?.('Fast engine: restoring bandwidth')
  const upTensor = new ort.Tensor('float32', clean16, [1, 1, clean16.length])
  const up = await engine.nova.run({ [engine.novaInput]: upTensor })
  const wide = Float32Array.from(Object.values(up)[0].data)

  const out = new Float32Array(x48.length)
  out.set(wide.subarray(0, Math.min(out.length, wide.length)))
  return out
}
