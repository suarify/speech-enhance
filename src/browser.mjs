/** Browser entry point: VoiceFixer on ONNX Runtime Web (WebGPU, or CPU/WASM). */
import { createEnhanceAPI, peakOf, ENHANCE_DELAY } from './enhance-core.mjs'

export const ORT_VERSION = '1.23.2'
export const DEFAULT_ORT_URL =
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.bundle.min.mjs`
export const DEFAULT_WASM_ORT_URL =
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.wasm.bundle.min.mjs`
export const DEFAULT_ASSET_BASE = 'https://cdn.katana.video/carrot/enhance/v/0.1.0/'
export const GRAPH_FILE = 'chunk_3s_w16.onnx'
export const WEIGHTS_FILE = 'chunk_3s_w16_weights.bin'

/** WebGPU present AND an adapter obtainable. */
export async function hasWebGPU() {
  const gpu = typeof navigator !== 'undefined' ? navigator.gpu : undefined
  if (!gpu) return false
  try { return !!(await gpu.requestAdapter()) } catch { return false }
}

/** WASM SIMD is required by ORT 1.23.2; there is no non-SIMD binary shipped. */
export function hasWasmSimd() {
  if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') return false
  try {
    // Minimal module containing a v128 instruction (i8x16.splat).
    const probe = new Uint8Array([
      0, 97, 115, 109, 1, 0, 0, 0,
      1, 5, 1, 96, 0, 1, 123,
      3, 2, 1, 0,
      10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
    ])
    return WebAssembly.validate(probe)
  } catch { return false }
}

/**
 * Can this browser run the model at all? WebGPU is fast; WASM SIMD is a slow
 * but working fallback. Devices with neither must use cloud mode.
 */
export async function enhanceSupported() {
  if (await hasWebGPU()) return true
  return hasWasmSimd()
}

/** Which backend will be used: 'webgpu' or 'wasm'. */
export async function preferredBackend() {
  if (typeof location !== 'undefined') {
    const forced = new URLSearchParams(location.search).get('ep')
    if (forced === 'wasm') return 'wasm'
    if (forced === 'webgpu') return 'webgpu'
  }
  return (await hasWebGPU()) ? 'webgpu' : (hasWasmSimd() ? 'wasm' : null)
}

async function loadBytes(opts = {}) {
  const supplied = opts.assets
  if (supplied) return typeof supplied === 'function' ? supplied() : supplied
  const base = (opts.assetBase ?? DEFAULT_ASSET_BASE).replace(/\/?$/, '/')
  const cache = typeof caches !== 'undefined'
    ? await caches.open('voicefixer-assets-v1').catch((e) => {
      console.warn('[speechenhance] Cache API unavailable:', e.message)
      return null
    })
    : null
  const parts = { graph: [0, 0], weights: [0, 0] }
  const report = () => opts.onProgress?.(
    parts.graph[0] + parts.weights[0], parts.graph[1] + parts.weights[1],
  )

  const fetchOne = async (name, key) => {
    if (cache) {
      const hit = await cache.match(name).catch(() => null)
      if (hit) {
        const buf = await hit.arrayBuffer()
        parts[key] = [buf.byteLength, buf.byteLength]
        report()
        return buf
      }
    }
    const res = await fetch(base + name)
    if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`)
    const total = Number(res.headers.get('content-length') || 0)
    if (!res.body?.getReader) {
      const buf = await res.arrayBuffer()
      parts[key] = [buf.byteLength, buf.byteLength || total]
      report()
      if (cache) await cache.put(name, new Response(buf)).catch((e) => console.warn(`[speechenhance] cache ${name} skipped:`, e.message))
      return buf
    }
    const reader = res.body.getReader()
    const chunks = []
    let received = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      chunks.push(value)
      received += value.length
      parts[key] = [received, total || received]
      report()
    }
    const out = new Uint8Array(received)
    let off = 0
    for (const c of chunks) { out.set(c, off); off += c.length }
    const buf = out.buffer
    if (cache) await cache.put(name, new Response(buf)).catch((e) => console.warn(`[speechenhance] cache ${name} skipped:`, e.message))
    return buf
  }

  opts.onPhase?.('Downloading model graph')
  const graph = await fetchOne(GRAPH_FILE, 'graph')
  opts.onPhase?.(`Model graph ready (${Math.round(graph.byteLength / 1024)} kB)`)
  opts.onPhase?.('Downloading model weights')
  const weights = await fetchOne(WEIGHTS_FILE, 'weights')
  opts.onPhase?.(`Model weights ready (${Math.round(weights.byteLength / 1048576)} MB)`)
  return { graph, weights }
}

/** Which backend actually served the last session: 'webgpu' or 'wasm'. */
let activeBackend = null
export function getActiveBackend() { return activeBackend }

async function createSession(bytes, opts = {}) {
  let backend = opts.backend ?? await preferredBackend()
  if (backend === 'webgpu' && !(await hasWebGPU())) backend = 'wasm'

  const wasmOrtUrl = opts.wasmOrtUrl ?? DEFAULT_WASM_ORT_URL
  const ortUrl = backend === 'wasm' ? wasmOrtUrl : (opts.ortUrl ?? DEFAULT_ORT_URL)
  opts.onPhase?.(backend === 'webgpu' ? 'Preparing WebGPU session' : 'Preparing CPU session')
  let ort = await import(/* @vite-ignore */ ortUrl)
  opts.onPhase?.('Runtime loaded')

  if (backend === 'wasm') {
    // Single-threaded fallback keeps it working without cross-origin isolation.
    try {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.simd = true
    } catch { /* older builds */ }
  }

  const build = (ep) => ort.InferenceSession.create(bytes.graph, {
    executionProviders: [ep],
    graphOptimizationLevel: 'all',
    externalData: [{ path: WEIGHTS_FILE, data: bytes.weights }],
    preferredOutputLocation: 'cpu',
    logSeverityLevel: 3,
  })

/** Let the browser paint the phase label before a long synchronous WASM call. */
const yieldFrame = () => new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)))

  let session
  const sessionStart = performance.now()
  await yieldFrame()
  try {
    session = await build(backend)
  } catch (err) {
    if (backend !== 'webgpu') throw err
    // A GPU adapter can exist yet still fail (lost device, unsupported op,
    // restored from bfcache). Fall back to CPU instead of losing the user.
    console.warn('[speechenhance] WebGPU session failed, falling back to WASM:', err)
    opts.onPhase?.('WebGPU unavailable, using CPU')
    backend = 'wasm'
    ort = await import(/* @vite-ignore */ wasmOrtUrl)
    try { ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true } catch { /* noop */ }
    session = await build('wasm')
  }
  activeBackend = backend
  const sessionMs = Math.round(performance.now() - sessionStart)
  opts.onPhase?.(`Session created (${backend}) in ${(sessionMs / 1000).toFixed(1)}s`)
  console.info(`[speechenhance] session ${backend} in ${sessionMs} ms`)

  let queue = Promise.resolve()
  const runOnce = async (x) => {
    const out = await session.run({ wav: new ort.Tensor('float32', x, [1, x.length]) })
    return new Float32Array(out.audio.data)
  }

  // Warm up with a real tone instead of silence, then verify the backend
  // actually emits audio. Some WebGPU drivers create a session successfully
  // but return silence or NaNs; that must fail here, not on the user's file.
  const probe = new Float32Array(132300)
  for (let i = 0; i < probe.length; i++) {
    const t = i / 44100
    const gate = 0.5 + 0.5 * Math.sin((Math.PI * (t % 0.5)) / 0.5)
    probe[i] = 0.3 * Math.sin(2 * Math.PI * 220 * t) * gate
  }
  const checkProbe = (y) => {
    let peak = 0
    let energy = 0
    for (let i = 0; i < y.length; i++) {
      const a = Math.abs(y[i])
      if (a > peak) peak = a
      energy += y[i] * y[i]
    }
    const rms = Math.sqrt(energy / Math.max(1, y.length))
    if (!Number.isFinite(peak) || peak < 1e-3 || rms < 1e-4) {
      throw new Error(`backend produced no usable audio on the probe (peak ${peak.toFixed(4)}, rms ${rms.toFixed(4)})`)
    }
    return { peak, rms }
  }

  opts.onPhase?.('Warming up model - first inference compiles CPU kernels; slow on some devices, later runs are fast')
  await yieldFrame()
  const warmStart = performance.now()
  let result
  try {
    result = checkProbe(await runOnce(probe))
  } catch (err) {
    if (backend !== 'webgpu') throw err
    console.warn('[speechenhance] WebGPU probe failed, falling back to WASM:', err)
    opts.onPhase?.('WebGPU output unusable, using CPU')
    backend = 'wasm'
    ort = await import(/* @vite-ignore */ wasmOrtUrl)
    try { ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true } catch { /* noop */ }
    session = await build('wasm')
    activeBackend = backend
    result = checkProbe(await runOnce(probe))
  }
  const warmMs = Math.round(performance.now() - warmStart)
  opts.onPhase?.(`Probe passed (${backend}, peak ${result.peak.toFixed(2)}, ${(warmMs / 1000).toFixed(1)}s)`)

  return {
    run(x) {
      const p = queue.then(() => runOnce(x))
      queue = p.catch(() => {})
      return p
    },
    release: () => session.release(),
  }
}

const api = createEnhanceAPI({ loadBytes, createSession })
export const { prepareEnhance, releaseEnhance, createEnhancer, enhance } = api
export { peakOf, ENHANCE_DELAY }
