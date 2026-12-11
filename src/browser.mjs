/** Browser entry point: VoiceFixer on onnxruntime-web's WebGPU EP. */
import { createEnhanceAPI, peakOf, ENHANCE_DELAY } from './enhance-core.mjs'

export const ORT_VERSION = '1.23.2'
export const DEFAULT_ORT_URL =
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.bundle.min.mjs`
export const DEFAULT_ASSET_BASE = 'https://cdn.katana.video/carrot/enhance/v/0.1.0/'
export const GRAPH_FILE = 'chunk_3s_w16.onnx'
export const WEIGHTS_FILE = 'chunk_3s_w16_weights.bin'

/** WebGPU present AND an adapter obtainable - the real requirement. */
export async function enhanceSupported() {
  const gpu = typeof navigator !== 'undefined' ? navigator.gpu : undefined
  if (!gpu) return false
  try { return !!(await gpu.requestAdapter()) } catch { return false }
}

async function loadBytes(opts = {}) {
  const supplied = opts.assets
  if (supplied) return typeof supplied === 'function' ? supplied() : supplied
  const base = (opts.assetBase ?? DEFAULT_ASSET_BASE).replace(/\/?$/, '/')
  const cache = typeof caches !== 'undefined' ? await caches.open('voicefixer-assets-v1') : null
  const parts = { graph: [0, 0], weights: [0, 0] }
  const report = () => opts.onProgress?.(
    parts.graph[0] + parts.weights[0], parts.graph[1] + parts.weights[1],
  )

  const fetchOne = async (name, key) => {
    if (cache) {
      const hit = await cache.match(name)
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
      if (cache) await cache.put(name, new Response(buf))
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
    if (cache) await cache.put(name, new Response(buf))
    return buf
  }

  opts.onPhase?.('Downloading model graph')
  const graph = await fetchOne(GRAPH_FILE, 'graph')
  opts.onPhase?.('Downloading model weights')
  const weights = await fetchOne(WEIGHTS_FILE, 'weights')
  return { graph, weights }
}

async function createSession(bytes, opts = {}) {
  if (!(await enhanceSupported())) {
    throw new Error('Voice enhancement needs WebGPU, which this browser or device does not provide')
  }
  opts.onPhase?.('Preparing WebGPU session')
  const ort = await import(/* @vite-ignore */ opts.ortUrl ?? DEFAULT_ORT_URL)
  const session = await ort.InferenceSession.create(bytes.graph, {
    executionProviders: ['webgpu'],
    graphOptimizationLevel: 'all',
    externalData: [{ path: WEIGHTS_FILE, data: bytes.weights }],
    preferredOutputLocation: 'cpu',
    logSeverityLevel: 3,
  })
  let queue = Promise.resolve()
  const runOnce = async (x) => {
    const out = await session.run({ wav: new ort.Tensor('float32', x, [1, x.length]) })
    return new Float32Array(out.audio.data)
  }
  // First run autotunes; pay that cost on silence before real audio.
  opts.onPhase?.('Warming up model')
  await runOnce(new Float32Array(132300))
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
