/**
 * Runtime-independent enhance API. The model session and byte loader are
 * injected, so the exact same streaming logic runs with WebGPU in a browser
 * and with onnxruntime-node on a server.
 */
import { createStitcher } from './stitch.mjs'

/** Model lag at 44.1 kHz, compensated so output stays aligned with input (~22.7 ms). */
export const ENHANCE_DELAY = 1000
const PEAK_TARGET = 0.8

export function peakOf(x) {
  let p = 0
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i])
    if (a > p) p = a
  }
  return p
}

const gainFor = (peak) => PEAK_TARGET / (peak + 1e-9)

/**
 * @param {object} deps
 * @param {(opts: object) => Promise<{graph: ArrayBuffer|Uint8Array, weights: ArrayBuffer|Uint8Array}>} deps.loadBytes
 * @param {(bytes: object, opts: object) => Promise<{run(x: Float32Array): Promise<Float32Array>, release(): Promise<void>}>} deps.createSession
 */
export function createEnhanceAPI({ loadBytes, createSession }) {
  let shared = null

  function sharedSession(opts = {}) {
    if (!shared) {
      const supplied = opts.assets
      const bytes = typeof supplied === 'function' ? supplied()
        : supplied ? Promise.resolve(supplied) : loadBytes(opts)
      shared = Promise.resolve(bytes).then((b) => createSession(b, opts))
      shared.catch(() => { shared = null })
    }
    return shared
  }

  async function prepareEnhance(opts = {}) {
    await sharedSession(opts)
  }

  async function releaseEnhance() {
    const s = shared
    shared = null
    if (s) await (await s).release()
  }

  /**
   * Streaming enhancer, 48 kHz mono. `peak` must be the whole stream's peak:
   * the model is level-sensitive, so the gain is fixed for the whole run.
   */
  async function createEnhancer(opts = {}) {
    if (!opts.peak) throw new Error('createEnhancer requires { peak } (use peakOf over the whole input)')
    const session = await sharedSession(opts)
    const stitcher = createStitcher({
      runChunk: (x) => session.run(x),
      gain: gainFor(opts.peak),
      delay: ENHANCE_DELAY,
    })
    return {
      push: (x) => stitcher.push(x),
      flush: () => stitcher.flush(),
      chunks: () => stitcher.chunks(),
    }
  }

  /** Enhance a whole 48 kHz mono buffer. Same length out, sample-aligned. */
  async function enhance(samples, opts = {}) {
    const enhancer = await createEnhancer({ ...opts, peak: opts.peak ?? peakOf(samples) })
    const head = await enhancer.push(samples)
    const tail = await enhancer.flush()
    const out = new Float32Array(head.length + tail.length)
    out.set(head)
    out.set(tail, head.length)
    return out
  }

  return { prepareEnhance, releaseEnhance, createEnhancer, enhance }
}
