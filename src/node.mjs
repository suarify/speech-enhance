/** Node entry point: the same ONNX checkpoint on onnxruntime-node CPU. */
import { readFile, stat } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createEnhanceAPI, peakOf, ENHANCE_DELAY } from './enhance-core.mjs'

export const GRAPH_FILE = 'chunk_3s_w16.onnx'
export const WEIGHTS_FILE = 'chunk_3s_w16_weights.bin'
export const DEFAULT_ASSET_BASE = resolve(fileURLToPath(new URL('../checkpoints/', import.meta.url)))

export async function enhanceSupported(opts = {}) {
  try {
    await stat(resolve(opts.assetBase ?? DEFAULT_ASSET_BASE, GRAPH_FILE))
    await stat(resolve(opts.assetBase ?? DEFAULT_ASSET_BASE, WEIGHTS_FILE))
    return true
  } catch { return false }
}

async function loadBytes(opts = {}) {
  if (opts.assets) return typeof opts.assets === 'function' ? opts.assets() : opts.assets
  const dir = resolve(opts.assetBase ?? DEFAULT_ASSET_BASE)
  const [graph, weights] = await Promise.all([
    readFile(resolve(dir, GRAPH_FILE)),
    readFile(resolve(dir, WEIGHTS_FILE)),
  ])
  return { graph, weights }
}

async function createSession(bytes, opts = {}) {
  const ort = await import('onnxruntime-node')
  const so = new ort.SessionOptions()
  so.logSeverityLevel = 3
  // onnxruntime finds the external-data file next to the .onnx path. For
  // in-memory bytes we write nothing: the caller points assetBase at the dir.
  const session = await ort.InferenceSession.create(
    resolve(opts.assetBase ?? DEFAULT_ASSET_BASE, GRAPH_FILE),
    { executionProviders: ['cpu'], graphOptimizationLevel: 'all', sessionOptions: so },
  )
  let queue = Promise.resolve()
  const runOnce = async (x) => {
    const out = await session.run({ wav: new ort.Tensor('float32', x, [1, x.length]) })
    return Float32Array.from(out.audio.data)
  }
  await runOnce(new Float32Array(132300)) // warm up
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
