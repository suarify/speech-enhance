/**
 * Streaming chunk stitcher for a generative vocoder.
 *
 * The model only accepts a fixed 3 s window and invents its own phase, so
 * overlapping chunks are perceptually similar but phase-unrelated: a plain
 * overlap-add comb-filters. The recipe:
 *   - consecutive windows overlap with an equal-power (sin/cos) crossfade;
 *   - the first/last MARGIN of each window never reaches the output;
 *   - the seam is placed at the quietest input point in a search window.
 *
 * Pure JavaScript: the model is injected as `runChunk`, so the same code
 * runs in Node tests with a fake model and in the browser with ONNX.
 */
import { resampleAt } from './resample.mjs'

export const RATE = 48000
export const MODEL_RATE = 44100
/** Model input: exactly 3 s @ 44.1 kHz. */
export const CHUNK_IN = 132300
/** Model output length for one window (+6 hops). */
export const CHUNK_OUT = 134946
/** One window in the 48 kHz domain (3 s). */
export const CHUNK = 144000

/** Soft ceiling: transparent below 0.85, asymptotic to 0.94 (~ -0.5 dBFS). */
function limit(x) {
  const a = Math.abs(x)
  if (a <= 0.85) return x
  return Math.sign(x) * (0.85 + 0.09 * Math.tanh((a - 0.85) / 0.09))
}

export function createStitcher(opts) {
  const F = Math.round((opts.fade ?? 0.2) * RATE)      // crossfade length
  const M = Math.round((opts.margin ?? 0.1) * RATE)    // unused head/tail
  const T = Math.round((opts.search ?? 0.5) * RATE)    // seam search span
  const FRAME = Math.round(0.02 * RATE)                // energy frame

  let buf = new Float32Array(0)
  let base = 0       // absolute index of buf[0]
  let fed = 0        // absolute count of input samples received
  let emitted = 0    // absolute count of output samples emitted
  let calls = 0
  let prev = null    // last enhanced window: { start, y }

  const inputAt = (i) => {
    const k = i - base
    return k >= 0 && k < buf.length ? buf[k] : 0
  }
  const energy = (center) => {
    let e = 0
    for (let i = center - FRAME / 2; i < center + FRAME / 2; i++) {
      const v = inputAt(i)
      e += v * v
    }
    return e
  }

  async function enhance(start) {
    const x48 = new Float32Array(CHUNK)
    for (let i = 0; i < CHUNK; i++) x48[i] = inputAt(start + i) * opts.gain
    const x44 = resampleAt(x48, RATE, MODEL_RATE, 0, CHUNK_IN)
    calls++
    const y44 = await opts.runChunk(x44)
    return resampleAt(y44, MODEL_RATE, RATE, opts.delay, CHUNK)
  }

  const fromPrev = (from, to, out) => {
    for (let i = from; i < to; i++) out.push(limit(prev.y[i - prev.start] ?? 0))
  }

  async function drain(final) {
    const out = []
    for (;;) {
      if (!prev) {
        if (!final && fed < CHUNK) break
        if (fed === 0) break
        prev = { start: 0, y: await enhance(0) }
        continue
      }
      const prevEnd = prev.start + CHUNK
      if (final && fed <= prevEnd - M) break

      // Latest crossfade centre that keeps the fade clear of prev's tail margin.
      const cMax = prevEnd - M - Math.ceil(F / 2)
      let c = cMax
      let best = Infinity
      for (let cand = cMax; cand >= cMax - T; cand -= FRAME / 2) {
        const e = energy(cand)
        if (e < best) { best = e; c = cand }
      }
      const start = c - Math.floor(F / 2) - M
      if (!final && fed < start + CHUNK) break // next window's input not here yet

      const cur = await enhance(start)
      const f0 = c - Math.floor(F / 2)
      fromPrev(emitted, f0, out)
      for (let k = 0; k < F; k++) {
        const th = (Math.PI / 2) * ((k + 0.5) / F)
        const i = f0 + k
        out.push(limit(prev.y[i - prev.start] * Math.cos(th) + cur[i - start] * Math.sin(th)))
      }
      emitted = f0 + F
      prev = { start, y: cur }

      // Input before the new window will never be read again.
      const drop = Math.min(start - base, buf.length)
      if (drop > 0) { buf = buf.slice(drop); base += drop }
    }
    if (final && prev) {
      fromPrev(emitted, fed, out)
      emitted = fed
    }
    return Float32Array.from(out)
  }

  return {
    async push(input) {
      const next = new Float32Array(buf.length + input.length)
      next.set(buf)
      next.set(input, buf.length)
      buf = next
      fed += input.length
      return drain(false)
    },
    flush: () => drain(true),
    chunks: () => calls,
  }
}
