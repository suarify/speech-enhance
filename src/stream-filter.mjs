/**
 * Lookahead streaming filter for VoiceFixer.
 *
 * VoiceFixer is non-causal and generative: it re-synthesises each 3 s window,
 * so it cannot run sample-by-sample like an IIR filter. What is possible is a
 * *lookahead* streaming filter: audio flows continuously, the filter holds a
 * fixed window of future audio, and output is emitted with a constant delay.
 *
 *   push()  -> audio in, enhanced audio out (may be shorter than input)
 *   flush() -> the remaining tail
 *
 * `latencySeconds` is the honest metric: output sample i corresponds to input
 * sample i, so a playback side must delay by that amount to stay aligned.
 *
 * Gain: the checkpoint is level-sensitive and normally needs the whole file's
 * peak. Here the peak is tracked on a running basis and locked once it is
 * stable, so a stream can start without the full file.
 */
import { createStitcher, RATE } from './stitch.mjs'

const PEAK_TARGET = 0.8

/** Running peak tracker with a short lock-in period. */
export function createGainTracker({ target = PEAK_TARGET, warmupSamples = RATE } = {}) {
  let peak = 0
  let seen = 0
  let locked = null
  return {
    /** Observe input and return the gain to use for this block. */
    update(samples) {
      let local = peak
      for (let i = 0; i < samples.length; i++) {
        const a = Math.abs(samples[i])
        if (a > local) local = a
      }
      peak = local
      seen += samples.length
      if (locked === null && seen >= warmupSamples) locked = peak
      const basis = locked ?? peak
      return target / (basis + 1e-9)
    },
    get locked() { return locked !== null },
    get peak() { return peak },
  }
}

/**
 * @param {object} opts
 * @param {(x: Float32Array) => Promise<Float32Array>} opts.runChunk model call
 * @param {number} [opts.latencySeconds] lookahead target (default 3.5 s)
 * @param {number} [opts.blockSeconds] push granularity hint (default 0.25 s)
 * @param {boolean} [opts.adaptiveGain] lock gain after 1 s (default true)
 * @param {number} [opts.peak] fixed peak instead of adaptive tracking
 * @param {(p: {buffered: number, emitted: number, latencySeconds: number}) => void} [opts.onStats]
 */
export function createStreamFilter(opts = {}) {
  const { runChunk, latencySeconds = 3.5, blockSeconds = 0.25 } = opts
  if (typeof runChunk !== 'function') throw new Error('createStreamFilter needs { runChunk }')

  const tracker = opts.peak
    ? { update: () => PEAK_TARGET / (opts.peak + 1e-9), locked: true, peak: opts.peak }
    : createGainTracker({ warmupSamples: Math.round(RATE * (opts.gainWarmupSeconds ?? 1)) })

  // The stitcher wants a fixed gain for the whole run; a stream does not know
  // it up front. Re-arm the stitcher when the tracked gain changes materially.
  let stitcher = null
  let gain = 0
  let carry = new Float32Array(0)
  let emitted = 0
  let received = 0

  const blockSamples = Math.max(1024, Math.round(blockSeconds * RATE))
  const stats = () => opts.onStats?.({
    buffered: carry.length,
    emitted,
    received,
    latencySeconds: Math.max(0, (received - emitted) / RATE),
  })

  function ensureGain(input) {
    const g = tracker.update(input)
    // Re-create the stitcher only when the gain moves >2 dB worth (~26%).
    if (!stitcher || Math.abs(g - gain) / (gain || g) > 0.26) {
      gain = g
      stitcher = createStitcher({ runChunk, gain, delay: opts.delay ?? 1000 })
    }
  }

  async function push(input) {
    if (!input || input.length === 0) return new Float32Array(0)
    ensureGain(input)
    received += input.length

    // Concatenate leftover with the new block, then feed whole blocks.
    const joined = new Float32Array(carry.length + input.length)
    joined.set(carry)
    joined.set(input, carry.length)

    const out = []
    let offset = 0
    while (offset + blockSamples <= joined.length) {
      const piece = await stitcher.push(joined.subarray(offset, offset + blockSamples))
      if (piece.length) out.push(piece)
      offset += blockSamples
    }
    carry = joined.slice(offset)

    const merged = concat(out)
    emitted += merged.length
    stats()
    return merged
  }

  async function flush() {
    const out = []
    if (carry.length) {
      const piece = await stitcher.push(carry)
      if (piece.length) out.push(piece)
      carry = new Float32Array(0)
    }
    const tail = await stitcher.flush()
    if (tail.length) out.push(tail)
    const merged = concat(out)
    emitted += merged.length
    stats()
    return merged
  }

  return {
    push,
    flush,
    get latencySeconds() { return latencySeconds },
    get chunks() { return stitcher?.chunks() ?? 0 },
    get gain() { return gain },
    get gainLocked() { return tracker.locked },
  }
}

function concat(parts) {
  let n = 0
  for (const p of parts) n += p.length
  const out = new Float32Array(n)
  let off = 0
  for (const p of parts) { out.set(p, off); off += p.length }
  return out
}
