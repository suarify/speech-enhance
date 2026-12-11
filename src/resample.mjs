/**
 * Windowed-sinc resampling at arbitrary (possibly fractional) source
 * positions. Used for the 48 kHz <-> 44.1 kHz bridge around the model.
 * No filter state: each output sample is evaluated directly, so chunked
 * calls are deterministic.
 */

const HALF = 16

/** Blackman-windowed sinc with cutoff `fc` (fraction of source Nyquist). */
function kernel(x, fc) {
  if (Math.abs(x) >= HALF) return 0
  const w = 0.42 + 0.5 * Math.cos((Math.PI * x) / HALF) + 0.08 * Math.cos((2 * Math.PI * x) / HALF)
  const t = Math.PI * fc * x
  return fc * (t === 0 ? 1 : Math.sin(t) / t) * w
}

/**
 * Resample `src` from `fromRate` to `toRate` into `count` samples.
 * Output i reads source position `start + i * fromRate / toRate`;
 * out-of-range positions are silence.
 */
export function resampleAt(src, fromRate, toRate, start, count) {
  const step = fromRate / toRate
  const fc = Math.min(1, toRate / fromRate) * 0.97 // transition headroom when decimating
  const out = new Float32Array(count)
  for (let i = 0; i < count; i++) {
    const p = start + i * step
    const lo = Math.max(0, Math.floor(p) - HALF + 1)
    const hi = Math.min(src.length - 1, Math.floor(p) + HALF)
    let acc = 0
    for (let n = lo; n <= hi; n++) acc += src[n] * kernel(p - n, fc)
    out[i] = acc
  }
  return out
}
