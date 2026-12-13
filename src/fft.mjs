/** Tiny radix-2 FFT plus the STFT/ISTFT pair ModVC needs in the browser.
 *
 * ONNX layout: [batch, 2, 256, frames], bins 1..256 (DC and Nyquist dropped).
 * The Nyquist bin is restored by conjugate symmetry before the inverse FFT.
 */

const N = 512
const HOP = 128
const HALF = N >> 1

export function fft(re, im) {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr
      const ti = im[i]; im[i] = im[j]; im[j] = ti
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len
    const wr = Math.cos(ang)
    const wi = Math.sin(ang)
    const half = len >> 1
    for (let i = 0; i < n; i += len) {
      let cr = 1
      let ci = 0
      for (let k = 0; k < half; k++) {
        const ar = re[i + k]
        const ai = im[i + k]
        const br = re[i + k + half] * cr - im[i + k + half] * ci
        const bi = re[i + k + half] * ci + im[i + k + half] * cr
        re[i + k] = ar + br
        im[i + k] = ai + bi
        re[i + k + half] = ar - br
        im[i + k + half] = ai - bi
        const nr = cr * wr - ci * wi
        ci = cr * wi + ci * wr
        cr = nr
      }
    }
  }
}

function ifft(re, im) {
  for (let i = 0; i < re.length; i++) im[i] = -im[i]
  fft(re, im)
  const n = re.length
  for (let i = 0; i < n; i++) {
    re[i] /= n
    im[i] = -im[i] / n
  }
}

const window = new Float64Array(N)
for (let i = 0; i < N; i++) window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N)

/** x: Float32Array at 16 kHz. Returns the ONNX tensor data and frame count. */
export function modvcInput(x) {
  const length = x.length
  const padded = new Float64Array(length + N)
  for (let i = 0; i < length; i++) padded[i + HALF] = x[i]
  const frames = Math.floor((padded.length - N) / HOP) + 1
  const data = new Float32Array(2 * HALF * frames)
  const re = new Float64Array(N)
  const im = new Float64Array(N)
  for (let f = 0; f < frames; f++) {
    const off = f * HOP
    for (let k = 0; k < N; k++) {
      re[k] = padded[off + k] * window[k]
      im[k] = 0
    }
    fft(re, im)
    for (let k = 1; k <= HALF; k++) {
      data[(k - 1) * frames + f] = re[k]
      data[HALF * frames + (k - 1) * frames + f] = im[k]
    }
  }
  return { data, frames }
}

/** Apply the complex ratio mask and overlap-add back to `length` samples. */
export function modvcOutput(data, mask, frames, length) {
  const specRe = new Float64Array((HALF + 1) * frames)
  const specIm = new Float64Array((HALF + 1) * frames)
  const plane = HALF * frames
  for (let k = 1; k <= HALF; k++) {
    const b = (k - 1) * frames
    for (let f = 0; f < frames; f++) {
      const mr = mask[b + f]
      const mi = mask[plane + b + f]
      const sr = data[b + f]
      const si = data[plane + b + f]
      specRe[k * frames + f] = sr * mr - si * mi
      specIm[k * frames + f] = sr * mi + si * mr
    }
  }
  // Bin 0 and Nyquist are zero: they are filled by conjugate symmetry below.

  const acc = new Float64Array(length + N)
  const denom = new Float64Array(length + N)
  const re = new Float64Array(N)
  const im = new Float64Array(N)
  for (let f = 0; f < frames; f++) {
    for (let k = 0; k <= HALF; k++) {
      re[k] = specRe[k * frames + f]
      im[k] = specIm[k * frames + f]
    }
    for (let k = HALF + 1; k < N; k++) {
      re[k] = specRe[(N - k) * frames + f]
      im[k] = -specIm[(N - k) * frames + f]
    }
    ifft(re, im)
    const start = f * HOP - HALF
    for (let k = 0; k < N; k++) {
      const at = start + k
      if (at < 0 || at >= acc.length) continue
      const w = window[k]
      acc[at] += re[k] * w
      denom[at] += w * w
    }
  }
  const out = new Float32Array(length)
  for (let i = 0; i < length; i++) {
    out[i] = acc[i] / Math.max(1e-9, denom[i])
  }
  return out
}
