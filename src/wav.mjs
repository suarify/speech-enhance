/** Minimal PCM WAV reader/writer. Browser and Node safe (no node imports). */

function view(buf) {
  if (buf instanceof ArrayBuffer) return new DataView(buf)
  return new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
}

function fourcc(v, offset) {
  return String.fromCharCode(v.getUint8(offset), v.getUint8(offset + 1), v.getUint8(offset + 2), v.getUint8(offset + 3))
}

function findChunk(v, name, from = 12) {
  for (let p = from; p + 8 <= v.byteLength;) {
    const id = fourcc(v, p)
    const size = v.getUint32(p + 4, true)
    if (id === name) return { data: p + 8, size }
    p += 8 + size + (size & 1)
  }
  return null
}

/**
 * Decode WAV bytes to { audio, sampleRate }.
 *
 * Multi-channel files are reduced to the channel with the most energy rather
 * than channel 0: a voice can sit on one channel only (or channels can be
 * out of phase, where averaging would cancel the voice to silence).
 */
export function decodeWav(bytes) {
  const v = view(bytes)
  if (fourcc(v, 0) !== 'RIFF' || fourcc(v, 8) !== 'WAVE') throw new Error('not a WAV file')
  const fmt = findChunk(v, 'fmt ')
  const data = findChunk(v, 'data')
  if (!fmt || !data) throw new Error('WAV is missing fmt or data chunk')
  const format = v.getUint16(fmt.data, true)
  const channels = v.getUint16(fmt.data + 2, true)
  const sampleRate = v.getUint32(fmt.data + 4, true)
  const bits = v.getUint16(fmt.data + 14, true)
  const bytesPerSample = bits / 8
  const frames = Math.floor(data.size / (channels * bytesPerSample))
  const off = data.data

  if (channels < 1) throw new Error('WAV has no channels')
  if (!((format === 1 && [16, 24, 32].includes(bits)) || (format === 3 && bits === 32))) {
    throw new Error(`unsupported WAV format=${format} bits=${bits}`)
  }

  const read = (frame, ch) => {
    const p = off + (frame * channels + ch) * bytesPerSample
    if (format === 3) return v.getFloat32(p, true)
    if (bits === 16) return v.getInt16(p, true) / 32768
    if (bits === 32) return v.getInt32(p, true) / 2147483648
    let x = v.getUint8(p) | (v.getUint8(p + 1) << 8) | (v.getUint8(p + 2) << 16)
    if (x & 0x800000) x |= ~0xffffff
    return x / 8388608
  }

  if (channels === 1) {
    const out = new Float32Array(frames)
    for (let i = 0; i < frames; i++) out[i] = read(i, 0)
    return { audio: out, sampleRate, channel: 0 }
  }

  // Pick the loudest channel.
  let best = 0
  let bestEnergy = -1
  for (let ch = 0; ch < channels; ch++) {
    let energy = 0
    for (let i = 0; i < frames; i++) {
      const s = read(i, ch)
      energy += s * s
    }
    if (energy > bestEnergy) { bestEnergy = energy; best = ch }
  }
  const out = new Float32Array(frames)
  for (let i = 0; i < frames; i++) out[i] = read(i, best)
  return { audio: out, sampleRate, channel: best }
}

/** Encode mono Float32 PCM as a 16-bit WAV ArrayBuffer. */
export function encodeWav(samples, sampleRate) {
  const n = samples.length
  const buf = new ArrayBuffer(44 + n * 2)
  const v = new DataView(buf)
  const str = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)) }
  str(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); str(8, 'WAVE')
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true)
  v.setUint16(22, 1, true); v.setUint32(24, sampleRate, true)
  v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  str(36, 'data'); v.setUint32(40, n * 2, true)
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    v.setInt16(44 + i * 2, s < 0 ? s * 32768 : s * 32767, true)
  }
  return buf
}
