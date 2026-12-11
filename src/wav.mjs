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

/** Decode a WAV into { audio, sampleRate }. Handles 16/24/32-bit int and 32-bit float. */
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
  const count = Math.floor(data.size / (channels * (bits / 8)))
  const out = new Float32Array(count)
  const off = data.data
  if (format === 3 && bits === 32) {
    for (let i = 0; i < count; i++) out[i] = v.getFloat32(off + i * channels * 4, true)
  } else if (format === 1 && bits === 16) {
    for (let i = 0; i < count; i++) out[i] = v.getInt16(off + i * channels * 2, true) / 32768
  } else if (format === 1 && bits === 24) {
    for (let i = 0; i < count; i++) {
      const p = off + i * channels * 3
      let x = v.getUint8(p) | (v.getUint8(p + 1) << 8) | (v.getUint8(p + 2) << 16)
      if (x & 0x800000) x |= ~0xffffff
      out[i] = x / 8388608
    }
  } else if (format === 1 && bits === 32) {
    for (let i = 0; i < count; i++) out[i] = v.getInt32(off + i * channels * 4, true) / 2147483648
  } else {
    throw new Error(`unsupported WAV format=${format} bits=${bits}`)
  }
  // Downmix to mono; everything downstream is mono.
  if (channels > 1) {
    // Take the first channel: everything downstream is mono voice.
    const mono = new Float32Array(count)
    for (let i = 0; i < count; i++) mono[i] = out[i]
    return { audio: mono, sampleRate }
  }
  return { audio: out, sampleRate }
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
