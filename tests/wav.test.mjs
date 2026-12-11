import assert from 'assert'
import { decodeWav, encodeWav } from '../src/wav.mjs'

function stereoWav(leftPeak, rightPeak, frames = 1000, rate = 48000) {
  const ch = 2
  const buf = new ArrayBuffer(44 + frames * ch * 2)
  const v = new DataView(buf)
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  str(0, 'RIFF'); v.setUint32(4, 36 + frames * ch * 2, true); str(8, 'WAVE')
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, ch, true)
  v.setUint32(24, rate, true); v.setUint32(28, rate * ch * 2, true); v.setUint16(32, ch * 2, true); v.setUint16(34, 16, true)
  str(36, 'data'); v.setUint32(40, frames * ch * 2, true)
  for (let i = 0; i < frames; i++) {
    v.setInt16(44 + i * ch * 2, Math.round(leftPeak * 32767), true)
    v.setInt16(46 + i * ch * 2, Math.round(rightPeak * 32767), true)
  }
  return buf
}

export async function testWavRoundTrip() {
  const n = 24000
  const a = new Float32Array(n)
  for (let i = 0; i < n; i++) a[i] = 0.5 * Math.sin((2 * Math.PI * 300 * i) / 48000)
  const d = decodeWav(encodeWav(a, 48000))
  assert.equal(d.audio.length, n)
  assert.equal(d.sampleRate, 48000)
  let peak = 0
  for (const v of d.audio) peak = Math.max(peak, Math.abs(v))
  assert.ok(peak > 0.45 && peak < 0.55, `peak ${peak}`)
}

export async function testWavPicksLoudestChannel() {
  // Voice only on the right channel: channel 0 is silent.
  const d = decodeWav(stereoWav(0, 0.5))
  assert.equal(d.channel, 1, 'should pick the loudest channel')
  let peak = 0
  for (const v of d.audio) peak = Math.max(peak, Math.abs(v))
  assert.ok(peak > 0.4, `picked channel should carry audio, peak ${peak}`)

  // Voice on the left channel only.
  const e = decodeWav(stereoWav(0.5, 0))
  assert.equal(e.channel, 0)
}
