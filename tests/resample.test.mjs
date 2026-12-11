import assert from 'assert'
import { resampleAt } from '../src/resample.mjs'

export async function testResampleRoundTrip() {
  const src = new Float32Array(48000)
  for (let i = 0; i < src.length; i++) src[i] = Math.sin(2 * Math.PI * 1000 * i / 48000)
  const mid = resampleAt(src, 48000, 44100, 0, 44100)
  assert.equal(mid.length, 44100)
  const back = resampleAt(mid, 44100, 48000, 0, 48000)
  assert.equal(back.length, 48000)
  let max = 0
  for (let i = 1000; i < back.length - 1000; i++) max = Math.max(max, Math.abs(back[i]))
  assert.ok(max > 0.85 && max < 1.05, `tone amplitude ${max}`)
}
