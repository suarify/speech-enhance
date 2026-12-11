import assert from 'assert'
import { createStitcher, CHUNK, CHUNK_OUT, RATE } from '../src/stitch.mjs'

const fakeModel = async () => {
  const y = new Float32Array(CHUNK_OUT)
  for (let i = 0; i < y.length; i++) y[i] = 0.3 * Math.sin(i * 0.01)
  return y
}

export async function testStitcherLength() {
  const st = createStitcher({ runChunk: fakeModel, gain: 1, delay: 1000 })
  const input = new Float32Array(RATE * 5) // 5 s, two windows
  for (let i = 0; i < input.length; i++) input[i] = 0.1 * Math.sin(i * 0.02)
  const a = await st.push(input.subarray(0, RATE * 2))
  const b = await st.push(input.subarray(RATE * 2))
  const c = await st.flush()
  const out = new Float32Array(a.length + b.length + c.length)
  out.set(a); out.set(b, a.length); out.set(c, a.length + b.length)
  assert.equal(out.length, input.length)
  assert.ok(st.chunks() >= 2)
  for (let i = 0; i < out.length; i++) assert.ok(Number.isFinite(out[i]))
}

export async function testStitcherWaitsForWindow() {
  const st = createStitcher({ runChunk: fakeModel, gain: 1, delay: 1000 })
  const out = await st.push(new Float32Array(CHUNK - 1))
  assert.equal(out.length, 0)
  assert.equal(st.chunks(), 0)
}

export async function testSoftLimiter() {
  const loud = async () => new Float32Array(CHUNK_OUT).fill(1)
  const st = createStitcher({ runChunk: loud, gain: 1, delay: 1000 })
  const out = await st.push(new Float32Array(CHUNK * 2))
  const tail = await st.flush()
  for (const v of [...out, ...tail]) assert.ok(Math.abs(v) <= 0.94)
}
