import assert from 'assert'
import { createStreamFilter, createGainTracker } from '../src/stream-filter.mjs'
import { CHUNK_OUT, RATE } from '../src/stitch.mjs'

const fakeModel = async (x) => {
  const y = new Float32Array(CHUNK_OUT)
  for (let i = 0; i < y.length; i++) y[i] = 0.2 * Math.sin((i + x.length) * 0.005)
  return y
}

/** Feed `seconds` of audio in 0.25 s blocks; report when output first appears. */
async function drive(seconds) {
  const f = createStreamFilter({ runChunk: fakeModel, blockSeconds: 0.25 })
  const block = RATE / 4
  const input = new Float32Array(block)
  for (let i = 0; i < block; i++) input[i] = 0.15 * Math.sin(2 * Math.PI * 220 * i / RATE)

  let fed = 0
  let produced = 0
  let firstOutputAfter = null
  const latencies = []
  while (fed < Math.round(seconds * RATE)) {
    const piece = await f.push(input)
    fed += block
    produced += piece.length
    if (firstOutputAfter === null && produced > 0) firstOutputAfter = fed / RATE
    if (produced > 0) latencies.push(f.latencySeconds)
  }
  const tail = await f.flush()
  produced += tail.length
  return { f, produced, fed, firstOutputAfter, latencies }
}

export async function testStreamFilterStreams() {
  const { produced, fed, firstOutputAfter } = await drive(12)
  assert.ok(firstOutputAfter !== null, 'emits output for a 12 s stream')
  assert.ok(firstOutputAfter >= 3, `first output needs a full window, got ${firstOutputAfter}s`)
  // Hop is 2.89 s with the tighter fade/margin, so the first output lands at
  // about 6 s. Steady-state latency is checked separately.
  assert.ok(firstOutputAfter < 6.6, `first output should arrive by ~6 s, got ${firstOutputAfter}s`)
  // Lookahead costs ~3 s of samples; never emit more than was fed.
  assert.ok(produced <= fed, `output ${produced} > input ${fed}`)
  assert.ok(produced > fed - 2 * RATE, `output ${produced} lost too much of ${fed}`)
}

export async function testStreamFilterLatencyStaysBounded() {
  const { latencies } = await drive(20)
  const steady = latencies.slice(Math.floor(latencies.length / 2))
  const max = Math.max(...steady)
  assert.ok(max < 6, `steady-state latency ${max}s should stay under 6s`)
  const min = Math.min(...steady)
  assert.ok(min > 2, `latency should be a real lookahead, got ${min}s`)
}

export async function testStreamFilterFiniteOutput() {
  const { produced, fed } = await drive(8)
  assert.ok(produced > 0 && Number.isFinite(produced) && fed > 0)
}

export async function testGainTrackerLocks() {
  const t = createGainTracker({ warmupSamples: 100 })
  let g = 0
  for (let i = 0; i < 4; i++) g = t.update(new Float32Array(50).fill(0.5))
  assert.ok(t.locked, 'locks after warmup')
  assert.ok(Math.abs(g - 1.6) < 1e-6, `gain ${g} should be 0.8/0.5`)
  const before = g
  g = t.update(new Float32Array(10).fill(0.9)) // a louder passage must not move a locked gain
  assert.equal(g, before)
}

export async function testStreamFilterFixedPeak() {
  const f = createStreamFilter({ runChunk: fakeModel, peak: 0.5 })
  await f.push(new Float32Array(RATE))
  assert.ok(Math.abs(f.gain - 1.6) < 1e-6, `fixed-peak gain ${f.gain}`)
}
