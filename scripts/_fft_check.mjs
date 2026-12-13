import fs from 'node:fs'
import { modvcInput, modvcOutput } from '../src/fft.mjs'

const ref = JSON.parse(fs.readFileSync('bench/.fft-ref.json', 'utf8'))
const x = Float32Array.from(ref.x)
const { data, frames } = modvcInput(x)
console.log('frames', frames, 'expected', ref.frames)

let maxRe = 0
for (let k = 1; k <= 256; k++) {
  const err = Math.abs(data[(k - 1) * frames] - ref.re[k - 1][0])
  maxRe = Math.max(maxRe, err)
  if (k < 5) console.log('bin', k, 'js', data[(k - 1) * frames].toFixed(4), 'ref', ref.re[k - 1][0].toFixed(4))
}
console.log('max first-frame bin error', maxRe.toFixed(5))

const mask = new Float32Array(2 * 256 * frames)
for (let i = 0; i < 256 * frames; i++) mask[i] = 1
const y = modvcOutput(data, mask, frames, x.length)
let maxY = 0
for (let i = 0; i < x.length; i++) maxY = Math.max(maxY, Math.abs(y[i] - ref.y[i]))
console.log('max reconstruction error vs scipy', maxY.toFixed(5))
