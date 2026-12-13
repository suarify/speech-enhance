import { fft } from '../src/fft.mjs'

const re = new Float64Array(8)
const im = new Float64Array(8)
re[0] = 1
fft(re, im)
console.log('delta fft', Array.from(re).map(x => x.toFixed(2)).join(' '))

const re2 = new Float64Array(8)
const im2 = new Float64Array(8)
for (let i = 0; i < 8; i++) re2[i] = Math.cos(2 * Math.PI * i / 8)
fft(re2, im2)
console.log('cos fft', Array.from(re2).map(x => x.toFixed(2)).join(' '))
