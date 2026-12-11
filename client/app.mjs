import { createEnhancer, enhanceSupported, prepareEnhance, peakOf } from '../src/browser.mjs'
import { decodeWav, encodeWav } from '../src/wav.mjs'
import { resampleAt } from '../src/resample.mjs'
import { CONFIG } from './config.mjs'

const RATE = 48000
const $ = (id) => document.getElementById(id)

// --- loading visualization -------------------------------------------------
const wave = $('wave')
for (let i = 0; i < 44; i++) {
  const bar = document.createElement('i')
  bar.style.height = `${10 + Math.round(Math.random() * 58)}px`
  bar.style.animationDelay = `${(Math.random() * -0.9).toFixed(2)}s`
  bar.style.animationDuration = `${(0.55 + Math.random() * 0.8).toFixed(2)}s`
  wave.appendChild(bar)
}

function busy(phase, detail = 'Preparing local inference') {
  $('loader').classList.remove('hidden')
  $('phase').textContent = phase
  $('detail').textContent = detail
  $('bar').style.width = '0%'
  $('pct').textContent = '0%'
  wave.style.opacity = '1'
}
function idle() {
  $('loader').classList.add('hidden')
}
function setPhase(text) { $('phase').textContent = text }
function progress(done, total, unit = 'bytes') {
  const pct = total > 0 ? Math.min(100, (done / total) * 100) : 0
  $('bar').style.width = `${pct.toFixed(1)}%`
  $('pct').textContent = `${Math.round(pct)}%`
  if (unit === 'bytes') {
    $('detail').textContent = `${(done / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`
  } else {
    $('detail').textContent = `${(done / RATE).toFixed(1)} / ${(total / RATE).toFixed(1)} s of audio`
  }
}

const ready = await enhanceSupported()
$('backend').textContent = ready
  ? 'WEBGPU READY · INFERENCE STAYS ON THIS DEVICE'
  : 'WEBGPU UNAVAILABLE — ENHANCEMENT WILL FAIL'
$('sample').disabled = !ready
$('pick').disabled = !ready

function showBefore(samples) {
  $('before').src = URL.createObjectURL(new Blob([encodeWav(samples, RATE)], { type: 'audio/wav' }))
}
function showAfter(samples) {
  const wav = encodeWav(samples, RATE)
  $('after').src = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }))
  $('download').innerHTML = `<a href="${$('after').src}" download="voicefixer-enhanced.wav">Download enhanced WAV ↓</a>`
}

async function to48k(fileBytes) {
  let audio, sr
  try {
    ({ audio, sampleRate: sr } = decodeWav(fileBytes))
  } catch {
    const ctx = new AudioContext()
    const decoded = await ctx.decodeAudioData(fileBytes.slice(0))
    audio = decoded.getChannelData(0)
    sr = decoded.sampleRate
  }
  if (sr === RATE) return new Float32Array(audio)
  return resampleAt(new Float32Array(audio), sr, RATE, 0, Math.round(audio.length * RATE / sr))
}

async function run(bytes, label) {
  $('sample').disabled = true
  $('pick').disabled = true
  $('players').classList.add('hidden') // never show stale or half-finished audio
  try {
    busy('Decoding audio')
    const x = await to48k(bytes)

    busy('Downloading model', 'First run caches ~224 MB')
    await prepareEnhance({
      ortUrl: CONFIG.ortUrl ?? undefined,
      assetBase: CONFIG.assetBase ?? undefined,
      onPhase: setPhase,
      onProgress: (done, total) => progress(done, total, 'bytes'),
    })

    busy('Enhancing speech')
    const enhancer = await createEnhancer({
      peak: peakOf(x),
      ortUrl: CONFIG.ortUrl ?? undefined,
      assetBase: CONFIG.assetBase ?? undefined,
      onPhase: setPhase,
    })
    const pieces = []
    const step = Math.round(0.25 * RATE)
    const total = x.length
    for (let i = 0; i < total; i += step) {
      const part = x.subarray(i, Math.min(i + step, total))
      const out = await enhancer.push(part)
      if (out.length) pieces.push(out)
      progress(Math.min(i + step, total), total, 'samples')
    }
    const tail = await enhancer.flush()
    if (tail.length) pieces.push(tail)
    const y = new Float32Array(pieces.reduce((n, p) => n + p.length, 0))
    let off = 0
    for (const p of pieces) { y.set(p, off); off += p.length }

    showBefore(x)
    showAfter(y)
    $('players').classList.remove('hidden')
    $('phase').textContent = `Done · ${label}`
    $('detail').textContent = `${y.length} samples @ 48 kHz`
    $('pct').textContent = '100%'
    $('bar').style.width = '100%'
    wave.style.opacity = '0.25'
  } catch (err) {
    $('phase').textContent = 'Error'
    $('detail').textContent = err.message
    console.error(err)
  } finally {
    $('sample').disabled = !ready
    $('pick').disabled = !ready
  }
}

$('sample').onclick = async () => {
  busy('Fetching sample', 'Sean · Kecil TTS')
  const res = await fetch(new URL('../samples/sean-degraded.wav', import.meta.url))
  if (!res.ok) { $('detail').textContent = `Sample fetch failed: ${res.status}`; return }
  await run(await res.arrayBuffer(), 'Sean sample')
}
$('pick').onclick = () => $('file').click()
$('file').onchange = async (e) => {
  const f = e.target.files[0]
  if (f) await run(await f.arrayBuffer(), f.name)
}
