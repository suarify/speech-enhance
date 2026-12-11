# VoiceFixer Web / Node

VoiceFixer speech restoration as an owned npm-style package: the ONNX
checkpoint runs **in the browser on WebGPU** (no WASM, no server inference)
and **in Node/Python on CPU** through ONNX Runtime. The same pure-JavaScript
streaming stitcher is used on both sides.

## Layout

| Path | What |
| --- | --- |
| `src/browser.mjs` | Browser entry: pinned ORT WebGPU build, asset fetch + Cache API |
| `src/node.mjs` | Node entry: `onnxruntime-node` CPU, local checkpoint |
| `src/enhance-core.mjs` | Runtime-independent `enhance()` / `createEnhancer()` API |
| `src/stitch.mjs` | 3 s streaming windows, equal-power crossfade, quiet-seam search, limiter |
| `src/resample.mjs` | Windowed-sinc 48 kHz ↔ 44.1 kHz bridge |
| `src/wav.mjs` | WAV decode/encode, zero dependencies |
| `voicefixer_engine.py` | Python inference engine shared by CLI test and Python server |
| `client/` | Browser UI (file drop or load Sean sample) |
| `server/py/`, `server/node/` | Upload/API servers, `POST /api/enhance` with a raw WAV body |
| `LICENSE/` | MIT code, CC BY 4.0 weights, Kecil TTS and runtime notices |

## Get the checkpoints and sample

```bash
python scripts/fetch-assets.py     # ~234 MB, SHA-256 pinned in scripts/checksums.json
python scripts/make-test-sample.py # builds samples/sean-degraded.wav from the Sean TTS sample
python scripts/test-enhance.py     # runs the checkpoint end to end, writes samples/sean-enhanced.wav
node tests/run.mjs                 # pure-JS DSP unit tests
```

The sample is the published **Sean** voice from Kecil TTS (`Suarify`), band-limited
to 8 kHz, noised at 12 dB SNR, clipped, then resampled to 48 kHz. Compare
`sean-raw48.wav` (clean control), `sean-degraded.wav` (input) and
`sean-enhanced.wav` (restored).

## Use in a browser

Serve this folder over `http://localhost` (WebGPU needs a secure context):

```bash
python server/py/server.py         # http://127.0.0.1:8123
```

On Windows, double-click `start.bat` to launch the server and open the page. Two pages are available:

- `/` — live enhancement app (needs WebGPU)
- `/client/compare.html` — instant A/B listening of the pre-computed Sean WAVs (no GPU needed)

```js
import { enhance, enhanceSupported, prepareEnhance, peakOf } from '/src/browser.mjs'

if (await enhanceSupported()) {
  await prepareEnhance()            // downloads ~224 MB once, cached afterwards
  const out = await enhance(samples48k, { peak: peakOf(samples48k) })
}
```

Streaming, when the whole input's peak is known up front (the model is
level-sensitive):

```js
import { createEnhancer, peakOf } from '/src/browser.mjs'
const e = await createEnhancer({ peak: peakOf(allSamples) })
for (const chunk of chunks) write(await e.push(chunk))
write(await e.flush())
```

The browser loads a **pinned** `onnxruntime-web@1.23.2` WebGPU bundle from a
CDN rather than bundling it; pass `ortUrl` to self-host the same file, and
`assetBase` to self-host `chunk_3s_w16.onnx` + `chunk_3s_w16_weights.bin`.

## Use in Node

Node needs `onnxruntime-node` (`npm install`) and a Node version with the
`node:` built-in prefix (>= 18, recommended 20+), on a **64-bit** platform —
`onnxruntime-node` does not ship a 32-bit Windows binary. (This workspace's
Node is ia32, so the Node inference path is validated by code/API checks but
cannot run locally; the Python server provides the same API.)

```js
import { enhance, enhanceSupported } from './src/node.mjs'
if (await enhanceSupported()) {
  const out = await enhance(samples48k)   // checkpoint read from ./checkpoints/
}
```

## Upload / API

```bash
python server/py/server.py 8123   # or: node server/node/server.mjs 8124
curl -X POST --data-binary @samples/sean-degraded.wav \
     -H 'Content-Type: audio/wav' \
     http://127.0.0.1:8123/api/enhance -o samples/api-enhanced.wav
```

`GET /api/health` reports backend status. Both servers serve the browser client
at `/`.

## Limits

- Enhancement is **not low-latency**: 3 s windows with overlap, ~3 s+ latency.
  Use a dedicated WASM denoiser for live calls; this package targets files and
  chunked post-processing.
- 48 kHz mono in and out; other rates are resampled on the client/server side.
- `createEnhancer()` needs the whole stream's peak up front for gain matching.
- The first WebGPU run autotunes; `prepareEnhance()` warms it up on silence.
- The checkpoint is CC BY 4.0, not MIT. The Kecil TTS sample is synthetic
  speech. Attribution and full texts are in `LICENSE/THIRD_PARTY_NOTICES.md`.
