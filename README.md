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

On Windows, double-click `start.bat` to launch the server and open the page. There
is one page with a header status indicator; the model starts loading as soon as
the page opens:

- `/` — the app (needs WebGPU); redirects to `/client/index.html`
- Live microphone mode is parked in `client/live-mode.mjs` (not loaded by the page)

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

## Streaming filter

VoiceFixer is non-causal and generative: it re-synthesises each 3 s window, so
it cannot run sample-by-sample. `src/stream-filter.mjs` therefore implements a
**lookahead streaming filter**: audio flows continuously, the filter holds a
fixed window of future audio, and output is emitted with constant delay.

```js
import { createStreamFilter } from './src/stream-filter.mjs'

const filter = createStreamFilter({
  runChunk: (x) => session.run(x),   // one 3 s window at 44.1 kHz
  blockSeconds: 0.25,
  onStats: ({ buffered, latencySeconds }) => console.log(latencySeconds),
})

for (const block of micBlocks) write(await filter.push(block))
write(await filter.flush())
```

Properties, measured by `tests/stream-filter.test.mjs`:

- output starts after one full window (≥ 3 s, typically ~3.5 s)
- steady-state latency stays bounded (3–6 s), it does not grow
- never emits more samples than it received; `flush()` returns the tail
- gain is tracked adaptively and locked after ~1 s, so a stream can start
  without knowing the whole file's peak (pass `peak` to pin it)

Browser demo: the live filter lives in `client/live-mode.mjs` and is **not**
loaded by the page. Import `startLive`/`stopLive` and render the `#start`,
`#stop`, `#level`, `#lat`, `#buf`, `#chunks`, `#rtf` elements to bring it back.
**Headphones required** (feedback), and expect ~3.5 s of delay: it is a lookahead
filter, not a call denoiser.

For sub-100 ms live denoising you need a causal model — DeepFilterNet — not
VoiceFixer.

## DeepFilterNet 2/3 backend

DeepFilterNet needs `torchaudio`, which does not ship a wheel for every torch
release, so it runs in its own venv:

```bash
python -m venv .venv-dfn
.venv-dfn/Scripts/pip install torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv-dfn/Scripts/pip install deepfilternet

.venv-dfn/Scripts/python scripts/dfn-enhance.py --model 3
.venv-dfn/Scripts/python scripts/dfn-enhance.py --model 2 --input samples/sean-degraded.wav
```

`--model 3` uses the bundled DeepFilterNet3 weights. `--model 2` needs a DFN2
checkpoint directory (`--model-dir`), because the package only ships DFN3.

Both backends write a WAV next to the input and print the same spectral stats,
so you can compare VoiceFixer against DeepFilterNet on the same sample.

Measured on the Sean sample (`python scripts/compare-backends.py`):

| Backend | Peak | RMS | Centroid | >6 kHz energy | Infer 2.25 s |
| --- | --- | --- | --- | --- | --- |
| degraded (input) | 1.00 | −15.1 dB | 3195 Hz | 2.74% | — |
| VoiceFixer batch | 0.93 | −17.2 dB | 1488 Hz | 0.02% | 4.5 s |
| VoiceFixer stream | 0.93 | −17.2 dB | 1488 Hz | 0.02% | 3.3 s |
| DeepFilterNet2 | 0.99 | −16.5 dB | 1189 Hz | 0.00% | 0.17 s |
| DeepFilterNet3 | 1.00 | −15.8 dB | 1236 Hz | 0.00% | 0.30 s |

VoiceFixer regenerates the most band content (its centroid drops furthest),
DeepFilterNet is ~10–25× faster and causal, which is why it is the right choice
for live audio.

## Standalone on a static host (Chrome only)

Everything except the "serve the files" step runs in the browser: no Python, no
Node, no server-side inference. Build a self-contained bundle:

```bash
node scripts/build-static.mjs                 # runtime bundled, weights from CDN
node scripts/build-static.mjs --with-weights  # + 234 MB checkpoint inside dist/
python -m http.server 8124 --directory dist   # or any static host
```

`dist/` contains only static files: `client/`, `src/`, `samples/`, `LICENSE/`,
and `vendor/` with a pinned ONNX Runtime build (the `.wasm` is 24 MB and must be
served as `application/wasm`).

Deploy by copying `dist/` to GitHub Pages, Cloudflare Pages, Netlify or S3.

**Why it must be served over http(s):** WebGPU, ES modules, `AudioWorklet` and
`getUserMedia` all require a secure context. `http://localhost` counts as
secure; opening the files with `file://` does not work.

**Weights size:** 234 MB is over GitHub Pages' 100 MB per-file limit, so either
keep `--with-weights` off and serve the checkpoint from a CDN, or host it on
Cloudflare R2 / S3 (both send permissive CORS).

**Browser support:** Chrome/Edge 113+ for WebGPU. Firefox and Safari WebGPU
support is partial, and the filter falls back to an error rather than silently
degrading.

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
