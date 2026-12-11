# Third-party notices

This project contains original code plus third-party models and reference
architecture. Keep these notices when redistributing.

## Code - MIT

The code in this repository is released under the MIT license, see
[`MIT.txt`](MIT.txt).

Architecture and algorithm references were studied from
[`katana-video/web-denoise`](https://github.com/katana-video/web-denoise),
which is MIT licensed. The code here is an independent implementation; no
source files were copied verbatim. The original VoiceFixer PyTorch repo
[`haoheliu/voicefixer`](https://github.com/haoheliu/voicefixer) is MIT
licensed.

## VoiceFixer checkpoint - CC BY 4.0

The ONNX checkpoint files `chunk_3s_w16.onnx` and
`chunk_3s_w16_weights.bin` are distributed under
[Creative Commons Attribution 4.0 International](CC-BY-4.0.txt).

Attribution:

> VoiceFixer: Toward General Speech Restoration With Neural Vocoder.
> Haohe Liu, Qiuqiang Kong, Qiao Tian, Yan Zhao, DeLiang Wang, Chuanzeng
> Huang, Yuxuan Wang. arXiv:2109.13731, 2021.
> https://github.com/haoheliu/voicefixer

The ONNX export and WebGPU packaging come from the `enhance` subpath of
`katana-video/web-denoise`; their distribution marks this checkpoint
CC BY 4.0. Do not describe these weights as MIT.

## Kecil TTS sample - Apache-2.0 code, CC BY 4.0 weights

The test audio `samples/sean-raw.wav` is the published **Sean** voice sample
from [`suarify/kecil-tts-js`](https://github.com/suarify/kecil-tts-js).

- Package/repository code: [Apache-2.0](Apache-2.0.txt)
- Current model weights: [CC BY 4.0](CC-BY-4.0.txt)
- Embedded G2P lexicon subset: CC BY-SA 4.0 (not redistributed here)

Attribution:

> Kecil TTS - small offline Malay text-to-speech by Suarify.
> https://github.com/suarify/kecil-tts-js
> https://blog.suarify.my/kecil-tts-model-text-to-speech-melayu-8mb/

The sample is synthetic speech. Disclose synthetic speech to listeners.

## ONNX Runtime - MIT

[`onnxruntime-web`](https://github.com/microsoft/onnxruntime) and
`onnxruntime-node` are MIT licensed. The browser client loads a pinned
ORT build from a CDN rather than bundling it, so this repository does not
redistribute the runtime binary. See
<https://github.com/microsoft/onnxruntime/blob/main/LICENSE>.

## Optional denoise backends (not bundled by default)

- DeepFilterNet3 - MIT OR Apache-2.0
  <https://github.com/Rikorose/DeepFilterNet>
- RNNoise - BSD-3-Clause, see [`BSD-3-Clause.txt`](BSD-3-Clause.txt)
  <https://github.com/xiph/rnnoise>
