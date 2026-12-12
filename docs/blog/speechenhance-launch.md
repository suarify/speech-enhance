# SpeechEnhance: studio-clean voice, running entirely in your browser

**Published draft for blog.suarify.my**

Someone records a voice note on a busy Kuala Lumpur street at dusk. Traffic, scooters, a horn, a bit of rain. The words are fine, the recording is not.

That is the moment most audio tools ask you to upload the file to a server. SpeechEnhance does not. It runs the restoration model on your own machine, inside the browser tab.

Try it: https://speech-enhance.suarify.my

## What it does

SpeechEnhance takes a rough voice recording and returns a clean one:

- removes broadband noise and street hiss
- reduces room echo and reverberation
- repairs clipped, over-driven takes
- extends narrow-band audio back to full-band 48 kHz

The output is a plain 48 kHz mono WAV, ready for a podcast editor.

The demo on the site is a 17 second Bahasa Melayu voice note recorded on a noisy street, restored in one pass. You can flip between the original and the enhanced version while it plays.

## Why offline matters

Two reasons, and neither is marketing.

**Privacy.** In offline mode the audio never leaves the device. There is no upload, no account, no per-minute fee. For call recordings, interviews, or anything under PDPA obligations, that is the difference between a tool you can use and a tool you cannot.

**Cost.** Running a speech restoration model server-side is not free. We measured a 4 vCPU box doing it: about 2 seconds of compute for every 2.25 seconds of audio. Concurrency made it worse, not better, because ONNX Runtime already uses every core per request. A free, unlimited, cloud-hosted version of this would not survive a busy afternoon. Client-side inference has no marginal cost at all, so the tool can genuinely stay free.

## How it works

The model is VoiceFixer, exported to ONNX and packaged for the web.

- **WebGPU** when the browser and GPU support it. On a laptop that means a couple of seconds of download, then a few seconds per minute of audio.
- **WebAssembly** as the fallback, for browsers without WebGPU. Slower, but it works, including on phones.
- **Cloud mode** for devices that can do neither. Same model, our server, gated by an access password.

VoiceFixer is a generative, non-causal model: it rebuilds speech in fixed 3 second windows. That shapes everything downstream. Windows overlap and are crossfaded at the quietest point of the input, so seams land between words rather than mid-syllable. The first inference after loading is the slow one, because the runtime compiles its kernels; after that it is fast.

A detail we had to get right: the model regenerates phase, so a restored file correlates *negatively* with the input at sample level even when it is correct. Our quality check compares energy envelopes instead, which scores 0.989 on a good run. Without that, a perfectly good result looks broken.

## What it is not

It is not real-time. Three second windows mean a live microphone path adds roughly 3.5 seconds of lookahead, which is fine for recording and useless for a phone call. For live denoising you want a causal model, not this one.

It is also not magic on already-clean audio. Restoration resynthesises speech, so running it on a studio take softens detail. Use it on audio that actually needs it.

On a slow phone CPU, the first load can take a minute or two. That is ONNX Runtime compiling for that device, not a stalled download. The interface now says so with an elapsed timer instead of a bar that sits still.

## Free, and open

The site is free to use: no sign-up, no watermark, no file limits in offline mode. The source is public, so you can run your own copy:

https://github.com/suarify/speech-enhance

Self-hosting removes even the cloud password: your machine, your model, your rules.

Model weights are VoiceFixer by Haohe Liu et al., licensed CC BY 4.0. Attribution and notices ship with the source.

## Try it

Open https://speech-enhance.suarify.my, press **use sample audio**, or drop your own recording in. Flip the **Enhanced speech** switch and listen to the same moment twice.

If you need cloud access on a device that cannot run the model locally, or you want this embedded in your own product, talk to us at suarify.my.
