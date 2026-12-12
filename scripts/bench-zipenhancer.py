#!/usr/bin/env python3
"""Run ZipEnhancer + dereverb, with the magnitude convention the model expects.

ZipEnhancer's documented inference uses sqrt-compressed magnitude, so that is
tried first here.
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
import soundfile as sf
from scipy.signal import resample_poly, istft, stft

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
CACHE = ROOT / "bench" / ".models"
RATE = 48000
ZIP_URL = "https://huggingface.co/PatiPix/ZipEnhancer-ONNX/resolve/main/zipenhancer.onnx"


def fetch(url: str, name: str) -> bytes:
    p = CACHE / f"{name}.onnx"
    if p.exists():
        return p.read_bytes()
    r = requests.get(url, timeout=900)
    r.raise_for_status()
    p.write_bytes(r.content)
    return r.content


def p90(a):
    r = np.array([float(np.sqrt(np.mean(a[i:i + 2048] ** 2)) + 1e-12)
                  for i in range(0, len(a) - 2048, 2048)])
    return float(np.percentile(r, 90)) if len(r) else 1e-9


def level_match(ref, y):
    g = float(np.clip(p90(ref) / p90(y), 0.2, 8.0))
    y = y * g
    return np.where(np.abs(y) > 0.85,
                    np.sign(y) * (0.85 + 0.13 * np.tanh((np.abs(y) - 0.85) / 0.13)), y).astype(np.float32)


def stats(y, rate=RATE):
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / rate)
    total = float(np.sum(spec ** 2)) + 1e-12
    return (float(np.abs(y).max()),
            20 * np.log10(float(np.sqrt(np.mean(y ** 2))) + 1e-9),
            int(np.sum(spec * f) / (np.sum(spec) + 1e-12)),
            float(np.sum(spec[f > 6000] ** 2)) / total * 100)


x, sr = sf.read(ROOT / "client" / "assets" / "demo-before.wav", dtype="float32")
x = np.asarray(x, dtype=np.float32)
x16 = resample_poly(x, 16000, 48000).astype(np.float32)

sess = ort.InferenceSession(fetch(ZIP_URL, "zipenhancer"), providers=["CPUExecutionProvider"])
n_fft, hop = 400, 100
_, _, Z = stft(x16, fs=16000, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
mag = np.abs(Z).astype(np.float32)
pha = np.angle(Z).astype(np.float32)

for label, inp, post in (
    ("sqrt", np.sqrt(mag), lambda a: np.maximum(a, 0) ** 2),
    ("mag", mag, lambda a: np.maximum(a, 0)),
    ("log", np.log(mag + 1e-6), lambda a: np.exp(np.clip(a, -20, 20))),
):
    amp, ph = sess.run(None, {"noisy_mag": inp[None], "noisy_pha": pha[None]})
    spec = post(amp[0]) * np.exp(1j * ph[0])
    _, y16 = istft(spec, fs=16000, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    y = resample_poly(np.asarray(y16, dtype=np.float32), 48000, 16000).astype(np.float32)
    y = y[: len(x)]
    pk, rms, cent, hi = stats(y)
    print(f"zipenhancer/{label:5s}: peak {pk:5.2f} rms {rms:6.1f} centroid {cent:6d} >6k {hi:5.2f}%")
    sf.write(OUT / f"zipenhancer-{label}.wav", level_match(x, y), RATE, subtype="PCM_16")
