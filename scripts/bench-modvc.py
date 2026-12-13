"""Bench ModVC denoiser ONNX (16 kHz complex ratio mask, 512/128 STFT)."""
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import requests
import soundfile as sf
from scipy.signal import istft, resample_poly, stft

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
CACHE = ROOT / "bench" / ".models"
URL = "https://huggingface.co/ashesh997/modvc-speech-denoiser/resolve/main/modvc_denoiser.onnx"
RATE = 48000


def fetch():
    p = CACHE / "modvc_denoiser.onnx"
    if not p.exists():
        r = requests.get(URL, timeout=900)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p.read_bytes()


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
x16 = resample_poly(x, 1000, 3000).astype(np.float32)  # 48k -> 16k

so = ort.SessionOptions()
so.log_severity_level = 3
so.intra_op_num_threads = 4
sess = ort.InferenceSession(fetch(), so, providers=["CPUExecutionProvider"])

_, _, Z = stft(x16, fs=16000, nperseg=512, noverlap=384, boundary="zeros", padded=True)
t0 = time.time()
mask = sess.run(None, {"stft_in": np.stack([Z.real[:-1], Z.imag[:-1]])[None].astype(np.float32)})[0][0]
dt = time.time() - t0
spec = np.zeros_like(Z)
spec[:-1] = (Z[:-1].real + 1j * Z[:-1].imag) * (mask[0] + 1j * mask[1])
spec[-1] = Z[-1]
_, y16 = istft(spec, fs=16000, nperseg=512, noverlap=384, boundary="zeros")
y = resample_poly(np.asarray(y16[: len(x16)], dtype=np.float32), 3, 1).astype(np.float32)
y = y[: len(x)]
pk, rms, cent, hi = stats(y)
print(f"modvc-denoiser: {dt:5.2f}s  peak {pk:5.2f} rms {rms:6.1f} centroid {cent:6d} >6k {hi:5.2f}%")
sf.write(OUT / "modvc.wav", level_match(x, y), RATE, subtype="PCM_16")
