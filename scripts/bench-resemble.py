"""Bench the ResembleAI denoiser ONNX (1440-frame STFT, 44.1 kHz)."""
from pathlib import Path
import time

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
MODEL = (ROOT / "bench" / ".models" / "resemble-src" / "resemble-denoise-onnx-inference-master"
         / "denoiser.onnx")
RATE = 48000
HOP = 420
NFFT = HOP * 4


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
x44 = resample_poly(x, 147, 160).astype(np.float32)  # 48k -> 44.1k
wav = np.pad(x44, (0, 441))

so = ort.SessionOptions()
so.log_severity_level = 3
so.intra_op_num_threads = 4
sess = ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])

S = librosa.stft(wav[None, :], n_fft=NFFT, hop_length=HOP, win_length=NFFT,
                 window="hann", center=True, pad_mode="reflect")[:, :, :-1]
mag, cos, sin = np.abs(S).astype(np.float32), np.cos(np.angle(S)).astype(np.float32), np.sin(np.angle(S)).astype(np.float32)
t0 = time.time()
omag, ocos, osin = sess.run(None, {"mag": mag, "cos": cos, "sin": sin})
dt = time.time() - t0
spec = omag * ocos + 1j * (omag * osin)
spec = np.pad(spec, ((0, 0), (0, 0), (0, 1)), mode="edge")
y44 = librosa.istft(spec, hop_length=HOP, win_length=NFFT, window="hann",
                    center=True, length=wav.shape[-1])
y44 = np.asarray(y44[0, : len(x44)], dtype=np.float32)
y = resample_poly(y44, 160, 147).astype(np.float32)
y = y[: len(x)]
pk, rms, cent, hi = stats(y)
print(f"resemble-denoise: {dt:5.2f}s  peak {pk:5.2f} rms {rms:6.1f} centroid {cent:6d} >6k {hi:5.2f}%")
sf.write(OUT / "resemble.wav", level_match(x, y), RATE, subtype="PCM_16")
