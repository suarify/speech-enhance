"""Probe ModVC input gain and repeated passes on the same degraded take."""
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
MODEL = ROOT / "client" / "assets" / "modvc_denoiser.onnx"
RATE = 48000
N, HOP = 512, 128
W = np.hanning(513)[:-1]


def stft(x):
    p = np.pad(x, (256, 256))
    fr = np.lib.stride_tricks.sliding_window_view(p, N)[::HOP]
    return np.fft.rfft(fr * W, axis=1).T


def istft(S, length):
    full = np.zeros((N, S.shape[1]), dtype=np.complex64)
    full[:257] = S
    for k in range(1, 256):
        full[N - k] = np.conj(S[k])
    tf = np.fft.ifft(full, axis=0).real
    acc = np.zeros(length + N)
    den = np.zeros(length + N)
    for f in range(S.shape[1]):
        at = f * HOP - 256
        lo, hi = max(0, -at), min(N, length - at)
        acc[at + lo:at + hi] += tf[lo:hi, f] * W[lo:hi]
        den[at + lo:at + hi] += W[lo:hi] ** 2
    return (acc[:length] / np.maximum(den[:length], 1e-9)).astype(np.float32)


def denoise(sess, x):
    S = stft(x)
    mask = sess.run(None, {"stft_in": np.stack([S.real[1:257], S.imag[1:257]])[None].astype(np.float32)})[0][0]
    spec = np.zeros_like(S)
    spec[1:257] = S[1:257] * (mask[0] + 1j * mask[1])
    return istft(spec, len(x))


def p90(a, n=2048):
    r = np.array([np.sqrt(np.mean(a[i:i + n] ** 2)) + 1e-12 for i in range(0, len(a) - n, n)])
    return float(np.percentile(r, 90))


def level_match(ref, y):
    g = float(np.clip(p90(ref) / p90(y), 0.2, 8.0))
    y = y * g
    return np.where(np.abs(y) > 0.85, np.sign(y) * (0.85 + 0.13 * np.tanh((np.abs(y) - 0.85) / 0.13)), y).astype(np.float32)


def stats(y, rate=RATE):
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / rate)
    total = float(np.sum(spec ** 2)) + 1e-12
    r = np.array([np.sqrt(np.mean(y[i:i + 2048] ** 2)) + 1e-9 for i in range(0, len(y) - 2048, 2048)])
    floor = 20 * np.log10(float(np.percentile(r, 10)))
    return (int(np.sum(spec * f) / (np.sum(spec) + 1e-12)),
            float(np.sum(spec[f > 6000] ** 2)) / total * 100,
            floor, float(np.abs(y).max()))


x, sr = sf.read(ROOT / "client" / "assets" / "demo-before.wav", dtype="float32")
x = np.asarray(x, dtype=np.float32)
x16 = resample_poly(x, 1000, 3000).astype(np.float32)
so = ort.SessionOptions()
so.log_severity_level = 3
so.intra_op_num_threads = 4
sess = ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])

base = p90(x16)
for label, gain in (("g1", 1.0), ("g3", 3.0), ("g10", 10.0), ("gnorm", 0.8 / base)):
    y = np.clip(x16 * gain, -1, 1).astype(np.float32)
    t0 = time.time()
    y = denoise(sess, y) / gain
    dt = time.time() - t0
    cent, hi, floor, pk = stats(resample_poly(y, 3, 1)[: len(x)])
    print(f"{label:6s} {dt:5.2f}s  centroid {cent:6d}  >6k {hi:5.2f}%  floor {floor:6.1f} dB  peak {pk:5.2f}")
    sf.write(OUT / f"modvc-{label}.wav", level_match(x, resample_poly(y, 3, 1)[: len(x)]), RATE, subtype="PCM_16")

# Repeated passes at normal gain.
y = x16.copy()
t0 = time.time()
for i in range(1, 4):
    y = denoise(sess, y)
    z = resample_poly(y, 3, 1)[: len(x)]
    cent, hi, floor, pk = stats(z)
    print(f"pass{i} {time.time()-t0:5.2f}s  centroid {cent:6d}  >6k {hi:5.2f}%  floor {floor:6.1f} dB  peak {pk:5.2f}")
    sf.write(OUT / f"modvc-pass{i}.wav", level_match(x, z), RATE, subtype="PCM_16")
