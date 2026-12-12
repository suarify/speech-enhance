"""Run the raw ONNX BWE exports (HiFiGAN-BWE, AP-BWE) on the demo take."""
import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
import soundfile as sf
from scipy.signal import resample_poly, istft, stft

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
OUT.mkdir(parents=True, exist_ok=True)
RATE = 48000

URLS = {
    "hifiganbwe": "https://huggingface.co/AudioSRonnx/hifiganbwe/resolve/main/hifiganbwe_wavenet.onnx",
    "apbwe": "https://huggingface.co/AudioSRonnx/apbwe/resolve/main/apbwe.onnx",
}
CACHE = ROOT / "bench" / ".models"
CACHE.mkdir(parents=True, exist_ok=True)


def fetch(name: str) -> bytes:
    p = CACHE / f"{name}.onnx"
    if p.exists():
        return p.read_bytes()
    r = requests.get(URLS[name], timeout=600)
    r.raise_for_status()
    p.write_bytes(r.content)
    return r.content


def stats(y: np.ndarray) -> str:
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / RATE)
    total = float(np.sum(spec ** 2)) + 1e-12
    return (f"peak {float(np.abs(y).max()):.2f} rms "
            f"{20*np.log10(float(np.sqrt(np.mean(y**2)))+1e-9):6.1f} dB "
            f"centroid {int(np.sum(spec*f)/(np.sum(spec)+1e-12)):6d} "
            f">6k {float(np.sum(spec[f>6000]**2))/total*100:5.2f}%")


def level_match(ref: np.ndarray, y: np.ndarray) -> np.ndarray:
    def p90(a):
        r = np.array([float(np.sqrt(np.mean(a[i:i+2048]**2)) + 1e-12)
                      for i in range(0, len(a) - 2048, 2048)])
        return float(np.percentile(r, 90)) if len(r) else 1e-9
    g = float(np.clip(p90(ref) / p90(y), 0.2, 8.0))
    y = y * g
    return np.where(np.abs(y) > 0.85,
                    np.sign(y) * (0.85 + 0.13 * np.tanh((np.abs(y) - 0.85) / 0.13)), y).astype(np.float32)


x, sr = sf.read(ROOT / "client" / "assets" / "demo-before.wav", dtype="float32")
x = np.asarray(x, dtype=np.float32)

# ---- HiFiGAN-BWE: waveform in, waveform out -------------------------------
try:
    sess = ort.InferenceSession(fetch("hifiganbwe"),
                                providers=["CPUExecutionProvider"])
    inp = np.asarray(x, dtype=np.float32)[None, None, :]
    out = sess.run(None, {"audio": inp})[0].reshape(-1)
    n = min(len(out), len(x))
    y = out[:n]
    sf.write(OUT / "hifiganbwe.wav", level_match(x, y), RATE, subtype="PCM_16")
    print(f"hifiganbwe : {stats(y)}")
except Exception as exc:
    print("hifiganbwe failed:", exc)

# ---- AP-BWE: log magnitude + phase -> wideband ----------------------------
try:
    sess = ort.InferenceSession(fetch("apbwe"), providers=["CPUExecutionProvider"])
    n_fft, hop = 1024, 256
    _, _, Z = stft(x, fs=RATE, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    log_amp = np.log(np.abs(Z) + 1e-6).astype(np.float32)[None]
    pha = np.angle(Z).astype(np.float32)[None]
    la, ph = sess.run(None, {"log_amp": log_amp, "pha": pha})
    mag = np.exp(la[0])
    spec = mag * np.exp(1j * ph[0])
    _, y = istft(spec, fs=RATE, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    y = np.asarray(y, dtype=np.float32)
    n = min(len(y), len(x))
    y = y[:n]
    sf.write(OUT / "apbwe.wav", level_match(x, y), RATE, subtype="PCM_16")
    print(f"apbwe      : {stats(y)}")
except Exception as exc:
    print("apbwe failed:", exc)
