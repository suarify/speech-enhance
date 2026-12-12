"""Run ZipEnhancer (16 kHz, denoise+dereverb) and a dereverb mask model."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
import soundfile as sf
from scipy.signal import resample_poly, istft, stft

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
CACHE = ROOT / "bench" / ".models"
CACHE.mkdir(parents=True, exist_ok=True)
RATE = 48000

URLS = {
    "zipenhancer": "https://huggingface.co/PatiPix/ZipEnhancer-ONNX/resolve/main/zipenhancer.onnx",
    "dereverb": "https://huggingface.co/MixDirective/mix-directive-dereverb-onnx/resolve/main/model.onnx",
}


def fetch(name: str) -> bytes:
    p = CACHE / f"{name}.onnx"
    if p.exists():
        return p.read_bytes()
    r = requests.get(URLS[name], timeout=900)
    r.raise_for_status()
    p.write_bytes(r.content)
    return r.content


def stats(y: np.ndarray, rate: int = RATE) -> str:
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / rate)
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

# ---- ZipEnhancer: 16 kHz, magnitude/phase in, magnitude/phase out ----------
for mode in ("mag", "sqrt"):
    try:
        sess = ort.InferenceSession(fetch("zipenhancer"), providers=["CPUExecutionProvider"])
        x16 = resample_poly(x, 16000, 48000).astype(np.float32)
        n_fft, hop = 400, 100
        _, _, Z = stft(x16, fs=16000, nperseg=n_fft, noverlap=n_fft - hop,
                       boundary="zeros", padded=True)
        mag = np.abs(Z).astype(np.float32)
        pha = np.angle(Z).astype(np.float32)
        inp_mag = mag if mode == "mag" else np.sqrt(mag)
        amp, ph = sess.run(None, {"noisy_mag": inp_mag[None], "noisy_pha": pha[None]})
        amp = amp[0]
        ph = ph[0]
        est_mag = amp if mode == "mag" else np.maximum(amp, 0) ** 2
        spec = est_mag * np.exp(1j * ph)
        _, y16 = istft(spec, fs=16000, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
        y16 = np.asarray(y16, dtype=np.float32)
        y = resample_poly(y16, 48000, 16000).astype(np.float32)
        n = min(len(y), len(x))
        y = y[:n]
        sf.write(OUT / f"zipenhancer-{mode}.wav", level_match(x, y), RATE, subtype="PCM_16")
        print(f"zipenhancer({mode}) : {stats(y)}")
    except Exception as exc:
        print(f"zipenhancer({mode}) failed: {exc}")

# ---- dereverb mask: logmag in, mask out ------------------------------------
try:
    sess = ort.InferenceSession(fetch("dereverb"), providers=["CPUExecutionProvider"])
    n_fft, hop = 1024, 256
    _, _, Z = stft(x, fs=RATE, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    logmag = np.log(np.abs(Z) + 1e-6).T.astype(np.float32)[None]  # [1, frames, 513]
    mask = sess.run(None, {"logmag": logmag})[0][0].T
    spec = np.abs(Z) * mask * np.exp(1j * np.angle(Z))
    _, y = istft(spec, fs=RATE, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    y = np.asarray(y, dtype=np.float32)
    n = min(len(y), len(x))
    y = y[:n]
    sf.write(OUT / "dereverb.wav", level_match(x, y), RATE, subtype="PCM_16")
    print(f"dereverb(mask)      : {stats(y)}")
except Exception as exc:
    print("dereverb failed:", exc)
