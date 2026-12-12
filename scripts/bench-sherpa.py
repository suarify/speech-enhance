"""sherpa-onnx denoisers: GTCRN (16 kHz) and DPDFNet2 48 kHz HR."""
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

import sherpa_onnx

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
CACHE = ROOT / "bench" / ".models"
CACHE.mkdir(parents=True, exist_ok=True)

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/"
MODELS = {
    "gtcrn": "gtcrn_simple.onnx",
    "dpdfnet2": "dpdfnet2_48khz_hr.onnx",
}


def fetch(fname: str) -> Path:
    p = CACHE / fname
    if not p.exists():
        r = requests.get(BASE + fname, timeout=900, allow_redirects=True)
        r.raise_for_status()
        p.write_bytes(r.content)
        print("downloaded", fname, f"{len(r.content)/1048576:.1f} MB")
    return p


def p90(a):
    r = np.array([float(np.sqrt(np.mean(a[i:i + 2048] ** 2)) + 1e-12)
                  for i in range(0, len(a) - 2048, 2048)])
    return float(np.percentile(r, 90)) if len(r) else 1e-9


def level_match(ref, y):
    g = float(np.clip(p90(ref) / p90(y), 0.2, 8.0))
    y = y * g
    return np.where(np.abs(y) > 0.85,
                    np.sign(y) * (0.85 + 0.13 * np.tanh((np.abs(y) - 0.85) / 0.13)), y).astype(np.float32)


def stats(y, rate):
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / rate)
    total = float(np.sum(spec ** 2)) + 1e-12
    return (float(np.abs(y).max()),
            20 * np.log10(float(np.sqrt(np.mean(y ** 2))) + 1e-9),
            int(np.sum(spec * f) / (np.sum(spec) + 1e-12)),
            float(np.sum(spec[f > 6000] ** 2)) / total * 100)


x, sr = sf.read(ROOT / "client" / "assets" / "demo-before.wav", dtype="float32")
x = np.asarray(x, dtype=np.float32)

for key, fname in MODELS.items():
    try:
        path = fetch(fname)
        if key == "gtcrn":
            cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                    gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(path)),
                    num_threads=2,
                    debug=False,
                    provider="cpu",
                )
            )
        else:
            cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                    dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(path)),
                    num_threads=2,
                    debug=False,
                    provider="cpu",
                )
            )
        d = sherpa_onnx.OfflineSpeechDenoiser(cfg)
        import time
        t0 = time.time()
        res = d(x, sr)
        dt = time.time() - t0
        y = np.asarray(res.samples, dtype=np.float32)
        out_rate = int(res.sample_rate)
        if out_rate != 48000:
            from scipy.signal import resample_poly
            g = int(np.gcd(out_rate, 48000))
            y = resample_poly(y, 48000 // g, out_rate // g).astype(np.float32)
            out_rate = 48000
        pk, rms, cent, hi = stats(y, out_rate)
        print(f"{key:9s}: {dt:5.2f}s  peak {pk:5.2f} rms {rms:6.1f} centroid {cent:6d} >6k {hi:5.2f}%")
        sf.write(OUT / f"{key}.wav", level_match(x, y), out_rate, subtype="PCM_16")
    except Exception as exc:
        print(f"{key} failed: {type(exc).__name__}: {exc}")
