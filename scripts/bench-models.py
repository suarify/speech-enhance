#!/usr/bin/env python3
"""Benchmark alternative speech-restoration models against VoiceFixer.

Runs every available engine on the same degraded take, times each one and
writes 48 kHz WAVs for listening in bench/index.html.

    python scripts/bench-models.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IN_WAV = ROOT / "client" / "assets" / "demo-before.wav"
OUT = ROOT / "bench" / "out"
RATE = 48000
SR_MODEL_RATE = 16000  # both audiosronnx engines expect 16 kHz input


def stats(x: np.ndarray, sr: int) -> dict:
    n = max(1, len(x))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    total = float(np.sum(spec ** 2)) + 1e-12
    return {
        "peak": round(float(np.abs(x).max()), 3),
        "rms_db": round(20 * np.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-12), 1),
        "centroid_hz": round(float(np.sum(spec * freqs) / (np.sum(spec) + 1e-12))),
        "above_6k_pct": round(float(np.sum(spec[freqs > 6000] ** 2)) / total * 100, 2),
    }


def level_match(reference: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Match p90 frame loudness so the A/B is fair."""
    def p90(a: np.ndarray, n: int = 2048) -> float:
        frames = [a[i:i + n] for i in range(0, len(a) - n, n)]
        r = np.array([float(np.sqrt(np.mean(f ** 2)) + 1e-12) for f in frames])
        return float(np.percentile(r, 90)) if len(r) else 1e-9

    gain = p90(reference) / max(p90(x), 1e-9)
    gain = float(np.clip(gain, 0.2, 8.0))
    y = x * gain
    a = np.abs(y)
    return np.where(a > 0.85, np.sign(y) * (0.85 + 0.13 * np.tanh((a - 0.85) / 0.13)), y).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x, sr = sf.read(IN_WAV, dtype="float32")
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    seconds = len(x) / sr
    print(f"input: {IN_WAV.name} {seconds:.2f}s @ {sr} Hz {stats(x, sr)}")

    # baseline: naive 16 kHz round trip (what the SR models get to work with)
    x16 = resample_poly(x, 16000, 48000).astype(np.float32)
    up = resample_poly(x16, 48000, 16000).astype(np.float32)
    sf.write(OUT / "baseline-16k.wav", level_match(x, up), RATE, subtype="PCM_16")

    results = []

    # VoiceFixer (local ONNX engine)
    from voicefixer_engine import EnhanceEngine
    t0 = time.time()
    vf = EnhanceEngine().enhance(x, sr)
    dt = time.time() - t0
    sf.write(OUT / "voicefixer.wav", level_match(x, vf), RATE, subtype="PCM_16")
    results.append(("VoiceFixer (246 MB)", dt, stats(vf, RATE)))

    # audiosronnx engines
    try:
        from audiosronnx import available_models, load_sr
    except Exception as exc:  # pragma: no cover
        print("audiosronnx unavailable:", exc)
        available_models = lambda: []
        load_sr = None

    for name in available_models():
        try:
            print(f"\nloading {name} ...")
            model = load_sr(name)
            src_rate = int(getattr(model, "input_sample_rate", 0) or 0)
            # LavaSR accepts 8-48 kHz directly (0 means "any, resampled inside").
            x_src = x if src_rate <= 0 or src_rate == RATE else resample_poly(
                x, src_rate // int(np.gcd(src_rate, RATE)), RATE // int(np.gcd(src_rate, RATE))
            ).astype(np.float32)
            in_rate = RATE if src_rate <= 0 else src_rate
            t0 = time.time()
            y, out_rate = model.upscale(x_src, in_rate)
            dt = time.time() - t0
            y = np.asarray(y, dtype=np.float32).reshape(-1)
            if out_rate != RATE:
                y = resample_poly(y, RATE, out_rate).astype(np.float32)
            if len(y) < len(x):
                y = np.pad(y, (0, len(x) - len(y)))
            y = y[: len(x)]
            sf.write(OUT / f"{name}.wav", level_match(x, y), RATE, subtype="PCM_16")
            size = getattr(model, "model_bytes", None)
            results.append((name, dt, stats(y, RATE)))
        except Exception as exc:
            print(f"{name} failed: {exc}")

    print("\n--- results (input loudness matched, 48 kHz) ---")
    print(f"{'engine':22s} {'time':>7s} {'RTF':>6s} {'peak':>6s} {'rms dB':>7s} {'centroid':>9s} {'>6k %':>6s}")
    for name, dt, st in results:
        print(f"{name:22s} {dt:6.2f}s {dt/seconds:6.2f} {st['peak']:6.2f} {st['rms_db']:7.1f} "
              f"{st['centroid_hz']:8d} {st['above_6k_pct']:6.2f}")
    print(f"\nwrote {len(list(OUT.glob('*.wav')))} files to {OUT}")


if __name__ == "__main__":
    main()
