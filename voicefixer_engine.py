"""Shared Python inference engine for the VoiceFixer ONNX checkpoint.

Used by scripts/test-enhance.py and server/py/server.py. The streaming logic
mirrors src/stitch.mjs: fixed 3 s windows, equal-power crossfade at a quiet
seam, unused margins, and a soft limiter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
RATE = 48000
MODEL_RATE = 44100
CHUNK = 144000
CHUNK_IN = 132300
DELAY = 1000
PEAK_TARGET = 0.8
FADE = int(0.2 * RATE)
MARGIN = int(0.1 * RATE)
SEARCH = int(0.5 * RATE)
FRAME = int(0.02 * RATE)


def soft_limit(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return np.where(a <= 0.85, x, np.sign(x) * (0.85 + 0.09 * np.tanh((a - 0.85) / 0.09)))


def audio_stats(x: np.ndarray) -> dict:
    n = max(1, len(x))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    total = float(np.sum(spec**2)) + 1e-12
    return {
        "samples": int(len(x)),
        "seconds": round(len(x) / RATE, 2),
        "peak": round(float(np.abs(x).max()) if len(x) else 0.0, 4),
        "rms_db": round(20 * np.log10(float(np.sqrt(np.mean(x**2))) + 1e-12), 1),
        "centroid_hz": round(float(np.sum(spec * freqs) / (np.sum(spec) + 1e-12))),
        "energy_above_6k_pct": round(float(np.sum(spec[freqs > 6000] ** 2)) / total * 100, 2),
    }


class EnhanceEngine:
    def __init__(self, checkpoint: str | Path | None = None):
        path = Path(checkpoint) if checkpoint else ROOT / "checkpoints" / "chunk_3s_w16.onnx"
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.calls = 0

    def _run_chunk(self, wav44: np.ndarray) -> np.ndarray:
        self.calls += 1
        out = self.session.run(None, {"wav": wav44.astype(np.float32)[None, :]})[0]
        return np.asarray(out).reshape(-1)

    def _window(self, x: np.ndarray, gain: float, start: int) -> np.ndarray:
        w48 = np.zeros(CHUNK, dtype=np.float32)
        lo, hi = max(0, start), min(len(x), start + CHUNK)
        w48[lo - start : hi - start] = x[lo:hi] * gain
        w44 = resample_poly(w48, 147, 160).astype(np.float32)
        w44 = np.pad(w44, (0, max(0, CHUNK_IN - len(w44))))[:CHUNK_IN]
        y44 = self._run_chunk(w44)
        y48 = resample_poly(y44, 160, 147).astype(np.float32)
        offset = round(DELAY * RATE / MODEL_RATE)
        return np.pad(y48[offset:], (0, offset))[:CHUNK]

    def enhance(self, samples: np.ndarray, sample_rate: int = RATE) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if sample_rate != RATE:
            gcd = np.gcd(sample_rate, RATE)
            x = resample_poly(x, RATE // gcd, sample_rate // gcd).astype(np.float32)
        if len(x) == 0:
            return x
        peak = float(np.abs(x).max())
        gain = PEAK_TARGET / (peak + 1e-9)

        parts: list[np.ndarray] = []
        prev_start, prev_y = 0, self._window(x, gain, 0)
        emitted = 0
        while prev_start + CHUNK - MARGIN < len(x):
            prev_end = prev_start + CHUNK
            c_max = prev_end - MARGIN - int(np.ceil(FADE / 2))
            candidates = np.arange(c_max, c_max - SEARCH, -max(1, FRAME // 2))
            energies = [
                float(np.sum(x[max(0, c - FRAME // 2) : min(len(x), c + FRAME // 2)] ** 2))
                for c in candidates
            ]
            c = int(candidates[int(np.argmin(energies))])
            start = c - FADE // 2 - MARGIN
            if start + CHUNK > len(x):
                break
            cur = self._window(x, gain, start)
            f0 = c - FADE // 2
            if f0 > emitted:
                parts.append(soft_limit(prev_y[emitted - prev_start : f0 - prev_start]))
            th = (np.pi / 2) * (np.arange(FADE) + 0.5) / FADE
            seg = (
                prev_y[f0 - prev_start : f0 - prev_start + FADE] * np.cos(th)
                + cur[f0 - start : f0 - start + FADE] * np.sin(th)
            )
            parts.append(soft_limit(seg))
            emitted = f0 + FADE
            prev_start, prev_y = start, cur

        if len(x) > emitted:
            parts.append(soft_limit(prev_y[max(0, emitted - prev_start) : len(x) - prev_start]))
        y = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return np.clip(y[: len(x)], -1.0, 1.0).astype(np.float32)
