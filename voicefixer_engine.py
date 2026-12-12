"""Shared Python inference engine for the VoiceFixer ONNX checkpoint.

Used by scripts/test-enhance.py, scripts/test-stream.py and server/py/server.py.
One stitcher serves both batch and streaming, mirroring src/stitch.mjs: fixed
3 s windows, equal-power crossfade at a quiet seam, unused margins, soft limiter.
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


def audio_stats(x: np.ndarray, rate: int = RATE) -> dict:
    n = max(1, len(x))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, 1 / rate)
    total = float(np.sum(spec**2)) + 1e-12
    return {
        "samples": int(len(x)),
        "seconds": round(len(x) / rate, 2),
        "peak": round(float(np.abs(x).max()) if len(x) else 0.0, 4),
        "rms_db": round(20 * np.log10(float(np.sqrt(np.mean(x**2))) + 1e-12), 1),
        "centroid_hz": round(float(np.sum(spec * freqs) / (np.sum(spec) + 1e-12))),
        "energy_above_6k_pct": round(float(np.sum(spec[freqs > 6000] ** 2)) / total * 100, 2),
    }


def to_rate(x: np.ndarray, sample_rate: int, target: int = RATE) -> np.ndarray:
    if sample_rate == target:
        return np.asarray(x, dtype=np.float32).reshape(-1)
    gcd = int(np.gcd(sample_rate, target))
    return resample_poly(np.asarray(x, dtype=np.float32).reshape(-1),
                         target // gcd, sample_rate // gcd).astype(np.float32)


class Stitcher:
    """Incremental 3 s-window stitcher. Feed blocks, receive final audio."""

    def __init__(self, run_window, gain: float):
        self._run_window = run_window
        self.gain = gain
        self.buf = np.zeros(0, dtype=np.float32)
        self.base = 0
        self.fed = 0
        self.emitted = 0
        self.prev: tuple[int, np.ndarray] | None = None
        self.calls = 0

    def _input_at(self, i: int) -> np.ndarray:
        lo = max(0, i - self.base)
        hi = min(len(self.buf), i - self.base)
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        return self.buf[lo:hi]

    def _energy(self, center: int) -> float:
        lo = max(0, center - FRAME // 2 - self.base)
        hi = min(len(self.buf), center + FRAME // 2 - self.base)
        if hi <= lo:
            return 0.0
        seg = self.buf[lo:hi]
        return float(np.sum(seg**2))

    def _window(self, start: int) -> np.ndarray:
        w48 = np.zeros(CHUNK, dtype=np.float32)
        # Buffer index = window index + (base - start); translate, do not confuse
        # the two coordinate spaces (this broke on windows past a buffer drop).
        off = self.base - start
        lo_w = max(0, -off)
        hi_w = min(CHUNK, len(self.buf) - off)
        if hi_w > lo_w:
            w48[lo_w:hi_w] = self.buf[lo_w + off : hi_w + off] * self.gain
        self.calls += 1
        return self._run_window(w48)

    def push(self, block: np.ndarray, final: bool = False) -> np.ndarray:
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if len(block):
            self.buf = np.concatenate([self.buf, block])
            self.fed += len(block)
        return self._drain(final)

    def _drain(self, final: bool) -> np.ndarray:
        out: list[np.ndarray] = []
        while True:
            if self.prev is None:
                if not final and self.fed < CHUNK:
                    break
                if self.fed == 0:
                    break
                self.prev = (0, self._window(0))
                continue

            prev_start, prev_y = self.prev
            prev_end = prev_start + CHUNK
            if final and self.fed <= prev_end - MARGIN:
                break

            c_max = prev_end - MARGIN - int(np.ceil(FADE / 2))
            candidates = np.arange(c_max, c_max - SEARCH, -max(1, FRAME // 2))
            energies = [self._energy(int(c)) for c in candidates]
            c = int(candidates[int(np.argmin(energies))])
            start = c - FADE // 2 - MARGIN
            if not final and self.fed < start + CHUNK:
                break

            cur = self._window(start)
            f0 = c - FADE // 2
            if f0 > self.emitted:
                out.append(soft_limit(prev_y[self.emitted - prev_start : f0 - prev_start]))
            th = (np.pi / 2) * (np.arange(FADE) + 0.5) / FADE
            seg = (prev_y[f0 - prev_start : f0 - prev_start + FADE] * np.cos(th)
                   + cur[f0 - start : f0 - start + FADE] * np.sin(th))
            out.append(soft_limit(seg))
            self.emitted = f0 + FADE
            self.prev = (start, cur)

            drop = min(start - self.base, len(self.buf))
            if drop > 0:
                self.buf = self.buf[drop:]
                self.base += drop

        if final and self.prev is not None:
            prev_start, prev_y = self.prev
            if self.fed > self.emitted:
                out.append(soft_limit(prev_y[self.emitted - prev_start : self.fed - prev_start]))
                self.emitted = self.fed

        if not out:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(out).astype(np.float32)


class EnhanceEngine:
    def __init__(self, checkpoint: str | Path | None = None):
        path = Path(checkpoint) if checkpoint else ROOT / "checkpoints" / "chunk_3s_w16.onnx"
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.calls = 0

    def _run_window(self, wav48: np.ndarray) -> np.ndarray:
        w44 = resample_poly(wav48, 147, 160).astype(np.float32)
        w44 = np.pad(w44, (0, max(0, CHUNK_IN - len(w44))))[:CHUNK_IN]
        out = self.session.run(None, {"wav": w44[None, :]})[0]
        y44 = np.asarray(out).reshape(-1)
        y48 = resample_poly(y44, 160, 147).astype(np.float32)
        offset = round(DELAY * RATE / MODEL_RATE)
        return np.pad(y48[offset:], (0, offset))[:CHUNK]

    @staticmethod
    def _gain(x: np.ndarray) -> float:
        return PEAK_TARGET / (float(np.abs(x).max()) + 1e-9) if len(x) else PEAK_TARGET

    def enhance(self, samples: np.ndarray, sample_rate: int = RATE) -> np.ndarray:
        x = to_rate(samples, sample_rate)
        if len(x) == 0:
            return x
        st = Stitcher(self._run_window, self._gain(x))
        y = st.push(x, final=True)
        self.calls = st.calls
        return np.clip(y[: len(x)], -1.0, 1.0).astype(np.float32)

    def stream(self, blocks, sample_rate: int = RATE, peak: float | None = None):
        """Yield enhanced audio as blocks arrive. `peak` optional fixed gain."""
        st: Stitcher | None = None
        probe: list[np.ndarray] = []
        for block in blocks:
            b = to_rate(block, sample_rate)
            if st is None:
                probe.append(b)
                joined = np.concatenate(probe)
                if len(joined) < RATE:  # keep the first second as the gain probe
                    continue
                gain = PEAK_TARGET / (peak + 1e-9) if peak else self._gain(joined)
                st = Stitcher(self._run_window, gain)
                out = st.push(joined)
                probe = []
                if len(out):
                    yield np.clip(out, -1.0, 1.0)
                continue
            out = st.push(b)
            if len(out):
                yield np.clip(out, -1.0, 1.0)

        if st is None:
            joined = np.concatenate(probe) if probe else np.zeros(0, dtype=np.float32)
            if len(joined) == 0:
                return
            gain = PEAK_TARGET / (peak + 1e-9) if peak else self._gain(joined)
            st = Stitcher(self._run_window, gain)
            out = st.push(joined)
            if len(out):
                yield np.clip(out, -1.0, 1.0)

        tail = st.push(np.zeros(0, dtype=np.float32), final=True)
        self.calls = st.calls
        if len(tail):
            yield np.clip(tail, -1.0, 1.0)
