#!/usr/bin/env python3
"""Streaming test with the real checkpoint.

Feeds the Sean sample in 0.25 s blocks exactly as a live source would, reports
when output first appears and the steady-state latency, then compares the
streamed result against the batch result.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from voicefixer_engine import EnhanceEngine, RATE, audio_stats  # noqa: E402

SRC = ROOT / "samples" / "sean-degraded.wav"
OUT = ROOT / "samples" / "sean-stream.wav"


def blocks(x: np.ndarray, n: int):
    for i in range(0, len(x), n):
        yield x[i : i + n]


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    engine = EnhanceEngine()

    block = RATE // 4
    produced: list[np.ndarray] = []
    fed = 0
    first_at = None
    latencies: list[float] = []
    t0 = time.time()

    def counted():
        nonlocal fed
        for b in blocks(x, block):
            fed += len(b)
            yield b

    for out in engine.stream(counted(), sr):
        produced.append(out)
        if first_at is None:
            first_at = fed / RATE
        done = sum(len(p) for p in produced)
        latencies.append(max(0.0, (fed - done) / RATE))

    elapsed = time.time() - t0
    y = np.concatenate(produced) if produced else np.zeros(0, dtype=np.float32)
    sf.write(OUT, y, RATE, subtype="PCM_16")

    batch = EnhanceEngine().enhance(x, sr)
    n = min(len(y), len(batch))
    corr = float(np.corrcoef(y[:n], batch[:n])[0, 1]) if n > 1 else 0.0

    print(f"input        : {audio_stats(x, sr)}")
    print(f"streamed     : {audio_stats(y)}")
    print(f"first output : {first_at:.2f} s after stream start")
    print(f"steady + err : {min(latencies):.2f}–{max(latencies):.2f} s")
    print(f"length       : streamed {len(y)} vs batch {len(batch)} (delta {len(y)-len(batch)})")
    print(f"batch match  : correlation {corr:.4f}")
    print(f"model calls  : {engine.calls} · wall {elapsed:.2f}s · wrote {OUT.name}")


if __name__ == "__main__":
    main()
