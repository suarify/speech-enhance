#!/usr/bin/env python3
"""Checkpoint smoke test: degraded Sean sample -> VoiceFixer ONNX -> WAV."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from voicefixer_engine import EnhanceEngine, RATE, audio_stats  # noqa: E402

IN_WAV = ROOT / "samples" / "sean-degraded.wav"
OUT_WAV = ROOT / "samples" / "sean-enhanced.wav"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(IN_WAV))
    ap.add_argument("--output", default=str(OUT_WAV))
    args = ap.parse_args()

    x, sr = sf.read(args.input, dtype="float32")
    engine = EnhanceEngine()
    t = time.time()
    y = engine.enhance(x, sr)
    seconds = time.time() - t
    sf.write(args.output, y, RATE, subtype="PCM_16")

    print(f"input   : {audio_stats(np.asarray(x, dtype=np.float32))}")
    print(f"enhanced: {audio_stats(y)}")
    print(f"model calls: {engine.calls}; infer {seconds:.2f}s; wrote {Path(args.output).name}")


if __name__ == "__main__":
    main()
