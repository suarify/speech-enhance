#!/usr/bin/env python3
"""Print one comparison table across every backend that has produced a file."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from voicefixer_engine import audio_stats  # noqa: E402

FILES = [
    ("raw48 (control)", "samples/sean-raw48.wav"),
    ("degraded (input)", "samples/sean-degraded.wav"),
    ("VoiceFixer batch", "samples/sean-enhanced.wav"),
    ("VoiceFixer stream", "samples/sean-stream.wav"),
    ("DeepFilterNet2", "samples/sean-dfn2.wav"),
    ("DeepFilterNet3", "samples/sean-dfn3.wav"),
]


def main() -> None:
    print(f"{'backend':24s} {'peak':>7s} {'rms dB':>8s} {'centroid':>10s} {'>6kHz %':>8s}")
    print("-" * 62)
    for label, rel in FILES:
        p = ROOT / rel
        if not p.exists():
            print(f"{label:24s} {'(not generated)':>34s}")
            continue
        x, sr = sf.read(p, dtype="float32")
        s = audio_stats(np.asarray(x, dtype=np.float32), sr)
        print(f"{label:24s} {s['peak']:>7.4f} {s['rms_db']:>8.1f} {s['centroid_hz']:>9d}Hz {s['energy_above_6k_pct']:>8.2f}")


if __name__ == "__main__":
    main()
