#!/usr/bin/env python3
"""Turn the published Sean TTS sample into a realistic degraded test input.

Pipeline: 24 kHz -> band-limit to 8 kHz -> add noise -> clip -> 48 kHz mono.
The 48 kHz control is also written so a listening test can separate the
sample-rate change from the restoration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "samples" / "sean-raw.wav"
OUT_DEGRADED = ROOT / "samples" / "sean-degraded.wav"
OUT_CONTROL = ROOT / "samples" / "sean-raw48.wav"
RNG = np.random.default_rng(20261211)


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32", always_2d=False)
    assert sr == 24000, sr
    x = np.asarray(x, dtype=np.float32)
    x = x / max(float(np.abs(x).max()), 1e-9)

    # Control: clean, just resampled to 48 kHz.
    sf.write(OUT_CONTROL, resample_poly(x, 2, 1), 48000, subtype="PCM_16")

    # Band-limit to 8 kHz (telephone-ish) and back.
    narrow = resample_poly(x, 1, 3)
    narrow = resample_poly(narrow, 3, 1)
    narrow = narrow[: len(x)]

    # Add noise at ~12 dB SNR, then a little clipping.
    signal_power = float(np.mean(narrow**2))
    noise_power = signal_power / (10 ** (12 / 10))
    noisy = narrow + RNG.normal(0, np.sqrt(noise_power), len(narrow)).astype(np.float32)
    clipped = np.clip(noisy * 1.25, -1.0, 1.0)

    # The enhance API consumes 48 kHz mono.
    out = resample_poly(clipped, 2, 1).astype(np.float32)
    out = np.clip(out, -1.0, 1.0)
    sf.write(OUT_DEGRADED, out, 48000, subtype="PCM_16")
    print(f"wrote {OUT_DEGRADED.name}: {len(out)} samples @ 48 kHz")
    print(f"wrote {OUT_CONTROL.name}: control")


if __name__ == "__main__":
    main()
