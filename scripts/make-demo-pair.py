"""Build a pre-computed before/after pair from the Michael voice sample.

Tuned so the CLEANED take is clearly audible: speech stays dominant, the
degradation is realistic but light (band limit + modest noise + a touch of
clipping), and both sides are loudness matched on speech, not on noise.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(r"C:\workspace\voicefixer")
sys.path.insert(0, str(ROOT))
from voicefixer_engine import EnhanceEngine, RATE, soft_limit  # noqa: E402

SRC = Path(r"C:\Users\User\AppData\Local\Temp\opencode\kecil-gen\michael-raw.wav")
OUT_DIR = ROOT / "client" / "assets"
BEFORE = OUT_DIR / "demo-before.wav"
AFTER = OUT_DIR / "demo-after.wav"
RNG = np.random.default_rng(20261212)
SNR_DB = 20.0
LOWPASS_HZ = 7500.0


def speech_level(x: np.ndarray, frame: int = 2048) -> tuple[float, float]:
    """Return (peak, p90 frame loudness): robust to silence between words."""
    frames = [x[i:i + frame] for i in range(0, len(x) - frame, frame)]
    rms = np.array([float(np.sqrt(np.mean(f ** 2)) + 1e-12) for f in frames])
    return float(np.abs(x).max()), float(np.percentile(rms, 90))


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    assert sr == 24000, sr
    x = resample_poly(x, 2, 1).astype(np.float32)  # 48 kHz

    # Louder, consistent speech as the starting point.
    x = x / max(float(np.abs(x).max()), 1e-9) * 0.95

    # Gentle band limit (filter, not resample: resampling added the fuzz).
    sos = butter(8, LOWPASS_HZ / (RATE / 2), btype="lowpass", output="sos")
    narrow = sosfiltfilt(sos, x).astype(np.float32)

    # Modest noise at 20 dB SNR against the speech level.
    _, speech_rms = speech_level(narrow)
    noise = RNG.normal(0, speech_rms / 10 ** (SNR_DB / 20), len(narrow)).astype(np.float32)
    degraded = narrow + noise

    # A touch of clipping, then back to a healthy peak.
    degraded = np.clip(degraded * 1.05, -1.0, 1.0)
    degraded = degraded / max(float(np.abs(degraded).max()), 1e-9) * 0.92

    sf.write(BEFORE, degraded, RATE, subtype="PCM_16")
    bp, bs = speech_level(degraded)
    print(f"before: {len(degraded)/RATE:.1f}s peak {bp:.2f} speechRMS {20*np.log10(bs):.1f} dB")

    engine = EnhanceEngine()
    after = engine.enhance(degraded, RATE)

    # Match the CLEANED speech to the input speech level, then limit peaks.
    _, after_speech = speech_level(after)
    gain = bs / max(after_speech, 1e-9)
    after = (after * gain).astype(np.float32)
    after = soft_limit(after).astype(np.float32)
    sf.write(AFTER, after, RATE, subtype="PCM_16")

    ap, aspeech = speech_level(after)
    print(f"after : {len(after)/RATE:.1f}s peak {ap:.2f} speechRMS {20*np.log10(aspeech):.1f} dB "
          f"(gain {20*np.log10(gain):+.1f} dB, calls {engine.calls})")


if __name__ == "__main__":
    main()
