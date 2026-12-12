"""Build a pre-computed before/after pair from the Michael voice sample."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(r"C:\workspace\voicefixer")
sys.path.insert(0, str(ROOT))
from voicefixer_engine import EnhanceEngine, RATE  # noqa: E402

SRC = Path(r"C:\Users\User\AppData\Local\Temp\opencode\kecil-gen\michael-raw.wav")
OUT_DIR = ROOT / "client" / "assets"
BEFORE = OUT_DIR / "demo-before.wav"
AFTER = OUT_DIR / "demo-after.wav"
RNG = np.random.default_rng(20261212)


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x / max(float(np.abs(x).max()), 1e-9)

    # 1) band-limit to 8 kHz, 2) add 12 dB SNR noise, 3) clip, 4) 48 kHz
    narrow = resample_poly(x, 1, 3)
    narrow = resample_poly(narrow, 3, 1)[: len(x)]
    power = float(np.mean(narrow ** 2))
    noisy = narrow + RNG.normal(0, np.sqrt(power / 10 ** 1.2), len(narrow)).astype(np.float32)
    clipped = np.clip(noisy * 1.3, -1.0, 1.0)
    before = resample_poly(clipped, 2, 1).astype(np.float32)
    before = np.clip(before, -1.0, 1.0)

    # Normalise the degraded take so both sides play at a comparable level.
    before = before / max(float(np.abs(before).max()), 1e-9) * 0.9
    sf.write(BEFORE, before, RATE, subtype="PCM_16")
    print(f"before: {len(before)/RATE:.2f}s peak {float(np.abs(before).max()):.3f}")

    engine = EnhanceEngine()
    after = engine.enhance(before, RATE)
    # Loudness-match to the degraded take so A/B is fair, then soft-limit peaks
    # instead of scaling the whole file down (which would undo the match).
    rms_before = float(np.sqrt(np.mean(before ** 2)))
    rms_after = float(np.sqrt(np.mean(after ** 2))) + 1e-9
    after = (after * (rms_before / rms_after)).astype(np.float32)
    from voicefixer_engine import soft_limit
    after = soft_limit(after).astype(np.float32)
    sf.write(AFTER, after, RATE, subtype="PCM_16")
    print(f"after : {len(after)/RATE:.2f}s peak {float(np.abs(after).max()):.3f} rms {20*np.log10(float(np.sqrt(np.mean(after**2)))):.1f}dB calls {engine.calls}")
    print("wrote", BEFORE.name, AFTER.name)


if __name__ == "__main__":
    main()
