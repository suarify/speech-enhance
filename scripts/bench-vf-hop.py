"""Probe VoiceFixer speed levers: hop size (fade/margin) and batch shape."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

import voicefixer_engine as vf

ROOT = Path(__file__).resolve().parent.parent
x, sr = sf.read(ROOT / "client" / "assets" / "demo-before.wav", dtype="float32")
x = np.asarray(x, dtype=np.float32)


def quality(ref: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    def env(a: np.ndarray, buckets: int = 200) -> np.ndarray:
        per = max(1, len(a) // buckets)
        out = []
        for i in range(0, len(a), per):
            seg = a[i:i + per]
            out.append(float(np.sqrt(np.mean(seg ** 2))))
        return np.array(out[:buckets])

    a, b = env(ref), env(y)
    ec = float(np.corrcoef(a, b)[0, 1])
    ratio = float(np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-9))
    return ec, ratio


for fade, margin in ((0.2, 0.1), (0.1, 0.05), (0.05, 0.03)):
    vf.FADE = int(fade * vf.RATE)
    vf.MARGIN = int(margin * vf.RATE)
    eng = vf.EnhanceEngine()
    t0 = time.time()
    y = eng.enhance(x, sr)
    dt = time.time() - t0
    ec, ratio = quality(x, y)
    hop = vf.CHUNK - 2 * vf.MARGIN - vf.FADE
    print(f"fade {fade:.2f} margin {margin:.2f} hop {hop/vf.RATE:.2f}s "
          f"calls {eng.calls} time {dt:5.2f}s envCorr {ec:.4f} rmsRatio {ratio:.2f}")
