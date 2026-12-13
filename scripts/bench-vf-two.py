"""Second lever: fewer windows plus two sessions."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

import voicefixer_engine as vf

ROOT = Path(__file__).resolve().parent.parent
x, sr = sf.read(ROOT / "client" / "assets" / "demo-before.wav", dtype="float32")
x = np.asarray(x, dtype=np.float32)

vf.FADE = int(0.05 * vf.RATE)
vf.MARGIN = int(0.03 * vf.RATE)
hop = vf.CHUNK - 2 * vf.MARGIN - vf.FADE
x48 = vf.to_rate(x, sr)
starts = list(range(0, len(x48), hop))
windows = []
for s in starts:
    w = np.zeros(vf.CHUNK, dtype=np.float32)
    seg = x48[s:s + vf.CHUNK]
    w[:len(seg)] = seg
    windows.append(w)
print("windows", len(windows))

for workers in (1, 2, 3):
    engines = [vf.EnhanceEngine() for _ in range(workers)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda i: engines[i % workers]._run_window(windows[i]), range(len(windows))))
    dt = time.time() - t0
    print(f"{workers} sessions: {dt:5.2f}s  RTF {dt/(len(x)/vf.RATE):.2f}")
