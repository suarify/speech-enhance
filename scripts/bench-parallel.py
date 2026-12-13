"""Can VoiceFixer windows run in parallel across sessions?"""
import time
from concurrent.futures import ThreadPoolExecutor

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

from voicefixer_engine import CHUNK, RATE, EnhanceEngine, to_rate

ROOT = Path(__file__).resolve().parent.parent
x, sr = sf.read(ROOT / "client" / "assets" / "demo-before.wav", dtype="float32")
x = np.asarray(x, dtype=np.float32)
starts = list(range(0, len(x), CHUNK - 2 * int(0.1 * RATE) - int(0.2 * RATE)))
print("windows", len(starts), "of", len(x) / RATE, "s")

engines = [EnhanceEngine() for _ in range(4)]
windows = []
for s in starts:
    w = np.zeros(CHUNK, dtype=np.float32)
    seg = to_rate(x, sr)[s:s + CHUNK]
    w[:len(seg)] = seg
    windows.append(w)

for workers in (1, 2, 4):
    pool_engines = engines[:workers]
    def run(i):
        return pool_engines[i % workers]._run_window(windows[i])
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(len(windows))))
    dt = time.time() - t0
    print(f"{workers} sessions: {dt:5.2f}s for {len(windows)} windows, RTF {dt/(len(x)/RATE):.2f}")
