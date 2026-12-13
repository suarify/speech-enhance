"""Reference STFT/ISTFT values for checking src/fft.mjs in Node."""
import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(7)
x = rng.standard_normal(4096).astype(np.float32)
n, hop = 512, 128
padded = np.pad(x, (256, 256))
w = np.hanning(513)[:-1]
frames = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop]
Z = np.fft.rfft(frames * w, axis=1).T  # 257 x T
full = np.zeros((n, Z.shape[1]), dtype=np.complex64)
full[:257] = Z
for k in range(1, 256):
    full[n - k] = np.conj(Z[k])
tf = np.fft.ifft(full, axis=0).real
acc = np.zeros(len(x) + n)
den = np.zeros(len(x) + n)
for f in range(Z.shape[1]):
    at = f * hop - 256
    lo = max(0, -at)
    hi = min(n, len(x) - at)
    acc[at + lo:at + hi] += tf[lo:hi, f] * w[lo:hi]
    den[at + lo:at + hi] += w[lo:hi] ** 2
y = (acc[: len(x)] / np.maximum(den[: len(x)], 1e-9)).astype(np.float32)

ref = {
    "x": x.tolist(),
    "frames": int(Z.shape[1]),
    "re": Z.real[1:257].astype(np.float32).tolist(),
    "im": Z.imag[1:257].astype(np.float32).tolist(),
    "y": y.tolist(),
}
Path("bench/.fft-ref.json").write_text(json.dumps(ref))
print("frames", ref["frames"], "max identity err", float(np.max(np.abs(y - x))))
