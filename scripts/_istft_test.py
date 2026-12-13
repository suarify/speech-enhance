import numpy as np

rng = np.random.default_rng(7)
x = rng.standard_normal(4096).astype(np.float32)
n, hop = 512, 128
padded = np.pad(x, (256, 256))
w = np.hanning(513)[:-1]
frames = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop]
S = np.fft.rfft(frames * w, axis=1).T
full = np.zeros((n, S.shape[1]), dtype=np.complex64)
full[:257] = S
for k in range(1, 256):
    full[n - k] = np.conj(S[k])
tf = np.fft.ifft(full, axis=0).real * n
acc = np.zeros(len(x) + n)
den = np.zeros(len(x) + n)
for f in range(S.shape[1]):
    at = f * hop
    acc[at:at + n] += tf[:, f] * w
    den[at:at + n] += w ** 2
y = acc[: len(x)] * hop / np.maximum(den[: len(x)], 1e-9)
print('max err', float(np.max(np.abs(y - x))))
print('sample', y[300], x[300], 'den', den[300], 'expected den', (w ** 2).sum())
