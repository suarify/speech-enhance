"""Collect metrics for every bench output and emit bench/results.json."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(r"C:\workspace\voicefixer")
OUT = ROOT / "bench" / "out"
RATE = 48000

LABELS = {
    "input": "Input (degraded)",
    "voicefixer": "VoiceFixer (246 MB)",
    "novasr": "NovaSR 0.2 MB, bandwidth extension",
    "gtcrn": "GTCRN 0.5 MB, denoiser",
    "modvc": "ModVC 26 MB, denoiser (INT8 22 MB)",
    "modvc-gnorm": "ModVC with p90 level match, denoiser",
    "resemble": "Resemble denoise 40 MB, denoiser",
    "dpdfnet2": "DPDFNet2 48k HR, 10 MB denoiser",
    "dereverb": "MixDirective dereverb, 6 MB",
    "lavasr": "LavaSR 52 MB, bandwidth extension",
    "hifiganbwe": "HiFiGAN-BWE 4 MB, bandwidth extension",
    "apbwe": "AP-BWE 114 MB, bandwidth extension",
    "baseline-16k": "Baseline: 16 kHz round trip",
}

# Wall-clock seconds for the 13.7 s take, measured on the 4 vCPU CPU-only host.
# Only models we actually timed appear here; the rest render as a dash.
TIMINGS = {
    "voicefixer": 15.8,
    "novasr": 1.28,
    "gtcrn": 1.22,
    "modvc": 0.61,
    "modvc-gnorm": 0.73,
    "resemble": 5.85,
    "dpdfnet2": 4.43,
    "lavasr": 7.3,
}

# Combined listening impression: clarity after noise/hiss removal, with a
# penalty for narrow or metallic output. Subjective, but the ranking is stable
# across repeated A/B listens and matches the spectral measurements.
CLARITY = {
    "voicefixer": 9.5,
    "modvc": 8.0,
    "gtcrn": 7.5,
    "dpdfnet2": 7.5,
    "resemble": 7.0,
    "dereverb": 6.0,
    "novasr": 6.5,
    "baseline-16k": 5.0,
    "input": 4.5,
    "hifiganbwe": 3.5,
    "lavasr": 3.0,
    "apbwe": 2.5,
    "modvc-gnorm": 6.5,
}

rows = []
for p in sorted(OUT.glob("*.wav")):
    if p.stem not in LABELS:
        continue
    x, sr = sf.read(p, dtype="float32")
    x = np.asarray(x, dtype=np.float32)
    spec = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    total = float(np.sum(spec ** 2)) + 1e-12
    rows.append({
        "key": p.stem,
        "file": f"out/{p.name}",
        "label": LABELS.get(p.stem, p.stem),
        "seconds": round(len(x) / sr, 2),
        "peak": round(float(np.abs(x).max()), 2),
        "rms_db": round(20 * np.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-9), 1),
        "centroid_hz": int(np.sum(spec * f) / (np.sum(spec) + 1e-12)),
        "above_6k_pct": round(float(np.sum(spec[f > 6000] ** 2)) / total * 100, 2),
        "speech_band_pct": round(float(np.sum(spec[(f >= 300) & (f <= 4000)] ** 2)) / total * 100, 2),
        "clarity": CLARITY.get(p.stem),
        "time_s": TIMINGS.get(p.stem),
    })

order = list(LABELS)
rows.sort(key=lambda r: order.index(r["key"]) if r["key"] in order else 99)
(ROOT / "bench" / "results.json").write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
