"""Measure model load (session init) time and size for the fit formula."""
import json
import time
from pathlib import Path

import onnxruntime as ort

ROOT = Path(r"C:\workspace\voicefixer")
M = ROOT / "bench" / ".models"
MODELS = {
    "voicefixer": (ROOT / "checkpoints" / "chunk_3s_w16.onnx", 223.4 + 0.3),
    "modvc": (ROOT / "client" / "assets" / "modvc_denoiser.onnx", 26.5),
    "novasr": (ROOT / "client" / "assets" / "novasr.onnx", 0.2),
    "gtcrn": (M / "gtcrn_simple.onnx", 0.5),
    "dpdfnet2": (M / "dpdfnet2_48khz_hr.onnx", 10.1),
    "resemble": (M / "resemble-src" / "resemble-denoise-onnx-inference-master" / "denoiser.onnx", 40.7),
    "dereverb": (M / "dereverb.onnx", 5.7),
    "lavasr": (M / "lavasr.onnx", 52.0),
    "hifiganbwe": (M / "hifiganbwe.onnx", 4.0),
    "apbwe": (M / "apbwe.onnx", 113.6),
}

out = {}
for name, (path, size) in MODELS.items():
    if not Path(path).exists():
        print(f"{name}: missing")
        continue
    so = ort.SessionOptions()
    so.log_severity_level = 3
    try:
        t0 = time.time()
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        load = time.time() - t0
        out[name] = round(load, 2)
        print(f"{name:11s} {size:7.1f} MB  load {load:5.2f}s")
        del sess
    except Exception as exc:
        print(f"{name}: failed {str(exc)[:120]}")

(M / "load-times.json").write_text(json.dumps(out, indent=2))
