"""Probe the raw ONNX exports on HuggingFace: what are their inputs/outputs?"""
import io

import numpy as np
import onnxruntime as ort
import requests

MODELS = {
    "apbwe": "https://huggingface.co/AudioSRonnx/apbwe/resolve/main/apbwe.onnx",
    "hifiganbwe": "https://huggingface.co/AudioSRonnx/hifiganbwe/resolve/main/hifiganbwe_wavenet.onnx",
}

for name, url in MODELS.items():
    try:
        print(f"\n== {name} ==")
        r = requests.get(url, timeout=300)
        print("download", r.status_code, round(len(r.content) / 1048576, 1), "MB")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(r.content, so, providers=["CPUExecutionProvider"])
        for i in sess.get_inputs():
            print("  in ", i.name, i.shape, i.type)
        for o in sess.get_outputs():
            print("  out", o.name, o.shape, o.type)
    except Exception as exc:
        print(f"{name} failed: {exc}")
