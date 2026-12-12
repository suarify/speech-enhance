"""Probe ZipEnhancer ONNX exports: input/output contract."""
import onnxruntime as ort
import requests

URLS = {
    "zipenhancer": "https://huggingface.co/PatiPix/ZipEnhancer-ONNX/resolve/main/zipenhancer.onnx",
    "zipenhancer16k200": "https://huggingface.co/trevorlink/speechless-zipenhancer-onnx/resolve/main/zipenhancer-16k-200ms-v1.onnx",
    "dereverb": "https://huggingface.co/MixDirective/mix-directive-dereverb-onnx/resolve/main/model.onnx",
}

for name, url in URLS.items():
    try:
        r = requests.get(url, timeout=600, allow_redirects=True)
        print(f"\n== {name} == {r.status_code} {len(r.content)/1048576:.1f} MB")
        if r.status_code != 200:
            continue
        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(r.content, so, providers=["CPUExecutionProvider"])
        for i in s.get_inputs():
            print("  in ", i.name, i.shape, i.type)
        for o in s.get_outputs():
            print("  out", o.name, o.shape, o.type)
    except Exception as exc:
        print(name, "failed:", exc)
