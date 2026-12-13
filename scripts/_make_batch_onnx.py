"""Create a batched variant of the VoiceFixer graph for a speed probe."""
from pathlib import Path

import onnx

ROOT = Path(r"C:\workspace\voicefixer")
SRC = ROOT / "checkpoints" / "chunk_3s_w16.onnx"
OUT = ROOT / "bench" / ".models" / "chunk_3s_w16_batch.onnx"
OUT.parent.mkdir(parents=True, exist_ok=True)

m = onnx.load(str(SRC), load_external_data=False)
for i in m.graph.input:
    if i.name == "wav":
        i.type.tensor_type.shape.dim[0].ClearField("dim_value")
        i.type.tensor_type.shape.dim[0].dim_param = "N"
onnx.save_model(
    m, str(OUT),
    save_as_external_data=True,
    location="chunk_3s_w16_batch_weights.bin",
)
print("saved", OUT, OUT.stat().st_size)
