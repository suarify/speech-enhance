#!/usr/bin/env python3
"""DeepFilterNet 2 or 3 enhancement, as an alternative local backend.

Runs in its own venv because DeepFilterNet needs torchaudio, which has no
wheel for every torch release. Create it with:

    python -m venv .venv-dfn
    .venv-dfn/Scripts/pip install torchaudio --index-url https://download.pytorch.org/whl/cpu
    .venv-dfn/Scripts/pip install deepfilternet

Then:

    .venv-dfn/Scripts/python scripts/dfn-enhance.py --model 3
    .venv-dfn/Scripts/python scripts/dfn-enhance.py --model 2 --input samples/sean-degraded.wav
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_IN = ROOT / "samples" / "sean-degraded.wav"


def _torchaudio_shim() -> None:
    """DeepFilterNet 0.5.x expects `torchaudio.backend.common.AudioMetaData` and
    `torchaudio.info`, both removed from newer torchaudio. Re-create them on top
    of soundfile so DFN can run without downgrading torch."""
    import dataclasses
    import sys
    import types

    import torchaudio

    if "torchaudio.backend" in sys.modules:
        return

    @dataclasses.dataclass
    class AudioMetaData:
        sample_rate: int = 0
        num_frames: int = 0
        num_channels: int = 0
        bits_per_sample: int = 0
        encoding: str = "PCM_S"

    backend = types.ModuleType("torchaudio.backend")
    common = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = AudioMetaData
    backend.common = common
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common

    if not hasattr(torchaudio, "info"):
        import re

        import soundfile as sf

        def info(path, **kwargs):  # noqa: ANN001, ANN003
            m = sf.info(str(path))
            digits = re.findall(r"\d+", m.subtype)
            bits = int(digits[0]) if digits else 0
            encoding = "PCM_S" if m.subtype.startswith("PCM") else "FLOAT"
            return AudioMetaData(m.samplerate, m.frames, m.channels, bits, encoding)

        torchaudio.info = info  # type: ignore[attr-defined]


def audio_stats(x: np.ndarray, rate: int) -> dict:
    n = max(1, len(x))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, 1 / rate)
    total = float(np.sum(spec**2)) + 1e-12
    return {
        "seconds": round(len(x) / rate, 2),
        "peak": round(float(np.abs(x).max()) if len(x) else 0.0, 4),
        "rms_db": round(20 * np.log10(float(np.sqrt(np.mean(x**2))) + 1e-12), 1),
        "centroid_hz": round(float(np.sum(spec * freqs) / (np.sum(spec) + 1e-12))),
        "energy_above_6k_pct": round(float(np.sum(spec[freqs > 6000] ** 2)) / total * 100, 2),
    }


def load_df(model: int):
    """Initialise DeepFilterNet `model` (2 or 3). Returns (df, state, module)."""
    try:
        import torch  # noqa: F401
        from df.enhance import init_df
    except Exception as exc:  # pragma: no cover - environment problem
        raise SystemExit(
            "DeepFilterNet is not importable in this interpreter.\n"
            "Use the dedicated venv:\n"
            "  .venv-dfn/Scripts/python scripts/dfn-enhance.py --model %d\n"
            f"Original error: {exc}" % model
        )

    if model == 3:
        return init_df()
    if model == 2:
        # DFN2 checkpoints are not bundled with the package; try the name, else explain.
        try:
            return init_df("DeepFilterNet2")
        except Exception as exc:
            raise SystemExit(
                "DeepFilterNet2 weights are not available locally.\n"
                "Download the DFN2 checkpoint and pass its directory:\n"
                "  --model-dir path/to/DeepFilterNet2\n"
                f"Original error: {exc}"
            )
    raise SystemExit("--model must be 2 or 3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=int, default=3, choices=[2, 3])
    ap.add_argument("--model-dir", default=None, help="explicit DFN checkpoint directory")
    ap.add_argument("--input", default=str(DEFAULT_IN))
    ap.add_argument("--output", default=None)
    ap.add_argument("--post-filter", action="store_true")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output) if args.output else ROOT / "samples" / f"sean-dfn{args.model}.wav"

    x, sr = sf.read(in_path, dtype="float32", always_2d=False)
    x = np.asarray(x, dtype=np.float32).reshape(-1)

    _torchaudio_shim()
    from df.enhance import enhance, init_df
    t0 = time.time()
    if args.model_dir:
        df, df_state, _ = init_df(args.model_dir, post_filter=args.post_filter)
    elif args.model == 3 and not args.model_dir:
        df, df_state, _ = init_df(post_filter=args.post_filter)
    else:
        df, df_state, _ = load_df(args.model)
    load_s = time.time() - t0

    target_sr = df_state.sr()
    if sr != target_sr:
        from scipy.signal import resample_poly

        gcd = np.gcd(sr, target_sr)
        x_in = resample_poly(x, target_sr // gcd, sr // gcd).astype(np.float32)
    else:
        x_in = x

    import torch

    t1 = time.time()
    audio = torch.from_numpy(x_in)[None, :]
    with torch.no_grad():
        y = enhance(df, df_state, audio, pad=True)
    infer_s = time.time() - t1
    y = np.asarray(y).reshape(-1).astype(np.float32)

    # DeepFilterNet can overshoot full scale; keep the written PCM from clipping.
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 0.99:
        y = (y * (0.99 / peak)).astype(np.float32)

    sf.write(out_path, np.clip(y, -1, 1), target_sr, subtype="PCM_16")

    print(f"backend   : DeepFilterNet{args.model} ({target_sr} Hz)")
    print(f"input     : {audio_stats(x, sr)}")
    print(f"enhanced  : {audio_stats(y, target_sr)}")
    print(f"load {load_s:.2f}s · infer {infer_s:.2f}s · wrote {out_path.name}")


if __name__ == "__main__":
    main()
