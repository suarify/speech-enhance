#!/usr/bin/env python3
"""Fetch the VoiceFixer ONNX checkpoint and the Kecil TTS Sean sample.

Everything is SHA-256 pinned in scripts/checksums.json when a hash is known.
Files land in checkpoints/ and samples/ next to the repo root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CHECKSUMS = Path(__file__).with_name("checksums.json")

DEFAULT_ASSET_BASE = "https://cdn.katana.video/carrot/enhance/v/0.1.0/"
SEAN_SAMPLE = (
    "https://raw.githubusercontent.com/suarify/kecil-tts-js/main/"
    "docs/audio/assalamualaikum-selamat-pagi-sean.wav"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        got = sha256(dest)
        if expected and got != expected:
            print(f"hash mismatch for {dest.name}: {got} != {expected}; re-downloading", flush=True)
        else:
            print(f"cached {dest.name} ({dest.stat().st_size} bytes)", flush=True)
            return
    print(f"downloading {url} -> {dest}", flush=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 // total
                    if done % (10 * 1024 * 1024) < 1024 * 1024:
                        print(f"  {pct}% ({done}/{total})", flush=True)
        tmp.replace(dest)
    got = sha256(dest)
    print(f"saved {dest.name}: {got}", flush=True)
    if expected and got != expected:
        raise SystemExit(f"SHA-256 mismatch for {dest.name}: {got} != {expected}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-base", default=DEFAULT_ASSET_BASE)
    ap.add_argument("--skip-checkpoint", action="store_true")
    ap.add_argument("--skip-sample", action="store_true")
    args = ap.parse_args()

    pins = json.loads(CHECKSUMS.read_text()) if CHECKSUMS.exists() else {}
    if not args.skip_checkpoint:
        for name in ("chunk_3s_w16.onnx", "chunk_3s_w16_weights.bin"):
            download(args.asset_base.rstrip("/") + "/" + name,
                     ROOT / "checkpoints" / name, pins.get(name))
    if not args.skip_sample:
        download(SEAN_SAMPLE, ROOT / "samples" / "sean-raw.wav", pins.get("sean-raw.wav"))


if __name__ == "__main__":
    main()
