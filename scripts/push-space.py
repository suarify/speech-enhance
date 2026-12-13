#!/usr/bin/env python3
"""Publish the built app and bench as a static Hugging Face Space.

    set HF_TOKEN=hf_...            (write token, Windows)
    export HF_TOKEN=hf_...         (macOS/Linux)
    python scripts/push-space.py [owner/space-name]

Reads dist/ (run `node scripts/build-static.mjs` first), writes a temporary
space/ folder with a root redirect, then uploads it. Weights are already inside
dist/ (the fast engine models), so the Space is self-contained apart from the
CDN-hosted VoiceFixer weights.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
SPACE = ROOT / "space"
REPO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HF_SPACE", "suarify/speech-enhance")

README = """---
title: SpeechEnhance
emoji: 🎙️
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
license: mit
short_description: Clean voice in the browser, with a model benchmark
---

# SpeechEnhance

Free speech restoration in the browser: VoiceFixer on WebGPU or WASM, plus a
light ModVC + NovaSR fast mode. Nothing is uploaded in offline mode.

- App: `/client/index.html`
- Benchmark: `/bench/`
"""

INDEX = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpeechEnhance</title>
<meta name="description" content="Free speech enhancement and voice restoration in the browser, plus a benchmark of VoiceFixer, GTCRN, DPDFNet2, ModVC and more.">
<link rel="canonical" href="./client/index.html">
<meta http-equiv="refresh" content="0; url=./client/index.html">
</head>
<body>
<p>Opening <a href="./client/index.html">SpeechEnhance</a>...</p>
<p><a href="./bench/index.html">Model benchmark</a></p>
</body>
</html>
"""


def _jump(target: str, label: str) -> str:
    """Static Spaces redirect directory URLs to the Hub, so offer file links."""
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{label}</title><link rel=\"canonical\" href=\"./{target}\">"
        f"<meta http-equiv=\"refresh\" content=\"0; url=./{target}\">"
        "</head><body>"
        f"<p>Opening <a href=\"./{target}\">{label}</a>...</p>"
        "</body></html>"
    )


def main() -> None:
    if not DIST.is_dir():
        raise SystemExit("dist/ is missing. Run: node scripts/build-static.mjs")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit(
            "Set HF_TOKEN to a Hugging Face write token first.\n"
            "Create one at https://huggingface.co/settings/tokens (role: write)."
        )
    from huggingface_hub import HfApi

    if SPACE.exists():
        shutil.rmtree(SPACE)
    shutil.copytree(DIST, SPACE)
    (SPACE / "index.html").write_text(INDEX, encoding="utf-8")
    (SPACE / "README.md").write_text(README, encoding="utf-8")
    # Directory URLs are redirected to the Hub on static Spaces, so provide
    # stable file-based entry points.
    (SPACE / "app.html").write_text(_jump("client/index.html", "SpeechEnhance"), encoding="utf-8")
    (SPACE / "bench.html").write_text(_jump("bench/index.html", "SpeechEnhance bench"), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(
        repo_id=REPO,
        repo_type="space",
        folder_path=str(SPACE),
        commit_message="Deploy SpeechEnhance app and model bench",
    )
    print(f"published https://huggingface.co/spaces/{REPO}")
    base = f"https://{REPO.split('/')[0].lower()}-{REPO.split('/')[1].lower()}.static.hf.space"
    print(f"app   {base}/client/index.html")
    print(f"bench {base}/bench/index.html")


if __name__ == "__main__":
    main()
