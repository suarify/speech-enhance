#!/usr/bin/env python3
"""Serve the model bench (and the main app) on http://127.0.0.1:8130/

    python bench/serve.py
"""
from __future__ import annotations

import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BENCH), **kwargs)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        elif self.path.startswith("/assets/"):
            self.path = "/client" + self.path  # main app demo audio
        return super().do_GET()

    def translate_path(self, path):
        # /assets/... resolves inside the repo, everything else inside bench/
        if path.startswith("/client/"):
            return str(ROOT / path.lstrip("/"))
        return super().translate_path(path)

    def log_message(self, fmt, *args):  # quieter
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8130
    print(f"bench at http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
