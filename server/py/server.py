#!/usr/bin/env python3
"""Upload/API server (Python, stdlib only).

  python server/py/server.py            # http://127.0.0.1:8123

Endpoints:
  GET  /                       browser client
  GET  /client/*, /src/*, /samples/*, /LICENSE/*   static files
  GET  /api/health             engine status
  POST /api/enhance            raw WAV body -> enhanced WAV body
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from voicefixer_engine import EnhanceEngine, RATE  # noqa: E402

ENGINE: EnhanceEngine | None = None
STATIC_DIRS = ("client", "src", "samples", "LICENSE", "checkpoints")
API_ONLY = False

# Public demo routes are only for the Kapas pages, rate limited per IP, one
# heavy job at a time. This is abuse control, not authentication.
ALLOWED_ORIGINS = (
    "https://suarify-kapas-tts.static.hf.space",
    "https://suarify.github.io",
    "http://127.0.0.1:8160",
    "http://localhost:8160",
    "http://127.0.0.1:8161",
    "http://localhost:8161",
)
RATE_WINDOW = 3600.0
RATE_LIMIT = 20
RATE: dict[str, list[float]] = {}
HEAVY_LOCK = __import__("threading").Lock()


def origin_allowed(headers) -> bool:
    origin = headers.get("Origin") or ""
    if origin in ALLOWED_ORIGINS:
        return True
    ref = headers.get("Referer") or ""
    return any(ref.startswith(o + "/") for o in ALLOWED_ORIGINS)


def rate_ok(ip: str) -> bool:
    now = time.time()
    hits = [t for t in RATE.get(ip, []) if now - t < RATE_WINDOW]
    if len(hits) >= RATE_LIMIT:
        RATE[ip] = hits
        return False
    hits.append(now)
    RATE[ip] = hits
    return True

# Cloud mode is gated by a password. Override both in the environment.
CLOUD_PASSWORD = os.environ.get("SPEECHENHANCE_CLOUD_PASSWORD", "suarifybest")
TOKEN_SECRET = os.environ.get("SPEECHENHANCE_TOKEN_SECRET", secrets.token_hex(32))
TOKEN_TTL = 86400


def issue_token() -> str:
    payload = str(int(time.time()))
    sig = hmac.new(TOKEN_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def valid_token(header: str) -> bool:
    if not header.startswith("Bearer "):
        return False
    token = header[7:].strip()
    try:
        payload, sig = token.split(".", 1)
        if abs(time.time() - int(payload)) > TOKEN_TTL:
            return False
        expected = hmac.new(TOKEN_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)
    except (ValueError, TypeError):
        return False


def get_engine() -> EnhanceEngine:
    global ENGINE
    if ENGINE is None:
        ENGINE = EnhanceEngine()
    return ENGINE


DENOISER = None
DENOISE_MODEL = ROOT / "checkpoints" / "dpdfnet2_48khz_hr.onnx"


def get_denoiser():
    """DPDFNet2 48 kHz HR via sherpa-onnx, the same model as the bench."""
    global DENOISER
    if DENOISER is None:
        import sherpa_onnx
        config = sherpa_onnx.OfflineSpeechDenoiserConfig(
            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
                    model=str(DENOISE_MODEL)),
                num_threads=2,
                debug=False,
                provider="cpu",
            )
        )
        DENOISER = sherpa_onnx.OfflineSpeechDenoiser(config)
    return DENOISER


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send(self, code: int, body: bytes, content_type: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204, b"", "text/plain")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/asset":
            from urllib.parse import parse_qs, urlparse
            name = (parse_qs(urlparse(self.path).query).get("name") or [""])[0]
            # Read-only, one file, no path traversal. Exists so offline demos on
            # other origins can fetch the ONNX without a 26 MB duplicate upload.
            if name != "modvc_denoiser.onnx":
                return self._send(404, b"not found", "text/plain")
            f = ROOT / "client" / "assets" / name
            if not f.is_file():
                return self._send(404, b"not found", "text/plain")
            return self._send(200, f.read_bytes(), "application/octet-stream")

        if path == "/api/health":
            body = {"ok": True, "backend": "onnxruntime CPU",
                    "rate": RATE, "engine_loaded": ENGINE is not None}
            return self._send(200, json.dumps(body).encode(), "application/json")
        if API_ONLY:
            return self._send(404, b"not found", "text/plain")
        # Root-level crawler files come from public/.
        if path in ("/robots.txt", "/sitemap.xml", "/llms.txt"):
            f = ROOT / "public" / path.lstrip("/")
            if f.is_file():
                types = {".txt": "text/plain", ".xml": "application/xml"}
                return self._send(200, f.read_bytes(), types.get(f.suffix, "text/plain"))
        if path == "/":
            # Redirect so relative asset paths resolve the same way here and on
            # a static host (everything lives under /client/). Keep the query.
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            location = "/client/index.html" + (("?" + query) if query else "")
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self._cors()
            self.end_headers()
            return
        rel = path.lstrip("/")
        if not any(rel == d or rel.startswith(d + "/") for d in STATIC_DIRS):
            return self._send(404, b"not found", "text/plain")
        f = (ROOT / rel).resolve()
        if ROOT not in f.parents or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        types = {".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript",
                 ".wav": "audio/wav", ".json": "application/json", ".txt": "text/plain",
                 ".onnx": "application/octet-stream", ".bin": "application/octet-stream"}
        self._send(200, f.read_bytes(), types.get(f.suffix, "application/octet-stream"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if self.path == "/api/auth":
            if length <= 0 or length > 65536:
                return self._send(400, b"invalid Content-Length", "text/plain")
            try:
                body = json.loads(self.rfile.read(length))
                given = str(body.get("password", ""))
            except Exception:
                return self._send(400, b"invalid JSON", "text/plain")
            if not hmac.compare_digest(given, CLOUD_PASSWORD):
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self._cors()
                self.end_headers()
                return
            return self._send(200, json.dumps({"token": issue_token()}).encode(), "application/json")

        if self.path == "/api/restore":
            if length <= 0 or length > 40 * 1024 * 1024:
                return self._send(400, b"invalid Content-Length", "text/plain")
            raw = self.rfile.read(length)
            if not HEAVY_LOCK.acquire(blocking=False):
                return self._send(429, b"busy, try again", "text/plain")
            try:
                x, sr = sf.read(io.BytesIO(raw), dtype="float32")
                x = np.asarray(x, dtype=np.float32)
                if x.ndim > 1:
                    x = x[:, 0]
                if len(x) / sr > 60:
                    return self._send(413, b"clip longer than 60 seconds", "text/plain")
                engine = get_engine()
                y = engine.enhance(x, sr)
                buf = io.BytesIO()
                sf.write(buf, y, RATE, format="WAV", subtype="PCM_16")
                self._send(200, buf.getvalue(), "audio/wav",
                           {"X-Model": "voicefixer", "X-Sample-Rate": str(RATE)})
            except Exception as exc:
                self._send(500, str(exc).encode(), "text/plain")
            finally:
                HEAVY_LOCK.release()
            return

        if self.path in ("/api/denoise", "/api/restore"):
            if not origin_allowed(self.headers):
                if length > 0:
                    self.rfile.read(length)
                return self._send(403, b"origin not allowed", "text/plain")
            if not rate_ok(self.client_address[0]):
                if length > 0:
                    self.rfile.read(length)
                return self._send(429, b"rate limited, try later", "text/plain")

        if self.path == "/api/denoise":
            if length <= 0 or length > 40 * 1024 * 1024:
                return self._send(400, b"invalid Content-Length", "text/plain")
            raw = self.rfile.read(length)
            if not HEAVY_LOCK.acquire(blocking=False):
                return self._send(429, b"busy, try again", "text/plain")
            try:
                x, sr = sf.read(io.BytesIO(raw), dtype="float32")
                x = np.asarray(x, dtype=np.float32)
                if x.ndim > 1:
                    x = x[:, 0]
                if len(x) / sr > 60:
                    return self._send(413, b"clip longer than 60 seconds", "text/plain")
                out_audio = get_denoiser()(np.ascontiguousarray(x), int(sr))
                y = np.asarray(out_audio.samples, dtype=np.float32)
                buf = io.BytesIO()
                sf.write(buf, y, int(out_audio.sample_rate), format="WAV", subtype="PCM_16")
                self._send(200, buf.getvalue(), "audio/wav",
                           {"X-Model": "dpdfnet2_48khz_hr", "X-Sample-Rate": str(out_audio.sample_rate)})
            except Exception as exc:
                self._send(500, str(exc).encode(), "text/plain")
            return

        if self.path != "/api/enhance":
            return self._send(404, b"not found", "text/plain")
        if not valid_token(self.headers.get("Authorization", "")):
            # Drain the uploaded body before replying, otherwise the unread
            # bytes desync the keep-alive connection through Caddy (502).
            if length > 0:
                self.rfile.read(length)
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.close_connection = True
            self._cors()
            self.end_headers()
            return
        if length <= 0 or length > 200 * 1024 * 1024:
            return self._send(400, b"invalid Content-Length", "text/plain")
        raw = self.rfile.read(length)
        try:
            x, sr = sf.read(io.BytesIO(raw), dtype="float32")
            x = np.asarray(x, dtype=np.float32).reshape(-1)
            engine = get_engine()
            y = engine.enhance(x, sr)
            out = io.BytesIO()
            sf.write(out, y, RATE, format="WAV", subtype="PCM_16")
            self._send(200, out.getvalue(), "audio/wav",
                       {"X-Model-Calls": str(engine.calls), "X-Sample-Rate": str(RATE)})
        except Exception as exc:  # surface the reason to the client
            self._send(500, str(exc).encode(), "text/plain")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    API_ONLY = "--api-only" in sys.argv
    port = int(args[0]) if args else 8123
    print(f"VoiceFixer API at http://127.0.0.1:{port}  (POST /api/enhance with raw WAV)")
    if API_ONLY:
        print("  api-only mode: static files are not served")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
