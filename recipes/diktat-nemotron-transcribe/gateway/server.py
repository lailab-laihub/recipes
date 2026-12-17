#!/usr/bin/env python3
"""Dual-protocol Nemotron Transcribe gateway (LAI nemotron-audio + OpenAI Whisper API).

Layer 2 over TensorFold (`127.0.0.1:8199`):
  - GET  /health, /v1/models
  - POST /v1/chat/completions      (LAI `nemotron-audio` & NVIDIA vLLM compatible; transparent ffmpeg for non-16kHz-WAV)
  - POST /v1/audio/transcriptions  (Universal OpenAI Whisper multipart API; ffmpeg -> 16 kHz mono PCM16 WAV)

Pure Python stdlib + `ffmpeg` subprocess; zero third-party dependencies.
"""

import base64
import email.parser
import email.policy
import http.server
import io
import json
import os
import re
import socketserver
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

UPSTREAM_URL = os.environ.get("TENSORFOLD_UPSTREAM", "http://127.0.0.1:8199").rstrip("/")
LISTEN_HOST = os.environ.get("GATEWAY_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("GATEWAY_PORT", "8000"))
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "transkription")
UPSTREAM_TIMEOUT_S = int(os.environ.get("UPSTREAM_TIMEOUT_S", "600"))

LANG_NAMES = {
    "ar": "Arabic", "bg": "Bulgarian", "cs": "Czech", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian", "id": "Indonesian", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "no": "Norwegian", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sl": "Slovenian",
    "sv": "Swedish", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese",
    "zh": "Chinese",
}

THINK_RE = re.compile(r"<think>[\s\S]*?</think>")
DATA_URL_RE = re.compile(r"^data:([^;,]+)?;base64,(.+)$", re.DOTALL)


def is_16k_mono_pcm16_wav(raw: bytes) -> bool:
    """Fast header check for TensorFold's native 16 kHz mono PCM16 WAV fast-path."""
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return False
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        if cid == b"fmt " and pos + 8 + 16 <= len(raw):
            fmt, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", raw, pos + 8)
            return fmt == 1 and ch == 1 and sr == 16000 and bits == 16
        pos += 8 + csz + (csz & 1)
    return False


def transcode_to_16k_wav(raw: bytes) -> bytes:
    """Transcode any audio/video bytes to clean 16 kHz mono PCM16 WAV via ffmpeg."""
    if is_16k_mono_pcm16_wav(raw):
        return raw
    with tempfile.TemporaryDirectory(prefix="tfgw-") as tmpdir:
        in_path = os.path.join(tmpdir, "input.bin")
        out_path = os.path.join(tmpdir, "out.wav")
        with open(in_path, "wb") as f:
            f.write(raw)
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", in_path,
                "-vn", "-map_metadata", "-1",
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                out_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if proc.returncode != 0 or not os.path.exists(out_path):
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Audio conversion via ffmpeg failed: {err or 'invalid output'}")
        with open(out_path, "rb") as f:
            wav = f.read()
    if not wav.startswith(b"RIFF") or len(wav) <= 44:
        raise ValueError("Audio conversion produced empty WAV")
    return wav


def strip_thinking(text: str) -> str:
    txt = THINK_RE.sub("", text or "")
    end = txt.rfind("</think>")
    if end >= 0:
        txt = txt[end + len("</think>"):]
    return txt.strip()


def _decode_data_or_b64(val: str) -> bytes:
    val = val.strip()
    m = DATA_URL_RE.match(val)
    b64 = m.group(2) if m else val
    return base64.b64decode(b64)


def normalize_chat_payload(payload: dict) -> dict:
    """Pass through /v1/chat/completions, transparently transcoding non-16kHz-WAV audio inputs."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload
    saw_audio = False
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for idx, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "audio_url":
                saw_audio = True
                au = part.get("audio_url")
                if not isinstance(au, dict) or not isinstance(au.get("url"), str):
                    continue
                if not DATA_URL_RE.match(au["url"].strip()):
                    continue
                raw = _decode_data_or_b64(au["url"])
                if not is_16k_mono_pcm16_wav(raw):
                    wav = transcode_to_16k_wav(raw)
                    au["url"] = "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")
            elif ptype == "input_audio":
                saw_audio = True
                ia = part.get("input_audio")
                if not isinstance(ia, dict) or not isinstance(ia.get("data"), str):
                    continue
                raw = _decode_data_or_b64(ia["data"])
                wav = raw if is_16k_mono_pcm16_wav(raw) else transcode_to_16k_wav(raw)
                content[idx] = {
                    "type": "audio_url",
                    "audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")},
                }
    if saw_audio:
        ctk = payload.setdefault("chat_template_kwargs", {})
        if isinstance(ctk, dict) and "enable_thinking" not in ctk:
            ctk["enable_thinking"] = False
    return payload


def build_whisper_prompt(language: str | None, user_prompt: str | None) -> str:
    if language:
        code = language.strip().lower()[:2]
        spoken = f"Language: {LANG_NAMES.get(code, code)}, in its standard writing system. Do not translate."
    else:
        spoken = "Language: as spoken, in its standard writing system."
    parts = [
        "Audio transcription.",
        spoken,
        "Wording: omit fillers and accidental repetitions; keep the remaining spoken wording unchanged.",
        "Formatting: punctuation and capitalization.",
        "Output: transcript only.",
    ]
    if user_prompt:
        parts.append(f"Context hint: {user_prompt.strip()}")
    return " ".join(parts)


def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], bytes | None]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin1") + body
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data")
    fields: dict[str, str] = {}
    file_bytes: bytes | None = None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if name == "file":
            file_bytes = payload
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, file_bytes


def upstream_request(method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(f"{UPSTREAM_URL}{path}", data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_S) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers.items()), e.read()


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class GatewayHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[gateway] {self.address_string()} - {fmt % args}\n")

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(self, code: int, obj: object) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/health", "/v1/health"):
            try:
                code, _, body = upstream_request("GET", "/health")
                self._send(code, body or b'{"status":"ok"}')
            except Exception as e:
                self._send_json(503, {"error": {"message": str(e), "type": "upstream_unavailable"}})
            return
        if self.path == "/v1/models":
            try:
                code, hdrs, body = upstream_request("GET", "/v1/models")
                self._send(code, body, hdrs.get("Content-Type", "application/json"))
            except Exception as e:
                self._send_json(503, {"error": {"message": str(e), "type": "upstream_unavailable"}})
            return
        self._send_json(404, {"error": {"message": f"Not found: {self.path}", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
            return
        body = self.rfile.read(length) if length > 0 else b""

        if self.path == "/v1/chat/completions":
            try:
                payload = json.loads(body.decode("utf-8"))
                payload = normalize_chat_payload(payload)
                if payload.get("stream"):
                    req = urllib.request.Request(
                        f"{UPSTREAM_URL}/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_S) as resp:
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream"))
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.read(4096)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    return
                code, hdrs, rbody = upstream_request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(payload).encode("utf-8"),
                    {"Content-Type": "application/json"},
                )
                self._send(code, rbody, hdrs.get("Content-Type", "application/json"))
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            except Exception as e:
                self._send_json(502, {"error": {"message": str(e), "type": "upstream_error"}})
            return

        if self.path == "/v1/audio/transcriptions":
            try:
                ctype = self.headers.get("Content-Type", "")
                fields, file_bytes = parse_multipart(ctype, body)
                if not file_bytes:
                    self._send_json(400, {"error": {"message": "Missing non-empty 'file' field"}})
                    return
                wav = transcode_to_16k_wav(file_bytes)
                b64 = base64.b64encode(wav).decode("ascii")
                prompt = build_whisper_prompt(fields.get("language"), fields.get("prompt"))
                temp = float(fields.get("temperature", "0.0") or "0.0")
                model = fields.get("model") or DEFAULT_MODEL
                resp_fmt = fields.get("response_format", "json")
                chat_req = {
                    "model": model,
                    "temperature": temp,
                    "max_tokens": int(fields.get("max_tokens", "4096") or "4096"),
                    "stream": False,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                            ],
                        }
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "skip_special_tokens": False,
                }
                code, _, rbody = upstream_request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(chat_req).encode("utf-8"),
                    {"Content-Type": "application/json"},
                )
                if code < 200 or code >= 300:
                    self._send(code, rbody)
                    return
                ans = json.loads(rbody.decode("utf-8"))
                raw_text = ((ans.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                text = strip_thinking(raw_text)
                if resp_fmt == "text":
                    self._send(200, text.encode("utf-8"), "text/plain; charset=utf-8")
                elif resp_fmt == "verbose_json":
                    out = {"task": "transcribe", "language": fields.get("language", ""), "text": text, "usage": ans.get("usage", {})}
                    self._send_json(200, out)
                else:
                    self._send_json(200, {"text": text})
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            except Exception as e:
                self._send_json(502, {"error": {"message": str(e), "type": "upstream_error"}})
            return

        self._send_json(404, {"error": {"message": f"Not found: {self.path}", "type": "invalid_request_error"}})


if __name__ == "__main__":
    srv = ThreadedHTTPServer((LISTEN_HOST, LISTEN_PORT), GatewayHandler)
    sys.stderr.write(f"[gateway] listening on http://{LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_URL}\n")
    srv.serve_forever()
