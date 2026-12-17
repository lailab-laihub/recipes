#!/usr/bin/env python3
"""OpenAI-compatible Image Generation & Editing HTTP server for Ideogram 4.6 dev.

Endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/images/generations   (application/json: prompt, size, seed, n, magic_prompt, response_format)
  - POST /v1/images/edits         (multipart/form-data: image / image[], prompt, size, seed, magic_prompt, snapback)
"""
from __future__ import annotations

import base64
import email.parser
import email.policy
import http.server
import io
import json
import os
import pathlib
import socketserver
import sys
import threading
import time
import torch
from PIL import Image

from ideogram4.caption_verifier import CaptionVerifier
from ideogram4.lora_magic_prompt import (
    DEFAULT_MAX_NEW_TOKENS,
    SERVER_MODEL_NAME,
    Qwen3VlLoraMagicPrompt,
    Qwen3VlLoraServerMagicPrompt,
    resolve_lora_dir,
)
from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals
from ideogram4.snapback import diff_snapback
from ideogram_opts import (
    HoistedDiTStep,
    ScaledFP8Linear,
    fast_load_pipeline,
    fuse_mlp_w13,
    patch_attention_no_seg_mask,
    quantize_dit_fp8,
    quantize_text_encoder_fp8,
    sdpa_context,
)

MODEL_DIR = os.environ.get("MODEL_DIR", "/models/m")
MODEL_NAME = os.environ.get("MODEL_NAME", "ideogram-4.6-dev")
HOST = os.environ.get("SERVER_HOST", "0.0.0.0")
PORT = int(os.environ.get("SERVER_PORT", "8000"))
PRECISION = os.environ.get("PRECISION", "fp8").strip().lower()  # fp8 | nvfp4 | nvfp4-mlp | bf16
ENABLE_COMPILE = os.environ.get("COMPILE", "1") == "1"
ENABLE_FUSE_W13 = os.environ.get("FUSE_W13", "1") == "1"
ENABLE_MAGIC_PROMPT_DEFAULT = os.environ.get("MAGIC_PROMPT_DEFAULT", "0") == "1"
MAGIC_PROMPT_URL = os.environ.get("MAGIC_PROMPT_URL", "").strip()
MAGIC_PROMPT_MODEL = os.environ.get("MAGIC_PROMPT_MODEL", SERVER_MODEL_NAME).strip() or SERVER_MODEL_NAME
MAGIC_PROMPT_API_KEY = os.environ.get("MAGIC_PROMPT_API_KEY", "").strip() or None
WARMUP_SHAPES = [s.strip() for s in os.environ.get("WARMUP_SHAPES", "1024x1024").split(",") if s.strip()]

GPU_LOCK = threading.Lock()
STATE: dict = {"ready": False, "pipe": None, "hoisted": None, "dit_fn": None, "magic": None, "load_s": 0.0}
VERIFIER = CaptionVerifier()


def parse_size(size_str: str | None) -> tuple[int, int] | None:
    if not size_str or "x" not in size_str:
        return None
    w_s, h_s = size_str.lower().split("x", 1)
    return int(w_s), int(h_s)


def build_natural_caption(prompt: str, is_edit: bool) -> str:
    """Wrap plain text in a valid Ideogram 4.6 structured caption when Magic Prompt is off."""
    stripped = prompt.strip()
    if stripped.startswith("{"):
        try:
            json.loads(stripped)
            return stripped
        except Exception:
            pass
    if is_edit:
        return json.dumps(
            {
                "instruction_caption": {
                    "high_level_instruction": stripped,
                    "content_change_instructions": [{"type": "change", "desc": stripped}],
                    "content_that_stay_the_same": [{"type": "keep", "desc": "Keep all other objects, layout, lighting, and background details unchanged."}],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": [{"type": "keep", "desc": "Preserve the original image style, camera perspective, and visual fidelity."}],
                }
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return json.dumps(
        {
            "high_level_description": stripped,
            "style_description": {
                "aesthetics": "balanced composition, crisp detail, accurate rendering",
                "lighting": "natural realistic lighting matching the described scene",
                "medium": "high-resolution digital render",
                "art_style": "detailed realism",
                "color_palette": [],
            },
            "compositional_deconstruction": {
                "background": "scene background matching the prompt description",
                "elements": [{"type": "obj", "desc": stripped, "color_palette": []}],
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def get_magic_prompt():
    if STATE["magic"] is not None:
        return STATE["magic"]
    lora_path = pathlib.Path(MODEL_DIR) / "magic_prompt_lora"
    if not lora_path.exists():
        return None
    if MAGIC_PROMPT_URL:
        STATE["magic"] = Qwen3VlLoraServerMagicPrompt(
            base_url=MAGIC_PROMPT_URL,
            lora_dir=resolve_lora_dir(MODEL_DIR, weights=False),
            model=MAGIC_PROMPT_MODEL,
            api_key=MAGIC_PROMPT_API_KEY,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        )
        return STATE["magic"]
    import ideogram4.lora_magic_prompt as lmp
    lmp.Fp8Linear = (lmp.Fp8Linear, ScaledFP8Linear)  # type: ignore[misc]
    pipe = STATE["pipe"]
    STATE["magic"] = Qwen3VlLoraMagicPrompt(
        pipe.text_encoder,
        resolve_lora_dir(MODEL_DIR),
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    )
    return STATE["magic"]


def run_generation(
    prompt: str,
    width: int | None,
    height: int | None,
    ref_images: list[Image.Image] | None,
    seed: int,
    num_steps: int = 12,
    use_magic_prompt: bool = False,
    snapback: bool = True,
) -> tuple[Image.Image, dict]:
    pipe = STATE["pipe"]
    hoisted: HoistedDiTStep = STATE["hoisted"]
    dit_fn = STATE["dit_fn"]
    dev = pipe.device

    with GPU_LOCK:
        t0 = time.perf_counter()
        if ref_images and (width is None or height is None):
            width, height = ref_images[0].size
        width = width or 1024
        height = height or 1024

        if use_magic_prompt:
            magic = get_magic_prompt()
            if magic is not None:
                import math
                g = math.gcd(width, height)
                ar = f"{width // g}:{height // g}"
                magic.seed = seed
                caption = magic.expand(prompt, aspect_ratio=ar, reference_images=ref_images)
            else:
                caption = build_natural_caption(prompt, bool(ref_images))
        else:
            caption = build_natural_caption(prompt, bool(ref_images))

        pipe._verify_prompts([caption], raise_on_issues=False)
        sched = get_schedule_for_resolution((height, width), known_mean=1.25, std=2.25, alpha=0.25)
        step_intervals = make_step_intervals(num_steps).to(dev)
        inputs = pipe._build_inputs([caption], [ref_images or []], height=height, width=width)
        llm_features = pipe._encode_text(inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"])

        cond_len = inputs["cond_len"]
        num_image_tokens = inputs["num_image_tokens"]
        grid_h, grid_w = inputs["grid_h"], inputs["grid_w"]
        latent_dim = pipe.conditional_transformer.config.in_channels

        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        z = torch.randn(1, num_image_tokens, latent_dim, dtype=torch.float32, device=dev, generator=gen)
        cond_z_padding = torch.zeros(1, cond_len, latent_dim, dtype=torch.float32, device=dev)

        static_args = hoisted.prepare_static(
            llm_features=llm_features,
            ref_latents=inputs["ref_latents"],
            position_ids=inputs["position_ids"],
            segment_ids=inputs["segment_ids"],
            indicator=inputs["indicator"],
        )

        with torch.no_grad(), sdpa_context("flash"):
            for i in range(num_steps - 1, -1, -1):
                t_val = float(sched(step_intervals[i + 1].unsqueeze(0)).item())
                s_val = float(sched(step_intervals[i].unsqueeze(0)).item())
                t = torch.full((1,), t_val, dtype=torch.float32, device=dev)
                packed_z = torch.cat([cond_z_padding, z], dim=1)
                out = dit_fn(
                    packed_z,
                    t,
                    static_args["cond_bias"],
                    static_args["out_mask"],
                    static_args["cos"],
                    static_args["sin"],
                    static_args["segment_ids"],
                )
                v = out[:, cond_len:]
                z = z + v * (s_val - t_val)

        with torch.no_grad():
            images = pipe._decode(z, grid_h=grid_h, grid_w=grid_w)
            if ref_images and snapback and images[0].size == ref_images[0].size:
                images = [diff_snapback(images[0], ref_images[0])]

        torch.cuda.synchronize(dev)
        return images[0], {"elapsed_s": round(time.perf_counter() - t0, 3), "width": images[0].size[0], "height": images[0].size[1]}


def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], list[bytes]]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin1") + body
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data")
    fields: dict[str, str] = {}
    images: list[bytes] = []
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if name in ("image", "image[]"):
            if payload:
                images.append(payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, images


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class IdeogramHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[ideogram] {self.address_string()} - {fmt % args}\n")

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
            if not STATE["ready"]:
                self._send_json(503, {"status": "loading"})
                return
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_NAME,
                "precision": PRECISION,
                "compiled": ENABLE_COMPILE,
                "load_s": STATE["load_s"],
            })
            return
        if self.path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "ideogram-4.6-dev"}],
            })
            return
        self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

    def do_POST(self) -> None:
        if not STATE["ready"]:
            self._send_json(503, {"error": {"message": "Model still loading"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
            return
        body = self.rfile.read(length) if length > 0 else b""

        if self.path == "/v1/images/generations":
            try:
                req = json.loads(body.decode("utf-8"))
                prompt = str(req.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("Missing prompt")
                sz = parse_size(req.get("size"))
                width, height = sz if sz else (1024, 1024)
                seed = int(req.get("seed", 42))
                steps = int(req.get("steps", 12))
                magic = bool(req.get("magic_prompt", ENABLE_MAGIC_PROMPT_DEFAULT))
                img, meta = run_generation(prompt, width, height, None, seed, steps, magic)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                self._send_json(200, {
                    "created": int(time.time()),
                    "data": [{"b64_json": b64}],
                    "usage": meta,
                })
            except Exception as e:
                self._send_json(400, {"error": {"message": str(e)}})
            return

        if self.path == "/v1/images/edits":
            try:
                ctype = self.headers.get("Content-Type", "")
                fields, img_bytes = parse_multipart(ctype, body)
                prompt = str(fields.get("prompt") or "").strip()
                if not prompt or not img_bytes:
                    raise ValueError("Missing prompt or image")
                refs = [Image.open(io.BytesIO(raw)).convert("RGB") for raw in img_bytes]
                sz = parse_size(fields.get("size"))
                width, height = sz if sz else (None, None)
                seed = int(fields.get("seed", "42"))
                steps = int(fields.get("steps", "12"))
                magic = fields.get("magic_prompt", "1" if ENABLE_MAGIC_PROMPT_DEFAULT else "0") in ("1", "true", "True")
                snapback = fields.get("snapback", "1") not in ("0", "false", "False")
                img, meta = run_generation(prompt, width, height, refs, seed, steps, magic, snapback=snapback)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                self._send_json(200, {
                    "created": int(time.time()),
                    "data": [{"b64_json": b64}],
                    "usage": meta,
                })
            except Exception as e:
                self._send_json(400, {"error": {"message": str(e)}})
            return

        self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})


def initialize() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    pipe = fast_load_pipeline(MODEL_DIR, device=dev, dtype=torch.bfloat16)
    patch_attention_no_seg_mask(pipe.conditional_transformer, force_flash=True)
    if ENABLE_FUSE_W13:
        fuse_mlp_w13(pipe.conditional_transformer)
    if PRECISION == "fp8":
        quantize_dit_fp8(pipe.conditional_transformer, "fp8-scaledmm")
        quantize_text_encoder_fp8(pipe.text_encoder, "fp8-scaledmm")
    elif PRECISION in ("nvfp4", "nvfp4-mlp"):
        quantize_dit_fp8(pipe.conditional_transformer, PRECISION)
        quantize_text_encoder_fp8(pipe.text_encoder, "fp8-scaledmm")
    elif PRECISION != "bf16":
        raise ValueError(f"Unsupported PRECISION={PRECISION!r}; expected fp8, nvfp4, nvfp4-mlp, or bf16")
    hoisted = HoistedDiTStep(pipe.conditional_transformer)
    dit_fn = hoisted
    if ENABLE_COMPILE:
        dit_fn = torch.compile(hoisted, mode="default", dynamic=True)
        pipe.autoencoder.decoder = torch.compile(pipe.autoencoder.decoder, mode="default")
        pipe.autoencoder.encoder = torch.compile(pipe.autoencoder.encoder, mode="default")
    STATE.update({"pipe": pipe, "hoisted": hoisted, "dit_fn": dit_fn, "load_s": round(time.perf_counter() - t0, 2)})

    for shape in WARMUP_SHAPES:
        sz = parse_size(shape)
        if sz:
            w, h = sz
            img, _ = run_generation("warm red square on cream paper", w, h, None, seed=0, num_steps=2, use_magic_prompt=False)
            run_generation("make it dark blue", w, h, [img], seed=0, num_steps=2, use_magic_prompt=False)
    STATE["ready"] = True
    sys.stderr.write(f"[ideogram] ready in {time.perf_counter() - t0:.1f}s (load={STATE['load_s']}s precision={PRECISION} compile={ENABLE_COMPILE})\n")


if __name__ == "__main__":
    initialize()
    srv = ThreadedHTTPServer((HOST, PORT), IdeogramHandler)
    sys.stderr.write(f"[ideogram] listening on http://{HOST}:{PORT}\n")
    srv.serve_forever()
