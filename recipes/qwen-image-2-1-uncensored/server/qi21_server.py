#!/usr/bin/env python3
"""Dual-protocol (ComfyUI + OpenAI Image API) server for Qwen-Image-2.1 Uncensored on DGX Spark (sm_121).

ComfyUI endpoints (matching LAI adapter & bild-qwen-image-21-offen.json):
  - GET  /system_stats
  - POST /prompt
  - GET  /history            and GET /history/{prompt_id}
  - POST /history            (delete/clear)
  - GET  /queue              and POST /queue
  - POST /interrupt
  - POST /upload/image
  - GET  /view

OpenAI Image API endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/images/generations
  - POST /v1/images/edits
"""

from __future__ import annotations

import base64
import email.parser
import email.policy
import http.server
import io
import json
import os
import queue
import re
import socketserver
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qi21_engine import EngineConfig, QwenImage21Engine

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


def parse_size(size: Optional[str], width: Optional[int], height: Optional[int]) -> Tuple[int, int]:
    if width and height:
        w, h = int(width), int(height)
    elif size and "x" in str(size):
        parts = str(size).lower().split("x", 1)
        w, h = int(parts[0]), int(parts[1])
    else:
        w, h = 1360, 768
    w = max(256, min(2048, (w // 16) * 16))
    h = max(256, min(2048, (h // 16) * 16))
    return w, h


def parse_multipart(headers, body: bytes) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, bytes]]]]:
    ctype = headers.get("Content-Type", "")
    raw = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw)
    fields: Dict[str, List[str]] = {}
    files: Dict[str, List[Tuple[str, bytes]]] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename:
                files.setdefault(name, []).append((os.path.basename(filename), payload))
            else:
                fields.setdefault(name, []).append(payload.decode("utf-8", errors="replace"))
    return fields, files


class JobState:
    def __init__(self, prompt_id: str, client_id: str, output_node: str, params: Dict[str, Any]):
        self.prompt_id = prompt_id
        self.client_id = client_id
        self.output_node = output_node
        self.params = params
        self.status_str = "queued"
        self.completed = False
        self.progress = 0
        self.error: Optional[str] = None
        self.outputs: Dict[str, Any] = {}
        self.number = 0


class QI21Service:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.out_dir = os.environ.get("OUTPUT_DIR", os.path.join(self.base_dir, "outputs"))
        self.in_dir = os.environ.get("INPUT_DIR", os.path.join(self.base_dir, "inputs"))
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.in_dir, exist_ok=True)

        precision = os.environ.get("PRECISION", "bf16").strip().lower()
        te_precision = os.environ.get("TE_PRECISION", "bf16").strip().lower()
        compile_dit = env_flag("COMPILE", True)
        turbo = env_flag("TURBO_LORA", False)
        lora_path = os.environ.get(
            "LORA_PATH",
            "/models/lora/chatrlabs-omni-turbo-8step-fp32.safetensors",
        ) if turbo else None

        # Auto-select batched CFG strategy based on sm_121 microbenchmark:
        # fp8 hits a catastrophic M=8160 cuBLASLt cliff -> force batched_cfg=False for fp8/fp8_sel.
        if "BATCHED_CFG" in os.environ:
            batched_cfg = env_flag("BATCHED_CFG", True)
        elif turbo or precision in ("fp8", "fp8_sel"):
            batched_cfg = False
        else:
            batched_cfg = True

        self.precision = precision
        self.te_precision = te_precision
        self.turbo = turbo
        self.default_comfy_cfg = float(os.environ.get("DEFAULT_COMFY_CFG", "1.0" if turbo else "5.0"))
        self.default_steps = int(os.environ.get("DEFAULT_STEPS", "8" if turbo else "25"))
        self.model_id = os.environ.get("MODEL_NAME", "qwen-image-2.1-uncensored")

        cfg = EngineConfig(
            model_root=os.environ.get("MODEL_ROOT", "/models"),
            vae_path=os.environ.get("VAE_PATH", "/models/vae/qwen_image_2.1_vae_bf16.safetensors"),
            fast_load=True,
            prefix_cache=True,
            fuse_weights=True,
            compile_dit=compile_dit,
            compile_vae=False,
            precision=precision,
            te_precision=te_precision,
            te_lru_cache=True,
            batched_cfg=batched_cfg,
            lora_path=lora_path,
            lora_scale=1.0,
        )
        print(f"[qi21-server] Loading QwenImage21Engine (precision={precision}, te={te_precision}, batched_cfg={batched_cfg}, compile={compile_dit}, turbo={turbo})...", flush=True)
        self.engine = QwenImage21Engine(cfg)
        print(f"[qi21-server] Loaded in {self.engine.load_s}s ({self.engine.load_breakdown})", flush=True)

        # Optional warmup shapes before reporting ready
        warmup_shapes = [s.strip() for s in os.environ.get("WARMUP_SHAPES", "1360x768").split(",") if s.strip()]
        for sh in warmup_shapes:
            w, h = parse_size(sh, None, None)
            w_steps = 2
            w_cfg = 1.0 if (turbo or not batched_cfg) else 5.0
            if precision in ("bf16", "nvfp4", "nvfp4_sel") and not turbo:
                w_cfg = 5.0
            t0 = time.perf_counter()
            self.engine.generate("warmup test card", " ", w, h, w_steps, w_cfg, 1)
            print(f"[qi21-server] Warmed shape {w}x{h} in {time.perf_counter()-t0:.2f}s", flush=True)

        self.gpu_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.jobs: Dict[str, JobState] = {}
        self.job_seq = 0
        self.job_queue: "queue.Queue[str]" = queue.Queue()
        self.current_job_id: Optional[str] = None
        self.cancel_ids: set[str] = set()
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def run_generation_sync(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1360,
        height: int = 768,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        seed: Optional[int] = None,
        ref_images: Optional[List[Image.Image]] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        steps = int(steps if steps is not None else self.default_steps)
        cfg_s = float(cfg_scale if cfg_scale is not None else (1.0 if self.turbo else 5.0))
        seed = int(seed if seed is not None else int(time.time() * 1000) % (2**31 - 1))
        with self.gpu_lock:
            return self.engine.generate(prompt, negative_prompt, width, height, steps, cfg_s, seed, ref_images=ref_images)

    def submit_comfy_prompt(self, workflow: Dict[str, Any], client_id: str = "") -> JobState:
        prompt_text = ""
        negative_text = ""
        width, height = 1360, 768
        steps = self.default_steps
        cfg_s = 1.0
        seed = 42
        prefix = "bild"
        output_node = "9"
        ref_paths: List[str] = []

        for nid, node in workflow.items():
            if not isinstance(node, dict):
                continue
            ctype = str(node.get("class_type", ""))
            inp = node.get("inputs") or {}
            if ctype == "TextEncodeQwenImage21":
                prompt_text = str(inp.get("prompt", prompt_text))
                negative_text = str(inp.get("negative_prompt", negative_text))
            elif ctype == "EmptyLatentImage":
                width = int(inp.get("width", width))
                height = int(inp.get("height", height))
            elif ctype == "KSampler":
                seed = int(inp.get("seed", seed))
                steps = int(inp.get("steps", steps))
                cfg_s = float(inp.get("cfg", cfg_s))
            elif ctype == "SaveImage":
                output_node = str(nid)
                prefix = str(inp.get("filename_prefix", prefix))
            elif ctype == "LoadImage" and inp.get("image"):
                fn = os.path.basename(str(inp["image"]))
                p = os.path.join(self.in_dir, fn)
                if os.path.exists(p):
                    ref_paths.append(p)

        # Signed bild-qwen-image-21-offen.json sets cfg:1 for old quantized checkpoint;
        # step90000 lossless requires true CFG=5.0 unless turbo LoRA is active.
        if not self.turbo and cfg_s <= 1.0 and steps >= 15:
            cfg_s = self.default_comfy_cfg

        width, height = parse_size(None, width, height)
        pid = str(uuid.uuid4())
        with self.state_lock:
            self.job_seq += 1
            job = JobState(
                pid,
                client_id,
                output_node,
                {
                    "prompt": prompt_text,
                    "negative_prompt": negative_text,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "cfg_scale": cfg_s,
                    "seed": seed,
                    "prefix": os.path.basename(prefix) or "bild",
                    "ref_paths": ref_paths,
                },
            )
            job.number = self.job_seq
            self.jobs[pid] = job
            self.job_queue.put(pid)
        return job

    def _worker_loop(self):
        while True:
            pid = self.job_queue.get()
            with self.state_lock:
                job = self.jobs.get(pid)
                if job is None or pid in self.cancel_ids:
                    if job is not None:
                        job.status_str = "error"
                        job.completed = True
                        job.error = "cancelled"
                    continue
                self.current_job_id = pid
                job.status_str = "running"
                job.progress = 15

            try:
                p = job.params
                refs = [Image.open(rp).convert("RGB") for rp in p["ref_paths"]]
                img, metrics = self.run_generation_sync(
                    prompt=p["prompt"],
                    negative_prompt=p["negative_prompt"],
                    width=p["width"],
                    height=p["height"],
                    steps=p["steps"],
                    cfg_scale=p["cfg_scale"],
                    seed=p["seed"],
                    ref_images=refs or None,
                )
                with self.state_lock:
                    if pid in self.cancel_ids:
                        job.status_str = "error"
                        job.completed = True
                        job.error = "cancelled"
                        continue
                safe_pref = re.sub(r"[^A-Za-z0-9._-]", "_", p["prefix"])
                fname = f"{safe_pref}_{pid[:8]}.png"
                out_path = os.path.join(self.out_dir, fname)
                img.save(out_path, format="PNG")
                with self.state_lock:
                    job.status_str = "success"
                    job.completed = True
                    job.progress = 100
                    job.outputs = {
                        job.output_node: {
                            "images": [
                                {
                                    "filename": fname,
                                    "subfolder": "",
                                    "type": "output",
                                    "width": p["width"],
                                    "height": p["height"],
                                    "mime_type": "image/png",
                                }
                            ]
                        }
                    }
                    print(f"[qi21-server] Comfy job {pid[:8]} done in {metrics['total_s']}s ({p['width']}x{p['height']}, steps={p['steps']}, cfg={p['cfg_scale']})", flush=True)
            except Exception as exc:
                with self.state_lock:
                    job.status_str = "error"
                    job.completed = True
                    job.error = str(exc)
                print(f"[qi21-server] Comfy job {pid[:8]} error: {exc}", flush=True)
            finally:
                with self.state_lock:
                    if self.current_job_id == pid:
                        self.current_job_id = None

    def make_handler(self):
        svc = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def _send_json(self, code: int, obj: Any):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _send_bytes(self, code: int, ctype: str, data: bytes):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _read_body(self) -> bytes:
                n = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(n) if n > 0 else b""

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if path == "/health":
                    self._send_json(200, {
                        "status": "ok",
                        "model": svc.model_id,
                        "precision": svc.precision,
                        "te_precision": svc.te_precision,
                        "turbo_lora": svc.turbo,
                        "load_s": svc.engine.load_s,
                    })
                    return

                if path == "/v1/models":
                    self._send_json(200, {
                        "object": "list",
                        "data": [{"id": svc.model_id, "object": "model", "owned_by": "nextgen-lab"}],
                    })
                    return

                if path == "/system_stats":
                    free_b, total_b = torch.cuda.mem_get_info(0)
                    self._send_json(200, {
                        "system": {"os": "posix", "python_version": sys.version.split()[0], "pytorch_version": torch.__version__},
                        "devices": [{"name": "cuda:0 NVIDIA GB10", "type": "cuda", "index": 0, "vram_total": total_b, "vram_free": free_b}],
                    })
                    return

                if path == "/queue":
                    with svc.state_lock:
                        running = [[j.number, j.prompt_id] for j in svc.jobs.values() if j.prompt_id == svc.current_job_id]
                        pending = [[j.number, j.prompt_id] for j in svc.jobs.values() if j.status_str == "queued"]
                    self._send_json(200, {"queue_running": running, "queue_pending": pending})
                    return

                if path == "/history" or path.startswith("/history/"):
                    target_id = path[len("/history/"):] if path.startswith("/history/") else None
                    with svc.state_lock:
                        if target_id:
                            job = svc.jobs.get(target_id)
                            if job is None:
                                out = {}
                            else:
                                out = {
                                    target_id: {
                                        "status": {
                                            "status_str": job.status_str,
                                            "completed": job.completed,
                                            "progress": job.progress,
                                            "messages": [[job.error]] if job.error else [],
                                        },
                                        "outputs": job.outputs,
                                    }
                                }
                        else:
                            out = {
                                j.prompt_id: {
                                    "status": {"status_str": j.status_str, "completed": j.completed, "progress": j.progress, "messages": []},
                                    "outputs": j.outputs,
                                }
                                for j in svc.jobs.values()
                            }
                    self._send_json(200, out)
                    return

                if path == "/view":
                    fn = (qs.get("filename") or [""])[0]
                    if not fn or not SAFE_NAME_RE.match(fn):
                        self._send_json(400, {"error": "invalid filename"})
                        return
                    fpath = os.path.join(svc.out_dir, fn)
                    if not os.path.isfile(fpath):
                        self._send_json(404, {"error": "not found"})
                        return
                    with open(fpath, "rb") as f:
                        self._send_bytes(200, "image/png", f.read())
                    return

                self._send_json(404, {"error": "not found"})

            def do_POST(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                body = self._read_body()

                if path == "/prompt":
                    try:
                        req = json.loads(body.decode("utf-8"))
                        wf = req.get("prompt")
                        if not isinstance(wf, dict):
                            self._send_json(400, {"error": "prompt must be a ComfyUI workflow dict"})
                            return
                        job = svc.submit_comfy_prompt(wf, str(req.get("client_id", "")))
                        self._send_json(200, {"prompt_id": job.prompt_id, "number": job.number, "node_errors": {}})
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return

                if path == "/history":
                    try:
                        req = json.loads(body.decode("utf-8")) if body else {}
                        with svc.state_lock:
                            if req.get("clear"):
                                svc.jobs.clear()
                            for pid in req.get("delete", []) or []:
                                j = svc.jobs.pop(pid, None)
                                if j and j.outputs:
                                    for node_out in j.outputs.values():
                                        for item in node_out.get("images", []):
                                            p = os.path.join(svc.out_dir, os.path.basename(item["filename"]))
                                            if os.path.isfile(p):
                                                os.remove(p)
                        self._send_json(200, {})
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return

                if path == "/queue":
                    try:
                        req = json.loads(body.decode("utf-8")) if body else {}
                        with svc.state_lock:
                            for pid in req.get("delete", []) or []:
                                svc.cancel_ids.add(pid)
                        self._send_json(200, {})
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return

                if path == "/interrupt":
                    req = {}
                    try:
                        req = json.loads(body.decode("utf-8")) if body else {}
                    except Exception:
                        pass
                    with svc.state_lock:
                        pid = req.get("prompt_id") or svc.current_job_id
                        if pid:
                            svc.cancel_ids.add(str(pid))
                    self._send_json(200, {})
                    return

                if path == "/upload/image":
                    try:
                        fields, files = parse_multipart(self.headers, body)
                        img_list = files.get("image") or []
                        if not img_list:
                            self._send_json(400, {"error": "missing image field"})
                            return
                        orig_name, raw = img_list[0]
                        clean = re.sub(r"[^A-Za-z0-9._-]", "_", orig_name)
                        fname = f"{uuid.uuid4().hex[:8]}_{clean}"
                        with open(os.path.join(svc.in_dir, fname), "wb") as f:
                            f.write(raw)
                        self._send_json(200, {"name": fname, "subfolder": "", "type": "input"})
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return

                if path == "/v1/images/generations":
                    try:
                        req = json.loads(body.decode("utf-8"))
                        prompt = str(req["prompt"])
                        neg = str(req.get("negative_prompt", ""))
                        w, h = parse_size(req.get("size"), req.get("width"), req.get("height"))
                        steps = req.get("steps")
                        cfg_s = req.get("cfg_scale", req.get("guidance_scale"))
                        seed = req.get("seed")
                        img, metrics = svc.run_generation_sync(prompt, neg, w, h, steps, cfg_s, seed)
                        buf = io.BytesIO()
                        img.save(buf, format="PNG")
                        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        self._send_json(200, {
                            "created": int(time.time()),
                            "data": [{"b64_json": b64, "revised_prompt": prompt}],
                            "metrics": metrics,
                        })
                    except Exception as exc:
                        self._send_json(400, {"error": {"message": str(exc)}})
                    return

                if path == "/v1/images/edits":
                    try:
                        fields, files = parse_multipart(self.headers, body)
                        prompt = (fields.get("prompt") or [""])[0]
                        neg = (fields.get("negative_prompt") or [""])[0]
                        size = (fields.get("size") or [None])[0]
                        w_f = (fields.get("width") or [None])[0]
                        h_f = (fields.get("height") or [None])[0]
                        w, h = parse_size(size, int(w_f) if w_f else None, int(h_f) if h_f else None)
                        steps_f = (fields.get("steps") or [None])[0]
                        cfg_f = (fields.get("cfg_scale") or [None])[0]
                        seed_f = (fields.get("seed") or [None])[0]
                        raw_imgs = files.get("image") or files.get("image[]") or []
                        if not raw_imgs:
                            self._send_json(400, {"error": {"message": "missing image file"}})
                            return
                        refs = [Image.open(io.BytesIO(raw)).convert("RGB") for _, raw in raw_imgs]
                        img, metrics = svc.run_generation_sync(
                            prompt,
                            neg,
                            w,
                            h,
                            int(steps_f) if steps_f else None,
                            float(cfg_f) if cfg_f else None,
                            int(seed_f) if seed_f else None,
                            ref_images=refs,
                        )
                        buf = io.BytesIO()
                        img.save(buf, format="PNG")
                        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        self._send_json(200, {
                            "created": int(time.time()),
                            "data": [{"b64_json": b64, "revised_prompt": prompt}],
                            "metrics": metrics,
                        })
                    except Exception as exc:
                        self._send_json(400, {"error": {"message": str(exc)}})
                    return

                self._send_json(404, {"error": "not found"})

        return Handler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    host = os.environ.get("SERVER_HOST", "127.0.0.1")
    port = int(os.environ.get("SERVER_PORT", "8195"))
    svc = QI21Service()
    srv = ThreadingHTTPServer((host, port), svc.make_handler())
    print(f"[qi21-server] Listening on http://{host}:{port} (ComfyUI + OpenAI Image API)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
