#!/usr/bin/env python3
"""Optimized Multimodal (Text + Vision) System One server for elephant-1 & bison-1."""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError

from decision_opts import OptimizedDecisionEngine
from qev.media import MediaError
from qev.schema import ModelMetadata, ModelMetadataList, SystemOneRequest

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(), format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("decision_server")

ALIASES = {"jev-latest", "jev-preview", "qev-latest"}


def _validation_error(exc: ValidationError) -> JSONResponse:
    detail = [{"loc": ["body", *[str(x) for x in e["loc"]]], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def create_app(engine: OptimizedDecisionEngine, model_name: str, extra_aliases: set[str] | None = None) -> FastAPI:
    app = FastAPI(title="Base Labs SystemOne (Multimodal Lossless Optimized)", version="1.1.0")
    app.state.engine = engine
    app.state.model_name = model_name
    app.state.debias = int(os.environ.get("DEBIAS_DEFAULT", os.environ.get("QEV_DEBIAS", "1")))
    accepted_names = ALIASES | {model_name} | (extra_aliases or set())

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-typesafe-request-id") or f"qev-{uuid.uuid4().hex[:16]}"
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-typesafe-request-id"] = rid
        response.headers["x-qev-server-time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
        return response

    @app.get("/health")
    async def health() -> dict[str, Any]:
        info = engine.info
        return {
            "status": "ok",
            "model": model_name,
            "model_type": info.model_type,
            "multimodal": True,
            "precision": engine.precision,
            "compile_mode": engine.compile_mode,
            "prefix_cache_slots": engine.prefix_cache_slots,
            "prefix_cache_used": len(engine._prefix_cache),
            "fork_mode": info.fork_mode,
            "attention": info.extra.get("attention"),
            "load_s": engine.load_s,
            "prompt_version": info.prompt_version,
        }

    @app.get("/v1/models")
    async def models() -> ModelMetadataList:
        items = [ModelMetadata(name=n, description=f"Multimodal SystemOne decision model ({engine.model_type}, {engine.precision})", release_date="2026-12-16") for n in sorted(accepted_names)]
        return ModelMetadataList(models=items)

    @app.post("/v1/systemone")
    async def systemone(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=422, content={"detail": [{"loc": ["body"], "msg": "invalid JSON", "type": "json_invalid"}]})
        try:
            req = SystemOneRequest.model_validate(body)
        except ValidationError as exc:
            return _validation_error(exc)
        requested = req.model or "jev-latest"
        if requested not in accepted_names:
            return JSONResponse(status_code=404, content={"detail": f"model {requested!r} is not served; available: {sorted(accepted_names)}"})
        debug = bool(request.query_params.get("debug"))
        debias = int(request.query_params.get("debias", app.state.debias))
        media = body.get("media") if isinstance(body, dict) else None
        try:
            response, meta = engine.decide(req, debias=debias, debug=debug, media=media)
        except (ValueError, MediaError) as exc:
            return JSONResponse(status_code=422, content={"detail": [{"loc": ["body"], "msg": str(exc), "type": "value_error"}]})
        response.model = model_name
        payload = response.model_dump()
        payload["qev"] = meta
        return JSONResponse(content=payload)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return f"<h1>SystemOne Multimodal ({model_name})</h1><p>POST /v1/systemone (Text + media) | GET /v1/models | GET /health</p>"

    return app


def _resolve_compile_mode(model_dir: str, compile_raw: str) -> str:
    if compile_raw in ("0", "none", "false", ""):
        return "none"
    if compile_raw == "auto":
        cfg_p = Path(model_dir) / "config.json"
        if cfg_p.exists() and "gemma4" in json.loads(cfg_p.read_text()).get("model_type", ""):
            return "none"
        return "mlp"
    if compile_raw in ("1", "mlp"):
        return "mlp"
    return compile_raw


def main() -> None:
    model_dir = os.environ.get("MODEL_DIR", "/models/m")
    model_name = os.environ.get("MODEL_NAME", Path(model_dir).name)
    precision = os.environ.get("PRECISION", "bf16")
    compile_mode = _resolve_compile_mode(model_dir, os.environ.get("COMPILE", "auto"))
    prefix_cache_slots = int(os.environ.get("PREFIX_CACHE_SLOTS", "8"))
    media_root = os.environ.get("MEDIA_ROOT") or None
    allow_local = os.environ.get("ALLOW_LOCAL_PATHS", "1" if media_root else "0") == "1"
    host = os.environ.get("SERVER_HOST", "0.0.0.0")
    port = int(os.environ.get("SERVER_PORT", "8000"))

    engine = OptimizedDecisionEngine(
        model_dir,
        device="cuda:0",
        precision=precision,
        prefix_cache_slots=prefix_cache_slots,
        compile_mode=compile_mode,
        media_root=media_root,
        allow_local_paths=allow_local,
    )
    short_name = model_name.split("/")[-1]
    app = create_app(engine, model_name=model_name, extra_aliases={short_name, f"baselabs/{short_name}"})
    uvicorn.run(app, host=host, port=port, log_level=os.environ.get("LOG_LEVEL", "info"))


if __name__ == "__main__":
    main()
