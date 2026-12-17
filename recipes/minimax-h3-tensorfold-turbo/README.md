# MiniMax H3 Video + Audio (TensorFold CUDA Turbo 8-Step)

Reproduzierbares Zero-Python **TensorFold CUDA** Rezept (`aarch64` / Blackwell `sm_121a`) für **MiniMax H3** (synchronisierte Video- + 32-kHz-Stereo-Audio-Generierung, T2VA & I2VA).

## Kurzprofil

- **Engine:** `tf-h3-video` aus [`lailab-laihub/TensorFold`](https://github.com/lailab-laihub/TensorFold/commit/91012c57215727f44760432e535a58a4ae2cf4ce) (`feat/h3-video-cuda`, Commit `91012c5`, Apache-2.0 / MIT, **0 s Python/JIT**)
- **Profil:** `turbo-fasth3` (`steps=8`, `cfg=1.0`)
- **Speicherbedarf (DGX Spark):** `33 GiB` benötigt / `40 GiB` Spitze (gemessen: `32.15 GiB` resident)
- **Gemessene Geschwindigkeit:** `49.52 s` warm (`768x448` mit 32-kHz-Stereo-Audio; Ladezeit `20.56 s`)
- **Endpunkte:** `GET /health`, `GET /v1/models`, `POST /v1/videos/generations` (`b64_json` oder `mp4`, optional `image_b64` für Image-to-Video+Audio)

## Start

```bash
DRY_RUN=1 ./start.sh
LIZENZ_ANGENOMMEN=minimax-h3-community-2026 ./start.sh
```

Anhalten: `./stop.sh`
