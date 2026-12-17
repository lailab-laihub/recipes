# Abbild für Qwen Image 2.1 Uncensored auf dem Gerät bauen

`start.sh` baut beim ersten Start automatisch das Abbild `lab-qwen-image-21-offen-cu132:d26bb61` aus [`bau/Dockerfile`](Dockerfile), da kein vorgefertigtes Dual-Protokoll-Abbild für ARM64 Blackwell (`sm_121`) existiert.

## Herkunft & Bestandteile

| Teil | Stand |
|---|---|
| `Qwen/Qwen-Image-2.1` Architekturreferenz | Commit `d26bb61231c349cf6b7896fa83353113880e1ba3` |
| Basisabbild | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` |
| Python / `torch.compile` | Ubuntu 24.04 `python3` + `python3-dev` (`Python.h` für Triton-Inductor-JIT) + `gcc`/`g++` |
| Engine & Server (`server/`) | Eigenständige PyTorch-Engine (`qi21_engine.py`, `wan_vae22.py`, `nvfp4_linear.py`, `qi21_server.py`, Apache-2.0) |

## Manuell bauen

```sh
DOCKER_BUILDKIT=1 docker build \
  -t lab-qwen-image-21-offen-cu132:d26bb61 -f bau/Dockerfile .
```
