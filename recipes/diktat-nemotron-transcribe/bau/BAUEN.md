# Abbild für Nemotron 3.5 Transcribe auf TensorFold bauen

Das Abbild enthält zwei aufeinander abgestimmte Schichten:

1. **Schicht 1 (`tensorfold-native`, `127.0.0.1:8199`):** Kompilierte Zig/CUDA-Engine für Blackwell (`sm_121`) auf `aarch64` mit nativem Conformer-/Sortformer-Audio-Encoder (`nemo_audio`), NVFP4-/FP8-/BF16-Salm-Backbone und MTP-Drafter (`TF_NEMOTRON_SALM_DRAFT_COVERAGE=1`).
2. **Schicht 2 (`gateway/server.py`, Port `8000`):** Abhängigkeitfreies Python-Gateway + `ffmpeg`, das sowohl das universelle OpenAI-Whisper-Format (`POST /v1/audio/transcriptions`) als auch das vLLM-/LAI-`nemotron-audio`-Format (`POST /v1/chat/completions`) bedient.

## Quelle

| Teil | Stand |
|---|---|
| TensorFold-Fork | `https://github.com/lailab-laihub/TensorFold.git`, Commit `294f893695205c007b504a6e2bf55f12f9f51161` (`feat/nemotron-transcribe-nvfp4`) |
| Zig-Compiler | `0.17.0` (`aarch64` / `x86_64`) |
| CUDA-Ziel | `sm_121` (`-Doptimize=ReleaseFast`) |
| Basis (Build) | `nvidia/cuda:13.0.1-devel-ubuntu24.04` |
| Basis (Runtime) | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` + `python3` + `ffmpeg` |

## Bau von Hand

Aus dem Ordner dieses Rezepts:

```sh
DOCKER_BUILDKIT=1 docker build -f bau/Dockerfile \
  --build-arg TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git \
  --build-arg TENSORFOLD_REF=294f893695205c007b504a6e2bf55f12f9f51161 \
  -t lab-nemotron-transcribe-tensorfold:294f893-cu130 .
docker image inspect -f '{{.Id}}' lab-nemotron-transcribe-tensorfold:294f893-cu130
```
