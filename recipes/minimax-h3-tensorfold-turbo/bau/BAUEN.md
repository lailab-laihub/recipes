# Abbild für MiniMax H3 Video + Audio (TensorFold CUDA) auf dem Gerät bauen

`start.sh` baut beim ersten Start automatisch das Pure-CUDA-Abbild `lab-minimax-h3-tensorfold:91012c5` aus [`bau/Dockerfile`](Dockerfile).

## Herkunft & Bestandteile

| Teil | Stand |
|---|---|
| `lailab-laihub/TensorFold` (Basis: `ashhart/TensorFold`) | Branch `feat/h3-video-cuda`, Commit `91012c57215727f44760432e535a58a4ae2cf4ce` (Apache-2.0 / MIT) |
| Basisabbild | `nvidia/cuda:13.0.1-devel-ubuntu24.04` -> `nvidia/cuda:13.0.1-runtime-ubuntu24.04` + `ffmpeg` (H.264/AAC-Muxing) |
| Ziel-Architektur | `aarch64` / Blackwell `sm_121a` (`zig build h3-video-cuda -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast`) |

## Manuell bauen

```sh
DOCKER_BUILDKIT=1 docker build \
  --build-arg TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git \
  --build-arg TENSORFOLD_REF=91012c57215727f44760432e535a58a4ae2cf4ce \
  -t lab-minimax-h3-tensorfold:91012c5 -f bau/Dockerfile .
```
