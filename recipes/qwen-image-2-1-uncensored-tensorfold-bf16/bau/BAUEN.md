# Abbild für Qwen Image 2.1 Uncensored (TensorFold CUDA) auf dem Gerät bauen

`start.sh` baut beim ersten Start automatisch das Pure-CUDA-Abbild `lab-qwen-image-21-offen-tensorfold:fdd9445` aus [`bau/Dockerfile`](Dockerfile).

## Herkunft & Bestandteile

| Teil | Stand |
|---|---|
| `lailab-laihub/TensorFold` (Basis: `ashhart/TensorFold`) | Branch `feat/image-serve-cuda`, Commit `fdd9445d1abf1df2982249ebcb8e173399c0888e` (Apache-2.0 / MIT) |
| Basisabbild | `nvidia/cuda:13.0.1-devel-ubuntu24.04` -> `nvidia/cuda:13.0.1-runtime-ubuntu24.04` |
| Ziel-Architektur | `aarch64` / Blackwell `sm_121` (`zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast`) |

## Manuell bauen

```sh
DOCKER_BUILDKIT=1 docker build \
  --build-arg TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git \
  --build-arg TENSORFOLD_REF=fdd9445d1abf1df2982249ebcb8e173399c0888e \
  -t lab-qwen-image-21-offen-tensorfold:fdd9445 -f bau/Dockerfile .
```
