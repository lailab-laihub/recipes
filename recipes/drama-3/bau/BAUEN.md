# Abbild für Fish Audio Drama 3 auf TensorFold bauen

Das Rezept nutzt `tensorfold-native` aus dem optimierten GB10-Branch `feat/drama3-gb10-optimized` (`lailab-laihub/TensorFold`), kompiliert für `aarch64` und Blackwell `sm_121`. `start.sh` baut das Abbild beim ersten Start automatisch über `bau/Dockerfile`.

## Quelle

| Teil | Stand |
|---|---|
| TensorFold | https://github.com/lailab-laihub/TensorFold, Branch `feat/drama3-gb10-optimized`, Commit `d51c958b72a74fc1fc37f00c7727168d0a298c0f` |
| Optimierungen | `TF_DRAMA_DENSE_FP8=all` (per-128-Block FP8 für Dense-/Audio-Tower-Projektionen), chunked/async-overlapped Codec (`max_chunk=16`), `TF_DRAMA_PREFILL_ROWS=128`, `TF_DRAMA_REFERENCE_CACHE=16` |
| Zig | `0.17.0` (`zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast`) |
| Basis CUDA Build | `nvidia/cuda:13.0.1-devel-ubuntu24.04` |
| Basis CUDA Runtime | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` |

## Schritte von Hand

```sh
DOCKER_BUILDKIT=1 docker build -f bau/Dockerfile \
  --build-arg TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git \
  --build-arg TENSORFOLD_REF=d51c958b72a74fc1fc37f00c7727168d0a298c0f \
  -t lab-drama-3-tensorfold:d51c958-cu130 .
docker image inspect -f '{{.Id}}' lab-drama-3-tensorfold:d51c958-cu130
```

Danach startet `ABBILD=<Abbild-ID> LIZENZ_ANGENOMMEN=fish-audio-community-1.0 ./start.sh` genau dieses Abbild.

## Hinweis zum Digest

Die Performance- und Qualitätsmessungen auf dem DGX Spark erfolgten bare-metal mit exakt demselben Commit-Stand (`2abb538f` / `16d7f7da` + `1fe7cee7` / `d51c958b`). Der Docker-Container-Digest in `rezept.json` bleibt ein Platzhalter (`sha256:000…0`), bis ein separater Container-Messlauf diesen Digest festhält.
