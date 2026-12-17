# Abbild für Elephant 1 (Qwen3.5-9B Decision Model, BF16 Lossless) auf dem Gerät bauen

`start.sh` baut beim ersten Start automatisch das Abbild `lab-decision-systemone-cu130:81ce62f` aus [`bau/Dockerfile`](Dockerfile).

## Bestandteile

| Teil | Stand |
|---|---|
| `OmniJev/OneJev` | Commit `81ce62f1597c91e46767d4d02d6ac2e18534fe94` (Apache-2.0) |
| Basisabbild | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` + PyTorch `cu130` + `transformers>=5.27.0` + `flash-linear-attention>=0.6.1` |
| Triton / `torch.compile` | `python3-dev` + `gcc`/`g++` für Inductor-JIT |
| Optimierte Engine & API | `server/decision_opts.py` + `server/decision_server.py` |

## Manuell bauen

```sh
DOCKER_BUILDKIT=1 docker build \
  --build-arg ONEJEV_REPO=https://github.com/OmniJev/OneJev.git \
  --build-arg ONEJEV_REF=81ce62f1597c91e46767d4d02d6ac2e18534fe94 \
  -t lab-decision-systemone-cu130:81ce62f -f bau/Dockerfile .
```
