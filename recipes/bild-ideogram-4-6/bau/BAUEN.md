# Abbild für Ideogram 4.6 dev auf dem Gerät bauen

`start.sh` baut beim ersten Start automatisch das Abbild `lab-ideogram-4-6-cu130:8d4685d` aus [`bau/Dockerfile`](Dockerfile), weil kein offizielles Container-Abbild von Ideogram existiert.

## Herkunft & Bestandteile

| Teil | Stand |
|---|---|
| `ideogram-oss/ideogram4.6` | Commit `8d4685de27e2ba222dee8c757842c923f4cbb67d` (Apache-2.0) |
| Basisabbild | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` |
| Python / `torch.compile` | Ubuntu 24.04 `python3` + `python3-dev` (`Python.h` zwingend für Triton-Inductor-JIT) + `gcc`/`g++` |
| Server & Optimierungen | `server/server.py` + `server/ideogram_opts.py` (Apache-2.0) |

## Manuell bauen

```sh
DOCKER_BUILDKIT=1 docker build \
  --build-arg IDEOGRAM_REPO=https://github.com/ideogram-oss/ideogram4.6.git \
  --build-arg IDEOGRAM_REF=8d4685de27e2ba222dee8c757842c923f4cbb67d \
  -t lab-ideogram-4-6-cu130:8d4685d -f bau/Dockerfile .
```
