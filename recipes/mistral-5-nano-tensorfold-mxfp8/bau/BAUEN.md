# Container bauen (chat-mistral-5-nano-tf-mxfp8)

`./start.sh` baut das Image `lab-mistral5-tensorfold:b05249c` automatisch einmalig aus [`lailab-laihub/TensorFold@b05249c9`](https://github.com/lailab-laihub/TensorFold/commit/b05249c925fccc1cca76031f7902e8f22b66b83a) (Basis: [TensorFold](https://tensorfold.dev/) von Ash Hart) mit Zig 0.17.0 und CUDA 13 (`sm_121a`).

Manueller Bau:
```bash
DOCKER_BUILDKIT=1 docker build -t lab-mistral5-tensorfold:b05249c -f bau/Dockerfile .
```
