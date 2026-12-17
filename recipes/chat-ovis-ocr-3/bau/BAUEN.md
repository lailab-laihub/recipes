# Abbild für `chat-ovis-ocr-3` selbst bauen

Das Container-Abbild baut `tensorfold-native` (ARM64 + CUDA `sm_121` Blackwell GB10) reproduzierbar aus Source – inklusive des hier entwickelten TensorCore-FlashAttention-2-Kernels `tf_qv_attention64_tc` sowie exakt gepinnter Bilddecoder (`libjpeg-turbo 3.1.4.1`, `libwebp 1.6.0`).

## Enthaltenes Rezept-Material

- [`Dockerfile`](Dockerfile): Multi-Stage-Build (`nvidia/cuda:13.0.1-devel-ubuntu24.04` → `nvidia/cuda:13.0.1-runtime-ubuntu24.04`).
- [`qwen-vision-tc-attn64.patch`](qwen-vision-tc-attn64.patch): Fügt `tf_qv_attention64_tc` (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, 128 Threads/Block, `PAD=72` Shared Memory, `0` Register-Spills) in `zig/kernels/cuda/qwen_vision.cu` hinzu und wählt ihn bei `head_dim == 64` in `zig/src/vision/qwen_cuda.zig`. Alle bestehenden Kernels (inkl. `tf_qv_attention64` und `tf_qv_attention72`) bleiben binär identisch.

## Manueller Build-Aufruf (falls gewünscht vor `./start.sh`)

```bash
cd ..
DOCKER_BUILDKIT=1 docker build \
  --build-arg TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git \
  --build-arg TENSORFOLD_COMMIT=294f893695205c007b504a6e2bf55f12f9f51161 \
  -t lab-ovis-ocr-3-tensorfold:294f893 \
  -f bau/Dockerfile .
```

Hinweis: `./start.sh` stößt diesen Build automatisch an, sofern das Image lokal noch nicht vorhanden ist (Erstbau dauert je nach Download und `nvcc`-Parallelität ca. 8–10 Minuten; danach startet der Container in ~4,1 s).
