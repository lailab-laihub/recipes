# Ideogram 4.6 dev · TensorFold CUDA Lossless BF16 (DGX Spark `sm_121`)

Reproduzierbares Pure-CUDA-Rezept für **Text-to-Image** (`/v1/images/generations`) und **Image-Editing** (`/v1/images/edits`) mit unveränderten verlustfreien **`ideogram-ai/Ideogram-4.6-dev`** BF16-Gewichten über **`tensorfold-native serve`** – komplett ohne Python und mit **0 s JIT-Aufwärmzeit**.

## Warum TensorFold CUDA statt PyTorch

1. **Zero-Python Text-Encoder (`0,10 s` statt `1,84–2,13 s`):** Führt die 36 DeepStack-Qwen3-VL-8B-Schichten direkt in nativem CUDA/cuBLASLt aus.
2. **Pre-Packed `sm_121`-MXFP8-FlashAttention-2 (`D=256`) & 1-Pass-NVFP4:** Packt `Q`/`K`/`V` direkt nach dem RoPE-Kernel in das Blackwell-Tensor-Core-Layout (`0,83 ms` statt `3,96 ms` in BF16 FA2) und fusioniert Sandwich-Norm + Delayed-Amax-Quantisierung zwischen benachbarten Layern.
3. **Nativer 2D-Flux.2-VAE (`57,92 dB` PSNR):** Decodiert 1024×1024 in `0,62 s` und unterstützt `/v1/images/edits` (Multipart + JSON Base64).
4. **Verlustfreie Präzision & Speedup:** **`14,4–16,4 s`** T2I / **`19,8 s`** Edit in `PRECISION=bf16` (**1,72×** vs. PyTorch-Upstream bei `0,99954` Edit-SSIM und `48,29 dB` PSNR, **`31,54 GiB`** Gewichte). Teilt sich denselben Hugging-Face-Cache wie die NVFP4-Variante (`bild-ideogram-4-6-tensorfold`).

## Starten

```sh
LIZENZ_ANGENOMMEN=ideogram-4-6-nc HF_TOKEN=hf_... ./start.sh
```

Optionale Umgebungsvariablen:
- `PRECISION=bf16` *(Standard: verlustfrei, `31,54 GiB` Gewichte)* oder `nvfp4` / `nvfp4-hybrid` / `nvfp4-sel`
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Aufruf ohne Start.

Vollständige Benchmarks & Kernel-Details: [`../../berichte/ideogram-4-6-dgx-spark.md`](../../berichte/ideogram-4-6-dgx-spark.md).
