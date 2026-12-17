# Qwen Image 2.1 Uncensored · TensorFold CUDA Lossless BF16 (DGX Spark `sm_121`)

Reproduzierbares Pure-CUDA-Rezept für **Text-to-Image** (`/v1/images/generations`) mit den unveränderten verlustfreien **BF16-Gewichten** (`step90000`) von **Qwen-Image-2.1 Uncensored** über **`tensorfold-native serve`** – komplett ohne Python und mit **0 s JIT-Warmup**.

## Warum TensorFold CUDA v3 statt PyTorch

1. **Zero-Python-Pipeline (`12–21 s` Load, `0 s` JIT):** Direkt-Loader für DiT (`qwen-image-2.1-step90000-BF16`), Qwen3-VL-8B Text-Encoder (inkl. Pre-Norm-Tap und 32-Slot-LRU-Cache) und nativen Wan2.2-64ch-VAE.
2. **1-Pass-NVFP4 + SwiGLU→NVFP4 + pre-packed `sm_121`-MXFP8-FA2:** Quantisiert Aktivierungen direkt beim RMSNorm- bzw. SwiGLU-Ausgang in NVFP4 mit Delay-Amax-Ping-Pong und packt Prefix-K/V einmalig vor den 25 Diffusion-Steps (`99,87 %` GPU Busy laut `nsys`).
3. **Verlustfreie BF16-Qualität schneller als kompiliertes PyTorch:** **`45,3–45,8 s`** bei `25 Steps`, `CFG=5.0` (`27,82 GiB` Gewichte, `v0_cfg cos 0,99989`, `55,25 dB` VAE-PSNR) — schneller als unsere kompilierte PyTorch-BF16-Baseline (`47,23 s`) bei **0 s** `torch.compile`-JIT. Teilt sich denselben Modell-Cache wie die NVFP4- und Turbo-Rezepte.

## Starten

```sh
LIZENZ_ANGENOMMEN=qwen-research ./start.sh
```

Optionale Umgebungsvariablen:
- `PRECISION=bf16` *(Standard: verlustfrei, `27,82 GiB` Gewichte)* oder `nvfp4-sel` / `nvfp4-hybrid` / `nvfp4`
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Aufruf ohne Start.

Vollständiger Bericht: [`../../berichte/qwen-image-2-1-uncensored-dgx-spark.md`](../../berichte/qwen-image-2-1-uncensored-dgx-spark.md).
