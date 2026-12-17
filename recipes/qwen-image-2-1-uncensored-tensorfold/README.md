# Qwen Image 2.1 Uncensored · TensorFold CUDA (DGX Spark `sm_121`)

Reproduzierbares Pure-CUDA-Rezept für **Text-to-Image** (`/v1/images/generations`) mit der echten, verlustfreien **BF16-Basis** (`step90000`) von **Qwen-Image-2.1 Uncensored** über **`tensorfold-native serve`** – komplett ohne Python und mit **0 s JIT-Warmup**.

## Warum TensorFold CUDA v3 statt PyTorch

1. **Zero-Python-Pipeline (`12–21 s` Load, `0 s` JIT):** Direkt-Loader für DiT (`qwen-image-2.1-step90000-BF16`), Qwen3-VL-8B Text-Encoder (inkl. Pre-Norm-Tap und 32-Slot-LRU-Cache) und nativen Wan2.2-64ch-VAE.
2. **1-Pass-NVFP4 + SwiGLU→NVFP4 + pre-packed `sm_121`-MXFP8-FA2:** Quantisiert Aktivierungen direkt beim RMSNorm- bzw. SwiGLU-Ausgang in NVFP4 mit Delay-Amax-Ping-Pong und packt Prefix-K/V einmalig vor den 25 Diffusion-Steps (`99,87 %` GPU Busy laut `nsys`).
3. **Deutlicher Speedup bei scharfer deutscher Typografie:** **`21,3–21,5 s`** in `PRECISION=nvfp4` (`2,96×` vs. PyTorch-Basis, `+23 %` schneller als PyTorch-NVFP4 bei nur `18,48 GiB` Gewichten), **`22,68 s`** in `nvfp4-hybrid` und **`45,3–45,8 s`** komplett verlustfrei in `bf16` (mit optionalem 8-Step-Turbo-LoRA **`4,36 s`**).

## Starten

```sh
LIZENZ_ANGENOMMEN=qwen-research ./start.sh
```

Optionale Umgebungsvariablen:
- `PRECISION=nvfp4` *(Standard: `21,3–21,5 s`, `18,48 GiB` Gewichte)*, `nvfp4-hybrid` *(`22,68 s`)*, `nvfp4-sel` *(`27,69 s`)* oder `bf16` *(komplett verlustfrei, `45,3–45,8 s`, `27,82 GiB`)*
- `LORA_PATH=/pfad/zu/turbo-8step.safetensors` *(optional, aktiviert 8-Step-Turbo `4,36 s`)*
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Aufruf ohne Start.

Vollständiger Bericht: [`../../berichte/qwen-image-2-1-uncensored-dgx-spark.md`](../../berichte/qwen-image-2-1-uncensored-dgx-spark.md).
