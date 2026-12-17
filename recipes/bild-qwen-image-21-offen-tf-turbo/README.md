# Qwen Image 2.1 Uncensored · TensorFold CUDA Turbo 8-Step (DGX Spark `sm_121`)

Reproduzierbares Pure-CUDA-Fast-Preview-Rezept für **Text-to-Image** (`/v1/images/generations`) mit fest eingefalteter **8-Step-Turbo-LoRA** (`CFG=1.0`) über **`tensorfold-native serve`** – **4,36 s je Bild** ohne Python und mit **0 s JIT-Warmup**.

## Warum TensorFold CUDA v3 statt PyTorch

1. **Zero-Python-Pipeline (`12–21 s` Load, `0 s` JIT):** Direkt-Loader für DiT (`qwen-image-2.1-step90000-BF16`), Qwen3-VL-8B Text-Encoder (inkl. Pre-Norm-Tap und 32-Slot-LRU-Cache) und nativen Wan2.2-64ch-VAE.
2. **1-Pass-NVFP4 + SwiGLU→NVFP4 + pre-packed `sm_121`-MXFP8-FA2:** Quantisiert Aktivierungen direkt beim RMSNorm- bzw. SwiGLU-Ausgang in NVFP4 mit Delay-Amax-Ping-Pong und packt Prefix-K/V einmalig vor den 25 Diffusion-Steps (`99,87 %` GPU Busy laut `nsys`).
3. **Turbo-Vorschau in 4,36 s (14,58× vs. PyTorch-Basis):** Lädt `chatrlabs-omni-turbo-8step-fp32.safetensors` direkt beim Start und rendert in **`4,36 s`** (`PRECISION=nvfp4`, `18,48 GiB`) bzw. **`8,20 s`** (`PRECISION=bf16`, `27,82 GiB`) bei gestochen scharfer deutscher Schrift (etwas weichere Mikrodetails gegenüber den 25-Step-Profilen).

## Starten

```sh
LIZENZ_ANGENOMMEN=qwen-research ./start.sh
```

Optionale Umgebungsvariablen:
- `PRECISION=nvfp4` *(Standard: `4,36 s`, `18,48 GiB` Gewichte)* oder `bf16` *(`8,20 s`, `27,82 GiB` Gewichte)*
- `LORA_SCALE=1.0` *(Gewichtung der Turbo-LoRA)*
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Aufruf ohne Start.

Vollständiger Bericht: [`../../berichte/qwen-image-2-1-uncensored-dgx-spark.md`](../../berichte/qwen-image-2-1-uncensored-dgx-spark.md).
