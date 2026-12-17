# Qwen Image 2.1 Uncensored (DGX Spark / Blackwell `sm_121`)

Reproduzierbares Rezept für **Text-to-Image** und **Image-Editing** mit der echten, verlustfreien **BF16-Basis** von **Qwen-Image-2.1 Uncensored** (`chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized` `step90000-BF16` + `Huihui-Qwen3-VL-8B-Instruct-abliterated` + `Wan2.2 64ch VAE`) auf dem **NVIDIA DGX Spark (GB10)**.

## Wichtige Optimierungen (`server/qi21_engine.py`, `server/qi21_server.py`)

1. **20× schnellerer Kaltstart (`140,0 s → 7,06 s`):** Direkte `meta`-Initialisierung + `safetensors.torch.load_file(..., device="cuda")` für alle drei Komponenten (DiT, 4-Shard Qwen3-VL-8B und Wan2.2-VAE) ohne CPU-Staging.
2. **Pre-Norm-TE-Abgriff & LRU-Cache:** Greift exakt `language_model.layers[-1]` vor `language_model.norm` ab (`transformers 5.x`-Fix gemäß `Qwen-Image-2.1`) und hält Prompts im LRU-Cache (`0,17 s → 0,08 s`).
3. **Verlustfreie BF16-Pipeline (`47,23 s`, `1,35×` vs. Baseline):** Step-unabhängiger Prefix-K/V-Cache über alle 32 Blöcke, Gewichts-Fusion (`qkv`, `gate_up`), `B=2` Batched-Linear-CFG mit getrenntem maskenfreiem FlashAttention (`attn_mask=None`) und `torch.compile(dynamic=True)` inklusive persistentem Inductor-Cache.
4. **Blackwell `sm_121`-Erkenntnis & selektives NVFP4 / FP8:** Ein Mikrobenchmark zeigte, dass RowWise-FP8 (`torch._scaled_mm`) bei `M=8160` (`B=2`) auf die doppelte BF16-Laufzeit einbricht (`61,67 s`) – **`PRECISION=fp8_sel`** (`M=4080`, `img_mlp.out` in BF16) läuft in **`35,03 s`** (**1,81×**). **`PRECISION=nvfp4_sel`** + **`TE_PRECISION=fp8`** nutzt unseren Triton-/PTX-Blackwell-FP4-Kernel (`cutlass3x_sm120_bstensorop`) auf `QKV`/`Out`/`MLP w13` und hält die sensible `MLP out` (`12288→4096`) in BF16: **`29,58 s`** (**2,15×** schneller) bei nur **`18,12 GiB` Peak VRAM** (**−42,5 %** Speicher).
5. **Dual-Protokoll + Auto-CFG-Schutz (`ComfyUI` + `OpenAI` auf `:8195`):** Bedient gleichzeitig ComfyUI (`/system_stats`, `/prompt`, `/history`, `/view`, `/upload/image`) und OpenAI (`/v1/images/generations`, `/v1/images/edits`). Erhöht bei unverändert signierten ComfyUI-Workflows (`cfg: 1`) für un-distilltes `step90000` automatisch auf `CFG=5.0`, damit deutsche Typografie gestochen scharf bleibt.

## Starten

```sh
LIZENZ_ANGENOMMEN=qwen-research ./start.sh
```

Optionale Umgebungsvariablen:
- `PRECISION=bf16` *(Standard: komplett verlustfrei, `47,23 s`, `31,64 GiB`)*, `PRECISION=nvfp4_sel` *(`29,58 s` mit `TE_PRECISION=fp8`, `18,12 GiB`)*, `PRECISION=nvfp4` *(`26,44 s`)* oder `PRECISION=fp8_sel` *(`35,03 s`, `26,64 GiB`)*
- `TE_PRECISION=bf16` *(Standard)* oder `fp8`
- `COMPILE=1` *(Standard, aktiv)* oder `0`
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Befehl ohne Start.

## Separates TensorFold-CUDA-Rezept

Eine reine Zig/CUDA-Fassung (`tensorfold-native serve`, `0 s` JIT, `21,3–21,5 s` NVFP4 bzw. `45,3–45,8 s` BF16) liegt als eigenständiges Rezept unter [`../bild-qwen-image-21-offen-tensorfold/`](../bild-qwen-image-21-offen-tensorfold/).

Vollständiger Bericht: [`../../berichte/qwen-image-2-1-uncensored-dgx-spark.md`](../../berichte/qwen-image-2-1-uncensored-dgx-spark.md).
