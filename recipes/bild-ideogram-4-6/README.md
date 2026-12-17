# Ideogram 4.6 dev (DGX Spark / Blackwell `sm_121`)

Reproduzierbares Rezept für **Text-to-Image** und **Mehrschritt-Image-Editing** mit **`ideogram-ai/Ideogram-4.6-dev`** (`9,3 Mrd.` DiT + `Qwen3-VL-8B` + `Flux.2 VAE`) auf dem **NVIDIA DGX Spark (GB10)**.

## Wichtige Optimierungen im Server (`server/ideogram_opts.py`)

1. **Direkter GPU-Safetensors-Loader (`~6,2 s` statt `125 s`):** Umgeht den doppelten 37-GB-FP32-Host-RAM-Peak von Upstream und `device_map`-Seitenfehler über `meta` + `safetensors.torch.load_file(..., device="cuda")` + `assign=True`.
2. **Maskenfreies FlashAttention (`4,2×` schnellere Attention):** Lässt bei `batch_size=1` die redundante dichte `segment_ids`-Maske weg (`attn_mask=None`), die in Upstream-PyTorch `FLASH_ATTENTION` bei `head_dim=256` blockiert.
3. **Invariant Conditioning Hoisting:** Berechnet `llm_cond_proj` (`53248 → 4608`), `ref_latent_proj` und `rotary_emb` einmal vor der 12-Step-Schleife statt 12-mal je Bild.
4. **Blackwell-FP8- & NVFP4-Tensor-Cores + `w13`-SwiGLU-Fusion + `dynamic=True` `torch.compile`:** Nutzt `fuse_mlp_w13` (`w1+w3 → w13`, verlustfrei) zusammen mit `ScaledFP8Linear` (`torch._scaled_mm`, `~150 TFLOP/s`) oder dem nativen **Blackwell-NVFP4-Kernel** ([`server/nvfp4_linear.py`](server/nvfp4_linear.py): Triton `cvt.rn.satfinite.e2m1x2.f32` mit direktem `SWIZZLE_32_4_4` + `scaled_mm`, `~277 TFLOP/s`) inklusive persistentem `TORCHINDUCTOR_CACHE_DIR` unter `/work/.inductor_cache`.
5. **Schneller Magic-Prompt-Sidecar mit verlustfreiem `ngram`-Speculative-Decoding ([`server/merge_magic_prompt.py`](server/merge_magic_prompt.py) + `MAGIC_PROMPT_URL`):** Faltet `magic_prompt_lora` (`r=128`) und `lm_head.safetensors` sauber in `Qwen3-VL-8B` zusammen, sodass ein `vllm`-Sidecar (FP8 + Prefix-Caching + `--speculative-config '{"method":"ngram","num_speculative_tokens":6,"prompt_lookup_max":5,"prompt_lookup_min":2}'`) bis zu **`41,3 tok/s`** erreicht (`88,1 s → 27,2 s` T2I, `33,3 s → 10,7–11,1 s` Edit, ohne 4-Bit-Qualitätsverlust).

6. **Separates TensorFold-CUDA-Rezept:** Eine pythonfreie Zig/CUDA-Fassung mit `6,43 s` T2I / `8,09 s` Edit (`NVFP4`) bzw. `14,4–16,4 s` (`BF16 Lossless`) bei `0 s` JIT-Warmup liegt als eigenes Rezept unter [`../bild-ideogram-4-6-tensorfold/`](../bild-ideogram-4-6-tensorfold/).

## Starten

```sh
LIZENZ_ANGENOMMEN=ideogram-4-6-nc HF_TOKEN=hf_... ./start.sh
```

Optionale Umgebungsvariablen:
- `PRECISION=fp8` *(Standard, ~25 GiB CUDA, ~12,3 s T2I / ~14,9 s Edit, 44,6 dB PSNR)*, `PRECISION=nvfp4` *(Blackwell-FP4-DiT mit ~25,6 GiB CUDA, **~10,2 s T2I / ~12,9 s Edit**)*, `PRECISION=nvfp4-mlp` *(Hybrid)* oder `PRECISION=bf16` *(komplett verlustfrei, ~39 GiB CUDA, ~16,7 s T2I / ~21,0 s Edit)*
- `COMPILE=1` *(Standard, aktiv)* oder `0`
- `MAGIC_PROMPT_DEFAULT=0` *(Standard; per Request mit `"magic_prompt": true` aktivierbar)*
- `MAGIC_PROMPT_URL=http://127.0.0.1:8106/v1` *(optionaler externer OpenAI-Server, z. B. gemergter vLLM-FP8-Sidecar via `server/merge_magic_prompt.py`; sonst In-Process-LoRA)*
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Aufruf ohne Start.

Vollständige Benchmarks, Qualitätsvergleich (inkl. DE/EN-Typografie & Edit-Parität) und Phase-2-TensorFold-Bewertung: [`../../berichte/ideogram-4-6-dgx-spark.md`](../../berichte/ideogram-4-6-dgx-spark.md).
