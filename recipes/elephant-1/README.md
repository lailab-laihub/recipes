# Elephant 1 (`chat-elephant-1`, Multimodal BF16 Lossless + Fast-Load + LRU Prefix Cache)

Verlustfrei optimiertes, **voll multimodales (Text + Vision)** System-One-Rezept für `baselabs/elephant-1` (`Qwen3.5-9B` + Vision-Encoder, `16,59–17,17 GiB` VRAM) auf NVIDIA DGX Spark (GB10, `sm_121`).

## Schnellstart

```sh
./start.sh
```

Optionen über Umgebungsvariablen:
- `PRECISION=bf16` (Standard, verlustfrei; `COMPILE=mlp` erzielt `1.651 ms` Text Cold / `949 ms` Hit bzw. **`3.167 ms` Vision Cold / `766 ms` Vision-Hit = `4,23×`** bei `100 %` Top-1 auf 17 Ideogram-Vision-Fragen)
- `PRECISION=fp8` (~`10,16–10,17 GiB` VRAM inkl. Vision-Tower, Opt-in W8A8 über `torch._scaled_mm` nur auf Decoder-Linears)
- `COMPILE=mlp` (Standard) oder `COMPILE=none`
- `PREFIX_CACHE_SLOTS=8` (In-Memory-Prefix-Cache für Text- und Bild-Prefixes)

## Multimodaler Aufruf (`POST /v1/systemone`)

Bilder werden direkt per Data-URI (`{"type": "image", "data": "data:image/png;base64,..."}`) im Feld `media` übergeben und über `<image:1>` im `state`-Objekt referenziert (Container bleibt im `--internal`-Netz).

Details und Messwerte (Text + Ideogram-4.6-Vision): [berichte/decision-models-bison-elephant-dgx-spark.md](../../berichte/decision-models-bison-elephant-dgx-spark.md).
