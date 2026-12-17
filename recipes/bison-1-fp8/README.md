# Bison 1 FP8 (`chat-bison-1-fp8`, Multimodal W8A8 Quant + Prefix Cache)

Speichersparende FP8-Variante (37,3–40,9 GiB VRAM, −42 %) für `baselabs/bison-1` (`Gemma 4 31B IT` + `Gemma4VisionModel`) auf NVIDIA DGX Spark (GB10, `sm_121`). Hält Vision-Tower (`Gemma4VisionModel`) und 256-Slot-`SlotLMHead` präzise in BF16/FP32 und erzielt **100 % Top-1-Übereinstimmung** auf allen 27 Text- und 17 Ideogram-Vision-Fragen.

## Wichtigster Fix gegenüber Standard-`OneJev`

`OneJev` erkennt weder `baseten_modeling_overrides` noch den `create_masks_for_generate`-Pfad von `Gemma4Model.forward`, wodurch `bison-1` stillschweigend rein kausal statt `block_bidirectional` ausgewertet wird (bis zu `0,135` Wahrscheinlichkeitsfehler). Dieses Rezept lädt das vollständige Multimodale Modell direkt über `fast_load_multimodal_model` (inkl. Vision-Tower), erzwingt `block_bidirectional` auf allen 10 Full-Attention-Layern sowie die blockweise Vision-Maske in Pass 1 und hält `final_logit_softcapping=30.0` in FP32 exakt.

## Schnellstart

```sh
./start.sh
```

Optionen über Umgebungsvariablen:
- `PRECISION=bf16` (Standard, verlustfrei; `COMPILE=none` erzielt auf **Text und Vision** `100 %` Top-1 bei `max_prob_abs_diff = 1e-6` bzw. `mean_kl_div = 0,0`; `Load ~14,9–18,4 s` statt `409,6–416,1 s`)
- `PRECISION=fp8` (~`37,3–40,9 GiB` VRAM – passt gleichzeitig neben Fish Speech S2 / Drama 3 auf dem DGX Spark; `100 %` Top-1 auf Text & Vision, `max_prob_abs_diff = 0,0104` Text bzw. `0,0307` Vision, Vision-Cache-Hit `2,43 s`)
- `PREFIX_CACHE_SLOTS=8` (`1,77×` Text-Hit / **`3,07×` Vision-Hit (`3,38 s` Eager, `3,41×` / `3,05 s` mit `COMPILE=mlp`)** / **`16,24×` Speedup** auf `12.241` Text-Tokens)

## Multimodaler Aufruf (`POST /v1/systemone`)

Bilder werden per Data-URI (`{"type": "image", "data": "data:image/png;base64,..."}`) im Feld `media` übergeben und per `<image:1>` im `state`-Objekt referenziert.

Details und Messwerte (Text + Ideogram-4.6-Vision): [berichte/decision-models-bison-elephant-dgx-spark.md](../../berichte/decision-models-bison-elephant-dgx-spark.md).
