# `chat-ovis-ocr-3`: OvisOCR3 (0,8B Vision-OCR) auf TensorFold `sm_121`

Verlustfreier **BF16**-Drop-in-Ersatz für das bisherige vLLM-basierte OvisOCR3 (`pkihub-texterkennung` / `texterkennung-ovis`) auf dem NVIDIA DGX Spark (GB10, `aarch64`, `sm_121`).

## Was bringt das Rezept?

- **4,10 s Kaltstart** statt 127,6 s in vLLM (**31,1× schneller**).
- **6,61 GiB Device-Speicher** im Ruhezustand (`--parallel 8`) statt `32,4 GiB` bei unbegrenzten TensorFold-Streams (und weniger als `vllm-tuned` mit `10,77 GiB`).
- **4,11× schnellere TTFT** (im gespiegelten `B → C → C → B`-Test `1.320,7 ms → 321,5 ms` bei kaltem Cache; `193,3 ms` mit Warm-/Cache-Hits) durch den neuen TensorCore-FlashAttention-2-Vision-Kernel `tf_qv_attention64_tc` (`15,56×` Median-Kernel-Speedup im `nsys`-Trace, `0` Register-Spills).
- **Copy-Drafting inklusive:** bis zu **233,5 tok/s** auf strukturierten Tabellen (`table_en_png`: `7,16 s` statt `15,17 s` in vLLM = **2,12× schneller**) und **492,1 tok/s** bei `CONC=8` (`10,76 s` statt `15,14 s` = **1,41×**).
- **Verlustfreie Parität (`CER = 0,0000`):** Byte- und SHA-256-identische Ausgaben auf PNG, JPEG und WebP gegenüber `vLLM` (BF16).

## Schnellstart

```bash
./start.sh              # Modell prüfen, Abbild einmalig bauen, Container im internen Netz starten & PNG-Probe prüfen
DRY_RUN=1 ./start.sh    # Zeigt nur den Docker-Befehl
./stop.sh               # Container stoppen & entfernen (Modell, Image & Cache bleiben erhalten)
```

## LAI-Integration (`openai-vision`)

Das Rezept stellt `POST /v1/chat/completions`, `GET /v1/models` und `GET /health` unter Modellnamen `texterkennung` bereit – exakt passend zu `lai/x/src/adapter/ocr.ts` (`temperature: 0`, `chat_template_kwargs: { enable_thinking: false }`, `image/png`, `image/jpeg`, `image/webp`). Hinweis zu Großgrafiken: TensorFold kappt Einzelbilder in `vision_inputs.zig` bei `4096` Vision-Tokens (`max_tokens_one`); übliche A4-Belege (`1150–2352` Tokens) bleiben vollständig unbeschnitten.

Weitere Details und alle Messwerte stehen im Bericht [`../../berichte/ovisocr3-dgx-spark-tensorfold.md`](../../berichte/ovisocr3-dgx-spark-tensorfold.md).
