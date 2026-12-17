# Herkunft von OvisOCR3 (`chat-ovis-ocr-3`)

- **Modell:** [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (`Qwen3_5ForConditionalGeneration`, 0,8B Parameter, `BF16`), Revision `5b252386ba615bd464a5a26597560eaba87dae5c`.
- **Basismodell:** [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Apache-2.0).
- **Lizenz:** `Apache-2.0` ([`lizenzen/LICENSE.txt`](lizenzen/LICENSE.txt), SHA-256 `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a`).
- **Inferenz-Engine:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) über [`lailab-laihub/TensorFold`](https://github.com/lailab-laihub/TensorFold) (`v1.4.3`, Commit `294f893695205c007b504a6e2bf55f12f9f51161`), lokal gepatcht um einen nativen Blackwell/Ampere-TensorCore-FlashAttention-2-Kernel für Qwen3.5-Vision (`tf_qv_attention64_tc`, [`bau/qwen-vision-tc-attn64.patch`](bau/qwen-vision-tc-attn64.patch), Upstream PR [#9673](https://github.com/ashhart/TensorFold/pull/9673)).
- **Bilddecoder-Bibliotheken:** Exakt gepinnte ARM64-Shared-Libraries [`libjpeg-turbo` (`3.1.4.1`)](https://github.com/libjpeg-turbo/libjpeg-turbo) und [`libwebp` (`v1.6.0`)](https://chromium.googlesource.com/webm/libwebp), gebaut aus Source in [`bau/Dockerfile`](bau/Dockerfile), sodass PNG, JPEG und WebP ohne Format-Fallback funktionieren.
- **Ausführlicher Optimierungsbericht:** [`../../berichte/ovisocr3-dgx-spark-tensorfold.md`](../../berichte/ovisocr3-dgx-spark-tensorfold.md).
