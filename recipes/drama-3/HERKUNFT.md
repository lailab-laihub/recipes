# Herkunft: stimmen-fish-speech

| Teil | Quelle | Stand |
|---|---|---|
| Modell | https://huggingface.co/fishaudio/drama-3 | Revision `78e5ab79e49aa9a25abe8799eff2c4d73a1c3216`, Prüfliste `pruefsummen/modell.sha256` (24 Dateien, 41,5 GB), SHA-256 der Liste `141023ae2dce312f700b958f9747fd6a6c6fd32813b4428b2b1e4866b270fef0` |
| Engine | https://github.com/lailab-laihub/TensorFold | Branch `feat/drama3-gb10-optimized`, Commit `d51c958b72a74fc1fc37f00c7727168d0a298c0f` (Dense-FP8 + async/chunked 16-Frame-Codec auf `sm_121`) |
| Lizenz | Datei `LICENSE` im Modell | Fish Audio Community License 1.0 vom 13.10.2026, SHA-256 `733a32442087acbda12ecafe8e71eb8ee5890c89b50ce7ac4ea3777faa3c823e`; Text `lizenzen/LICENSE` |
| Abbild | auf dem Gerät gebaut nach `bau/BAUEN.md` | Digest erst nach dem ersten gemessenen Container-Bau; `rezept.json` nennt bis dahin `sha256:000…0` |

## Warum TensorFold statt PyTorch/Fish-Speech

Auf NVIDIA DGX Spark (`aarch64`, Blackwell `sm_121`) läuft Upstream-PyTorch nur im nicht-streamenden FP8-Pfad mit ~0,78× Echtzeit (~302 s Kaltstart, ~61 GiB Host-Peak). TensorFold kompiliert einen nativen Zig/CUDA-Graphen für Drama 3 und ergänzt im Deepdive-Branch:

1. **`TF_DRAMA_PREFILL_ROWS=128` & `TF_DRAMA_REFERENCE_CACHE=16`:** Batched Prefill und persistenter In-VRAM-Cache für KV- und DeltaNet-Zustände von Referenzstimmen senken TTFA bei geklonten Stimmen auf ~113–228 ms.
2. **`TF_DRAMA_DENSE_FP8=all` (`16d7f7da`):** Packt die dichten Projektionen (Attention, Shared Expert, Audio-Tower-Projektionen) als per-128-Block-FP8 (~36,37 GB auf Platte) ohne Hörverlust (`0,73 %` DE WER).
3. **Chunked Async Codec (`d51c958b`):** Decodiert bis zu 16 Audio-Frames am Stück überlappt zu den nächsten Transformer-Runden (`45,53 fps` / `2,11×` Echtzeit bei `max_16bit_lsb_diff = 1` gegenüber Frame-für-Frame-Decode).
