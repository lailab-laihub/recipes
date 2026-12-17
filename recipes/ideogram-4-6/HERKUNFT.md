# Herkunft und Bestandteile (`bild-ideogram-4-6`)

| Bestandteil | Quelle / Basis | Lizenz |
|---|---|---|
| **Modell** (`Ideogram-4.6-dev`) | [Hugging Face](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), Revision `3293483fef40536b15b2edbb9696ecb870432493` | Ideogram 4.6 Non-Commercial (`lizenzen/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL.txt`, SHA-256 `e964eeed3f8830082eb447afb4353a17969d3463da6c6cb8fad8737551957597`) |
| **Referenz-Inferenzcode** (`ideogram4`) | [ideogram-oss/ideogram4.6](https://github.com/ideogram-oss/ideogram4.6), Commit `8d4685de27e2ba222dee8c757842c923f4cbb67d` | Apache-2.0 |
| **OpenAI-Server & `sm_121`-Optimierungen** (`server/`) | Eigenentwicklung im nextgen Lab (`fast_load_pipeline`, Flash-SDPA-Unlock, HoistedDiTStep, `ScaledFP8Linear`, OpenAI HTTP-Wrapper) | Apache-2.0 |
| **Container-Basis** | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` + PyTorch `cu130` (`arm64`) + `python3-dev` + `gcc` (für Triton/`torch.compile`) | NVIDIA CUDA EULA / BSD-3-Clause |
