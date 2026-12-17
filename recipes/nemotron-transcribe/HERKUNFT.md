# Herkunft und Bestandteile (`diktat-nemotron-transcribe`)

| Bestandteil | Quelle / Basis | Lizenz |
|---|---|---|
| **Modell** (`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4`) | [Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4), Revision `66c6adc4020179567074d0399cda2a4eeb2bb347` | NVIDIA OpenMDW-1.1 (`lizenzen/OpenMDW-1.1.txt`, SHA-256 `18c3a96fd1ee779263aa9210e3d962d5899511890254f3f3efd70ece81d89866`) |
| **Lossless-Alternative** (`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, BF16) | [Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), Revision `c889ab03f31f12d73b74227bc56f3d3b22ac1fa6` | NVIDIA OpenMDW-1.1 |
| **Inferenz-Engine (`tensorfold-native`)** | [lailab-laihub/TensorFold](https://github.com/lailab-laihub/TensorFold) (`feat/nemotron-transcribe-nvfp4`, Fork von `ashhart/TensorFold`) | Apache-2.0 (Teile MIT laut `NOTICE`) |
| **Dual-Protokoll-Gateway (`gateway/server.py`)** | Eigenentwicklung im nextgen Lab (Python Stdlib + `ffmpeg`), bedient gleichzeitig `/v1/chat/completions` (`lai-betrieb`) und `/v1/audio/transcriptions` (OpenAI Whisper) | Apache-2.0 |
| **Container-Basis** | `nvidia/cuda:13.0.1-devel-ubuntu24.04` / `nvidia/cuda:13.0.1-runtime-ubuntu24.04` + `ffmpeg` + Zig `0.17.0` | NVIDIA CUDA EULA / GPLv2+ (`ffmpeg`) |
