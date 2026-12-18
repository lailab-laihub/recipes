# LAI Lab Model Recipes

Open-source launchers, Dockerfiles, pinned Hugging Face revisions, SHA-256 checksums, and reproducible benchmarks for running local AI models on **NVIDIA DGX Spark (`GB10`, `aarch64`, `sm_121`)** and OpenAI-compatible Linux hosts.

[![Website](https://img.shields.io/badge/Website-lai--lab.net-0A192F?style=flat-square)](https://lai-lab.net) [![TensorFold Fork](https://img.shields.io/badge/Engine-lailab--laihub%2FTensorFold-F97316?style=flat-square)](https://github.com/lailab-laihub/TensorFold) [![License](https://img.shields.io/badge/License-Apache--2.0-2EA44F?style=flat-square)](./LICENSE)

- **Interactive Model Catalog & Benchmarks:** https://lai-lab.net
- **Optimized Native CUDA Engine Fork (`sm_121`):** https://github.com/lailab-laihub/TensorFold
- **Safety First:** Every launcher supports `DRY_RUN=1` (inspect changes & licenses) and `CHECK_ACCESS=1` (verify Hugging Face access without downloading weights).

## Published Recipes (27)

### Image

| Model | Quality | Engine | Needed / Peak RAM | Recipe (`GitHub`) | Live Model Card |
| --- | --- | --- | --- | --- | --- |
| **Black Forest Labs FLUX.1 schnell** | — | comfyui | — | [`recipes/image-flux-1`](./recipes/image-flux-1/) (`2026.12.14`) | — |
| **Ideogram 4.6 dev** | FP8 | PyTorch | — | [`recipes/ideogram-4-6`](./recipes/ideogram-4-6/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/ideogram-4-6/) |
| **Ideogram 4.6 dev** | NVFP4 | TensorFold | — | [`recipes/ideogram-4-6-tensorfold`](./recipes/ideogram-4-6-tensorfold/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/ideogram-4-6-tensorfold/) |
| **Ideogram 4.6 dev** | Lossless | TensorFold | — | [`recipes/ideogram-4-6-tensorfold-bf16`](./recipes/ideogram-4-6-tensorfold-bf16/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/ideogram-4-6-tensorfold-bf16/) |
| **Qwen Image 2.1 Uncensored** | Lossless | PyTorch | — | [`recipes/qwen-image-2-1-uncensored`](./recipes/qwen-image-2-1-uncensored/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/qwen-image-2-1-uncensored/) |
| **Qwen Image 2.1 Uncensored** | NVFP4 | TensorFold | — | [`recipes/qwen-image-2-1-uncensored-tensorfold`](./recipes/qwen-image-2-1-uncensored-tensorfold/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/qwen-image-2-1-uncensored-tensorfold/) |
| **Qwen Image 2.1 Uncensored** | Lossless | TensorFold | — | [`recipes/qwen-image-2-1-uncensored-tensorfold-bf16`](./recipes/qwen-image-2-1-uncensored-tensorfold-bf16/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/qwen-image-2-1-uncensored-tensorfold-bf16/) |
| **Qwen Image 2.1 Uncensored** | Turbo | TensorFold | — | [`recipes/qwen-image-2-1-uncensored-tensorfold-turbo`](./recipes/qwen-image-2-1-uncensored-tensorfold-turbo/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/qwen-image-2-1-uncensored-tensorfold-turbo/) |

### Speech

| Model | Quality | Engine | Needed / Peak RAM | Recipe (`GitHub`) | Live Model Card |
| --- | --- | --- | --- | --- | --- |
| **Drama 3** | Lossless | TensorFold | — | [`recipes/drama-3`](./recipes/drama-3/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/drama-3/) |
| **Nemotron 3.5 Transcribe** | NVFP4 | TensorFold | — | [`recipes/nemotron-transcribe`](./recipes/nemotron-transcribe/) (`2026.12.15`) | [`lai-lab.net`](https://lai-lab.net/models/nemotron-transcribe/) |
| **Nemotron 3.5 Transcribe** | Lossless | TensorFold | — | [`recipes/nemotron-transcribe-bf16`](./recipes/nemotron-transcribe-bf16/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/nemotron-transcribe-bf16/) |
| **OpenAI Whisper large-v3 (faster-whisper, Systran)** | — | stt | — | [`recipes/transcription-speaches-whisper`](./recipes/transcription-speaches-whisper/) (`2026.12.14`) | — |

### OCR

| Model | Quality | Engine | Needed / Peak RAM | Recipe (`GitHub`) | Live Model Card |
| --- | --- | --- | --- | --- | --- |
| **OvisOCR3** | Lossless | TensorFold | — | [`recipes/ovis-ocr-3`](./recipes/ovis-ocr-3/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/ovis-ocr-3/) |

### Decision

| Model | Quality | Engine | Needed / Peak RAM | Recipe (`GitHub`) | Live Model Card |
| --- | --- | --- | --- | --- | --- |
| **Bison 1** | Lossless | PyTorch | — | [`recipes/bison-1`](./recipes/bison-1/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/bison-1/) |
| **Bison 1** | FP8 | PyTorch | — | [`recipes/bison-1-fp8`](./recipes/bison-1-fp8/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/bison-1-fp8/) |
| **Elephant 1** | Lossless | PyTorch | — | [`recipes/elephant-1`](./recipes/elephant-1/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/elephant-1/) |
| **Elephant 1** | FP8 | PyTorch | — | [`recipes/elephant-1-fp8`](./recipes/elephant-1-fp8/) (`2026.12.16`) | [`lai-lab.net`](https://lai-lab.net/models/elephant-1-fp8/) |

### Chat

| Model | Quality | Engine | Needed / Peak RAM | Recipe (`GitHub`) | Live Model Card |
| --- | --- | --- | --- | --- | --- |
| **Inkling 2 Mini (Thinking Machines)** | — | — | — | [`recipes/inkling-2-mini-original`](./recipes/inkling-2-mini-original/) (`2026.12.15`) | — |
| **Inkling 2 Mini Derisked** | FP8 KV | TensorFold | — | [`recipes/inkling-2-mini-derisked`](./recipes/inkling-2-mini-derisked/) (`2026.12.15`) | [`lai-lab.net`](https://lai-lab.net/models/inkling-2-mini-derisked/) |
| **Mistral 5 NemoChonk Nano** | Lossless | TensorFold | — | [`recipes/mistral-5-nano-tensorfold`](./recipes/mistral-5-nano-tensorfold/) (`2026.12.18`) | [`lai-lab.net`](https://lai-lab.net/models/mistral-5-nano-tensorfold/) |
| **Mistral 5 NemoChonk Nano** | 40G Compact | TensorFold | — | [`recipes/mistral-5-nano-tensorfold-40g`](./recipes/mistral-5-nano-tensorfold-40g/) (`2026.12.18`) | [`lai-lab.net`](https://lai-lab.net/models/mistral-5-nano-tensorfold-40g/) |
| **Mistral 5 NemoChonk Nano** | MXFP8-Full | TensorFold | — | [`recipes/mistral-5-nano-tensorfold-mxfp8`](./recipes/mistral-5-nano-tensorfold-mxfp8/) (`2026.12.18`) | [`lai-lab.net`](https://lai-lab.net/models/mistral-5-nano-tensorfold-mxfp8/) |
| **Qwen Qwen3.8 27B (FP8)** | — | vllm | — | [`recipes/chat-qwen-27b`](./recipes/chat-qwen-27b/) (`2026.11.1`) | — |

### Video

| Model | Quality | Engine | Needed / Peak RAM | Recipe (`GitHub`) | Live Model Card |
| --- | --- | --- | --- | --- | --- |
| **MiniMax H3 Video + Audio** | Lossless | TensorFold | — | [`recipes/minimax-h3-tensorfold-bf16`](./recipes/minimax-h3-tensorfold-bf16/) (`2026.12.17`) | [`lai-lab.net`](https://lai-lab.net/models/minimax-h3-tensorfold-bf16/) |
| **MiniMax H3 Video + Audio** | FP8 | TensorFold | — | [`recipes/minimax-h3-tensorfold-fp8`](./recipes/minimax-h3-tensorfold-fp8/) (`2026.12.17`) | [`lai-lab.net`](https://lai-lab.net/models/minimax-h3-tensorfold-fp8/) |
| **MiniMax H3 Video + Audio** | Turbo | TensorFold | — | [`recipes/minimax-h3-tensorfold-turbo`](./recipes/minimax-h3-tensorfold-turbo/) (`2026.12.17`) | [`lai-lab.net`](https://lai-lab.net/models/minimax-h3-tensorfold-turbo/) |
| **Wan-AI Wan2.1 T2V 14B** | — | comfyui | — | [`recipes/video-wan-2-1`](./recipes/video-wan-2-1/) (`2026.12.14`) | — |

## Quick Start

```bash
git clone https://github.com/lailab-laihub/recipes.git
cd recipes/recipes/<recipe-slug>
DRY_RUN=1 bash start.sh       # preview downloads, license terms and local ports
CHECK_ACCESS=1 bash start.sh  # check pinned Hugging Face files without downloading weights
bash start.sh                 # launch local OpenAI-compatible server; stop anytime with: bash stop.sh
```

## Licensing

Recipe scripts, Dockerfiles and build patches in this repository are licensed under the [Apache License 2.0](./LICENSE) (see [NOTICE](./NOTICE)). Downstream model weights and third-party inference engines retain their own upstream licenses, copies of which live in each recipe's `lizenzen/` directory.
