# LAI Lab Model Recipes

Open-source launchers, Dockerfiles, pinned Hugging Face revisions, checksums, and hardware benchmarks for running local AI models on NVIDIA DGX Spark (`GB10`, `aarch64`, `sm_121`) and OpenAI-compatible Linux hosts.

- **Website & Benchmarks:** https://lai-lab.net
- **Optimized Inference Fork (TensorFold):** https://github.com/lailab-laihub/TensorFold
- **License:** [Apache License 2.0](./LICENSE) for scripts and recipes ([NOTICE](./NOTICE)). Model weights keep their own upstream licenses.

## Recipes (21)

| Recipe (`kennung`) | Model | Engine | RAM (Needed / Peak) | Upstream Weights |
| --- | --- | --- | --- | --- |
| [`bild-flux-schnell`](./recipes/bild-flux-schnell/) (`2026.12.14`) | Black Forest Labs FLUX.1 schnell | comfyui | ? / ? GiB | — |
| [`bild-ideogram-4-6`](./recipes/bild-ideogram-4-6/) (`2026.12.16`) | Ideogram 4.6 dev (9.3B DiT + Qwen3-VL, FP8/NVFP4) | openai-images | ? / ? GiB | — |
| [`bild-ideogram-4-6-tensorfold`](./recipes/bild-ideogram-4-6-tensorfold/) (`2026.12.16`) | Ideogram 4.6 dev (TensorFold CUDA NVFP4 + BF16 Lossless) | openai-images | ? / ? GiB | — |
| [`bild-ideogram-4-6-tf-bf16`](./recipes/bild-ideogram-4-6-tf-bf16/) (`2026.12.16`) | Ideogram 4.6 dev (TensorFold CUDA BF16 Lossless) | openai-images | ? / ? GiB | — |
| [`bild-qwen-image-21-offen`](./recipes/bild-qwen-image-21-offen/) (`2026.12.16`) | Qwen Image 2.1 Uncensored (7B BF16 Lossless + Blackwell NVFP4/FP8, PyTorch) | comfyui | ? / ? GiB | — |
| [`bild-qwen-image-21-offen-tensorfold`](./recipes/bild-qwen-image-21-offen-tensorfold/) (`2026.12.16`) | Qwen Image 2.1 Uncensored (TensorFold CUDA NVFP4 + BF16 Lossless) | openai-images | ? / ? GiB | — |
| [`bild-qwen-image-21-offen-tf-bf16`](./recipes/bild-qwen-image-21-offen-tf-bf16/) (`2026.12.16`) | Qwen Image 2.1 Uncensored (TensorFold CUDA BF16 Lossless) | openai-images | ? / ? GiB | — |
| [`bild-qwen-image-21-offen-tf-turbo`](./recipes/bild-qwen-image-21-offen-tf-turbo/) (`2026.12.16`) | Qwen Image 2.1 Uncensored (TensorFold CUDA Turbo 8-Step LoRA) | openai-images | ? / ? GiB | — |
| [`chat-bison-1`](./recipes/chat-bison-1/) (`2026.12.16`) | Bison 1 (Gemma 4 31B Multimodal Decision, BF16 Lossless) | baseten-systemone | ? / ? GiB | — |
| [`chat-bison-1-fp8`](./recipes/chat-bison-1-fp8/) (`2026.12.16`) | Bison 1 Multimodal (Gemma 4 31B, FP8 Quant) | baseten-systemone | ? / ? GiB | — |
| [`chat-elephant-1`](./recipes/chat-elephant-1/) (`2026.12.16`) | Elephant 1 (Qwen3.5-9B Multimodal Decision, BF16 Lossless) | baseten-systemone | ? / ? GiB | — |
| [`chat-elephant-1-fp8`](./recipes/chat-elephant-1-fp8/) (`2026.12.16`) | Elephant 1 Multimodal (Qwen3.5-9B, FP8 Quant) | baseten-systemone | ? / ? GiB | — |
| [`chat-inkling-2-mini`](./recipes/chat-inkling-2-mini/) (`2026.12.15`) | Inkling 2 Mini Derisked (Blackfrost AI, Basis Thinking Machines) | {'kennung': 'tensorfold', 'version': '2026.12.1', 'sha256': '8ff65d3bef2c5f795c6d5c2861ed6e19803f3e04eb952530b78265550f42d00b'} | ? / ? GiB | — |
| [`chat-inkling-2-mini-original`](./recipes/chat-inkling-2-mini-original/) (`2026.12.15`) | Inkling 2 Mini (Thinking Machines) | {'kennung': 'tensorfold', 'version': '2026.12.1', 'sha256': '8ff65d3bef2c5f795c6d5c2861ed6e19803f3e04eb952530b78265550f42d00b'} | ? / ? GiB | — |
| [`chat-ovis-ocr-3`](./recipes/chat-ovis-ocr-3/) (`2026.12.16`) | OvisOCR3 (Qwen3.5-0.8B Vision-OCR, TensorFold BF16 Lossless + TC-Vision) | openai-vision | ? / ? GiB | — |
| [`chat-qwen-27b`](./recipes/chat-qwen-27b/) (`2026.11.1`) | Qwen Qwen3.8 27B (FP8) | vllm | ? / ? GiB | — |
| [`diktat-nemotron-transcribe`](./recipes/diktat-nemotron-transcribe/) (`2026.12.15`) | NVIDIA Nemotron 3.5 Transcribe 30B-A4B (TensorFold NVFP4) | nemotron-audio | ? / ? GiB | — |
| [`diktat-nemotron-transcribe-bf16`](./recipes/diktat-nemotron-transcribe-bf16/) (`2026.12.16`) | NVIDIA Nemotron 3.5 Transcribe 30B-A4B (TensorFold BF16 Lossless) | nemotron-audio | ? / ? GiB | — |
| [`diktat-speaches-whisper`](./recipes/diktat-speaches-whisper/) (`2026.12.14`) | OpenAI Whisper large-v3 (faster-whisper, Systran) | stt | ? / ? GiB | — |
| [`stimmen-fish-speech`](./recipes/stimmen-fish-speech/) (`2026.12.16`) | Fish Audio Drama 3 (TensorFold Lossless FP8) | fish-tts | ? / ? GiB | — |
| [`video-wan-2-1`](./recipes/video-wan-2-1/) (`2026.12.14`) | Wan-AI Wan2.1 T2V 14B | comfyui | ? / ? GiB | — |

## Quick Start (Always Inspect First)

```bash
git clone https://github.com/lailab-laihub/recipes.git
cd recipes/recipes/<recipe-id>
DRY_RUN=1 bash start.sh      # inspect downloads, licenses and ports
CHECK_ACCESS=1 bash start.sh # verify pinned Hugging Face files without downloading weights
bash start.sh                # start local server; stop anytime with: bash stop.sh
```
