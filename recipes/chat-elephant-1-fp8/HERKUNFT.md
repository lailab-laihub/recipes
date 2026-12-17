# Herkunft und Bestandteile (`chat-elephant-1-fp8`)

| Bestandteil | Quelle / Basis | Lizenz |
|---|---|---|
| **Modell** (`baselabs/elephant-1`) | [Hugging Face](https://huggingface.co/baselabs/elephant-1), Revision `2e80345f1e41b2c1eaff8ae2538c0ac657210c44` | MIT (Baseten-Modifikationen) + Apache-2.0 (Basismodell Qwen/Qwen3.5-9B) |
| **Referenz-API & Prompting** (`OneJev`) | [OmniJev/OneJev](https://github.com/OmniJev/OneJev), Commit `81ce62f1597c91e46767d4d02d6ac2e18534fe94` | Apache-2.0 |
| **SystemOne-Server & `sm_121`-Optimierungen** (`server/`) | `fast_load_multimodal_model`, Qwen3.5-Vision-Encoder + 4D-mRoPE, `block_bidirectional` auch auf multimodalem Pass 1 & 2, 256-Slot-FP32-`SlotLMHead`, FlashAttention-SDPA, `fast_fork_cache`, GPU-LRU-Prefix-Cache (Text & Bilder), Opt-in-`ScaledFP8Linear` | Apache-2.0 |
| **Container-Basis** | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` + PyTorch `cu130` (`arm64`) | NVIDIA CUDA EULA |
