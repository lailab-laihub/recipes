# Herkunft und Bestandteile (`chat-bison-1-fp8`)

| Bestandteil | Quelle / Basis | Lizenz |
|---|---|---|
| **Modell** (`baselabs/bison-1`) | [Hugging Face](https://huggingface.co/baselabs/bison-1), Revision `bf8350b2c59eb6c36e95d02a2af870aec18724a7` | MIT (Baseten-Modifikationen) + Apache-2.0 (Basismodell google/gemma-4-31B-it) |
| **Referenz-API & Prompting** (`OneJev`) | [OmniJev/OneJev](https://github.com/OmniJev/OneJev), Commit `81ce62f1597c91e46767d4d02d6ac2e18534fe94` | Apache-2.0 |
| **SystemOne-Server & `sm_121`-Optimierungen** (`server/`) | `fast_load_multimodal_model`, `Gemma4VisionModel` + `create_masks_for_vision_model`, `baseten_modeling_overrides` + `block_bidirectional`-Fix, 256-Slot-FP32-`SlotLMHead` (`final_logit_softcapping=30.0`), `fast_fork_cache`, GPU-LRU-Prefix-Cache (Text & Bilder), Opt-in-`ScaledFP8Linear` | Apache-2.0 |
| **Container-Basis** | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` + PyTorch `cu130` (`arm64`) | NVIDIA CUDA EULA |
