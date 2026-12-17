# Herkunft und Bestandteile (`bild-qwen-image-21-offen-tf-turbo`)

| Bestandteil | Quelle / Basis | Lizenz |
|---|---|---|
| **DiT-Modell** (`qwen-image-2.1-step90000-BF16`) | [`chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized`](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized), Revision `79d823a994650dd1d9ba3222f2950a4cc088570a` | Qwen Research License Agreement (`lizenzen/LICENSE-QWEN-RESEARCH.txt`, SHA-256 `8dc973f024ff95966bea25866efa443fd16776dcb1001e681e3d467ea572b28d`) |
| **Text-Encoder** (`Qwen3-VL-8B-Instruct-abliterated`) | [`huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated`](https://huggingface.co/huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated), Revision `b47a0690b22eaf1d9a63874d967a03781c90f9cf` | Apache-2.0 |
| **VAE & Konfig-Referenz** (`Wan2.2 64ch`) | [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1), Revision `d26bb61231c349cf6b7896fa83353113880e1ba3` | Qwen Research License Agreement |
| **8-Step Turbo LoRA** (`chatrlabs-omni-turbo-8step-fp32.safetensors`) | [`chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1`](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1), Revision `63a5339deed64c829baef5600c8c199c64d18a58` | Qwen Research License Agreement |
| **Engine** (`tensorfold-native`) | [`lailab-laihub/TensorFold`](https://github.com/lailab-laihub/TensorFold) (Basis: `ashhart/TensorFold`), Branch `feat/image-serve-cuda`, Commit `fdd9445d1abf1df2982249ebcb8e173399c0888e` | Apache-2.0 (mit Teilen unter MIT) |
| **Container-Basis** | `nvidia/cuda:13.0.1-runtime-ubuntu24.04` (ohne Python) | NVIDIA CUDA EULA |
