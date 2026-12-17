#!/usr/bin/env python3
"""Stream-merge Ideogram 4.6 text_encoder (Qwen3-VL-8B) + magic_prompt_lora + lm_head for vLLM."""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        default=str(
            pathlib.Path.home()
            / ".cache/huggingface/hub/models--ideogram-ai--Ideogram-4.6-dev/snapshots/3293483fef40536b15b2edbb9696ecb870432493"
        ),
    )
    ap.add_argument(
        "--out",
        default=str(pathlib.Path.home() / "ideogram46-lab/models/qwen3vl-mp-merged"),
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ckpt = pathlib.Path(args.ckpt)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lora_dir = ckpt / "magic_prompt_lora"
    te_dir = ckpt / "text_encoder"

    adapter_cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    scale = float(adapter_cfg["lora_alpha"]) / float(adapter_cfg["r"])
    prefix = "base_model.model.model."

    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(lora_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            assert k.startswith(prefix), f"Unexpected LoRA key: {k}"
            mod_path, part, _ = k[len(prefix):].rsplit(".", 2)
            lora_pairs.setdefault(f"{mod_path}.weight", {})[part] = f.get_tensor(k)
    print(f"Loaded {len(lora_pairs)} LoRA pairs (scale={scale})")

    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 1
    weight_map: dict[str, str] = {}
    temp_files: list[pathlib.Path] = []
    max_shard_bytes = 4_500_000_000
    merged_count = 0

    def flush_shard():
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        fname = f"model-{shard_idx:05d}.safetensors"
        tmp = out / f".tmp_{fname}"
        save_file(shard_tensors, str(tmp), metadata={"format": "pt"})
        temp_files.append(tmp)
        for k in shard_tensors:
            weight_map[k] = fname
        shard_tensors.clear()
        shard_bytes = 0
        shard_idx += 1

    dev = torch.device(args.device)
    with safe_open(str(te_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k in lora_pairs:
                pair = lora_pairs.pop(k)
                a = pair["lora_A"].to(dev, dtype=torch.float32)
                b = pair["lora_B"].to(dev, dtype=torch.float32)
                delta = (b @ a) * scale
                t = (t.to(dev, dtype=torch.float32) + delta).to(torch.bfloat16).cpu()
                merged_count += 1
            out_key = f"model.{k}"
            shard_tensors[out_key] = t
            shard_bytes += t.numel() * t.element_size()
            if shard_bytes >= max_shard_bytes:
                flush_shard()

    assert not lora_pairs, f"Unconsumed LoRA keys: {list(lora_pairs.keys())[:5]}"

    with safe_open(str(lora_dir / "lm_head.safetensors"), framework="pt", device="cpu") as f:
        lm_w = f.get_tensor("lm_head.weight")
        shard_tensors["lm_head.weight"] = lm_w
        shard_bytes += lm_w.numel() * lm_w.element_size()
    flush_shard()

    total_shards = len(temp_files)
    final_map: dict[str, str] = {}
    for idx, tmp in enumerate(temp_files, start=1):
        final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        tmp.rename(out / final_name)
        old_name = f"model-{idx:05d}.safetensors"
        for k, v in weight_map.items():
            if v == old_name:
                final_map[k] = final_name

    idx_json = {"metadata": {"total_size": sum((out / f).stat().st_size for f in set(final_map.values()))}, "weight_map": final_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(idx_json, indent=2))

    cfg = json.loads((te_dir / "config.json").read_text())
    cfg["architectures"] = ["Qwen3VLForConditionalGeneration"]
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    for src_dir, names in [
        (lora_dir, ["chat_template.jinja", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"]),
        (ckpt / "tokenizer", ["added_tokens.json", "merges.txt", "vocab.json", "special_tokens_map.json"]),
    ]:
        for name in names:
            sp = src_dir / name
            if sp.exists() and not (out / name).exists():
                shutil.copy2(sp.resolve(), out / name)

    print(f"Merged {merged_count} LoRA weights + lm_head into {out} ({total_shards} shards) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
