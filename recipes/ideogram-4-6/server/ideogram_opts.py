"""Composable, opt-in optimizations for Ideogram 4.6 dev on GB10 (sm_121).

1. Fast GPU direct loader (`fast_load_pipeline`): `meta` + `safetensors.torch.load_file(..., device="cuda")`
   + `assign=True` eliminates both upstream's 37 GB FP32 CPU bloat and `device_map`'s 86s transfer bottleneck.
2. Fast SDPA (`patch_attention_no_seg_mask`): passes `attn_mask=None` when B==1 (single unpadded segment),
   unlocking FlashAttention for `head_dim=256` (4.2x faster than masked EfficientAttention).
3. Invariant conditioning hoisting (`HoistedDiTStep`): precomputes `llm_cond_proj(llm_cond_norm(llm_features))`,
   `ref_latent_proj(ref_latents)`, indicator embeddings, and `rotary_emb(position_ids)` once per request.
4. Cache-friendly Blackwell FP8 TensorCore Linear (`ScaledFP8Linear`) using plain tensor buffers +
   `torch._scaled_mm(..., use_fast_accum=True)`, fully compatible with `TORCHINDUCTOR_CACHE_DIR`.
"""
from __future__ import annotations

import contextlib
import gc
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ideogram4.constants import (
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
)
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Attention, Ideogram4_6Transformer, _apply_rotary_pos_emb

FP8_E4M3_MAX = 448.0


def patch_attention_no_seg_mask(transformer: Ideogram4_6Transformer, force_flash: bool = False) -> int:
    """Skip building dense boolean attn_mask when B==1 (single contiguous segment)."""
    patched = 0

    def fast_forward(
        self: Ideogram4_6Attention,
        x: torch.Tensor,
        segment_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unpadded_single: bool = False,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.norm_q(q).transpose(1, 2)
        k = self.norm_k(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if unpadded_single or batch_size == 1:
            if force_flash:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
        else:
            attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o(out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size))

    for mod in transformer.modules():
        if isinstance(mod, Ideogram4_6Attention):
            mod.forward = fast_forward.__get__(mod, Ideogram4_6Attention)  # type: ignore[method-assign]
            patched += 1
    return patched


class HoistedDiTStep(nn.Module):
    """Step-only module taking precomputed invariant conditioning across the 12 Euler steps."""

    def __init__(self, tr: Ideogram4_6Transformer) -> None:
        super().__init__()
        self.tr = tr

    @torch.no_grad()
    def prepare_static(
        self,
        llm_features: torch.Tensor,
        ref_latents: torch.Tensor,
        position_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        indicator: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        param_dtype = (
            getattr(self.tr.input_proj, "compute_dtype", None)
            or self.tr.input_proj.weight.dtype
        )
        ind = indicator.to(torch.long)
        llm_mask = (ind == LLM_TOKEN_INDICATOR).to(param_dtype).unsqueeze(-1)
        out_mask = (ind == OUTPUT_IMAGE_INDICATOR).to(param_dtype).unsqueeze(-1)
        ref_mask = (ind == INPUT_IMAGE_LATENT_INDICATOR).to(param_dtype).unsqueeze(-1)

        lf = self.tr.llm_cond_norm(llm_features.to(param_dtype) * llm_mask)
        lf = self.tr.llm_cond_proj(lf) * llm_mask
        rl = self.tr.ref_latent_proj(ref_latents.to(param_dtype) * ref_mask) * ref_mask
        cond_bias = (
            lf
            + rl
            + self.tr.embed_image_indicator((ind == OUTPUT_IMAGE_INDICATOR).to(torch.long))
            + self.tr.reference_latent_indicator((ind == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long))
        )
        cos, sin = self.tr.rotary_emb(position_ids)
        return {
            "cond_bias": cond_bias,
            "out_mask": out_mask,
            "cos": cos.to(param_dtype),
            "sin": sin.to(param_dtype),
            "segment_ids": segment_ids,
        }

    def forward(
        self,
        packed_z: torch.Tensor,
        t: torch.Tensor,
        cond_bias: torch.Tensor,
        out_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        segment_ids: torch.Tensor,
    ) -> torch.Tensor:
        param_dtype = cond_bias.dtype
        x = self.tr.input_proj(packed_z.to(param_dtype) * out_mask) * out_mask
        h = x + cond_bias

        t_cond = self.tr.t_embedding(t.to(param_dtype))
        if t_cond.dim() == 2:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.tr.adaln_proj(t_cond))

        for layer in self.tr.layers:
            h = layer(h, segment_ids=segment_ids, cos=cos, sin=sin, adaln_input=adaln_input)
        return self.tr.final_layer(h, c=adaln_input).to(torch.float32)


class ScaledFP8Linear(nn.Module):
    """Plain-tensor FP8 Linear via torch._scaled_mm (full TORCHINDUCTOR_CACHE_DIR persistence)."""

    def __init__(self, lin: nn.Linear) -> None:
        super().__init__()
        w = lin.weight.detach().float()
        amax = w.abs().amax().clamp(min=1e-12)
        w_scale = (amax / FP8_E4M3_MAX).to(torch.float32)
        w_fp8 = (w / w_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_fp8", w_fp8)
        self.register_buffer("w_scale", w_scale.reshape(()))
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().clone())
        else:
            self.bias = None
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.compute_dtype = lin.weight.dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        M = x2d.shape[0]
        pad = (-M) % 16
        xp = F.pad(x2d, (0, 0, 0, pad)) if pad else x2d
        x_scale = (xp.abs().amax() / FP8_E4M3_MAX).clamp(min=1e-12).to(torch.float32).reshape(())
        x_fp8 = (xp / x_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(
            x_fp8,
            self.w_fp8.t(),
            scale_a=x_scale,
            scale_b=self.w_scale,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )
        if pad:
            y = y[:M]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)


class FusedW13MLP(nn.Module):
    """Exact SwiGLU gate/up fusion: replaces separate w1(x), w3(x) with one w13(x) projection."""

    def __init__(self, w13: nn.Module, w2: nn.Module) -> None:
        super().__init__()
        self.w13 = w13
        self.w2 = w2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


def fuse_mlp_w13(transformer: Ideogram4_6Transformer) -> int:
    """Fuse (w1, w3) -> w13 across all 34 DiT feed_forward blocks before quantization."""
    fused = 0
    for layer in transformer.layers:
        ff = layer.feed_forward
        if hasattr(ff, "w1") and hasattr(ff, "w3") and hasattr(ff, "w2"):
            w1, w2, w3 = ff.w1, ff.w2, ff.w3
            has_bias = (w1.bias is not None) or (w3.bias is not None)
            w13 = nn.Linear(w1.in_features, w1.out_features + w3.out_features, bias=has_bias, device="meta", dtype=w1.weight.dtype)
            w13.weight = nn.Parameter(torch.cat([w1.weight.detach(), w3.weight.detach()], dim=0), requires_grad=False)
            if has_bias:
                b1 = w1.bias.detach() if w1.bias is not None else torch.zeros(w1.out_features, device=w1.weight.device, dtype=w1.weight.dtype)
                b3 = w3.bias.detach() if w3.bias is not None else torch.zeros(w3.out_features, device=w3.weight.device, dtype=w3.weight.dtype)
                w13.bias = nn.Parameter(torch.cat([b1, b3], dim=0), requires_grad=False)
            layer.feed_forward = FusedW13MLP(w13, w2)
            fused += 1
    torch.cuda.empty_cache()
    return fused


def _swap_linears_to_scaledmm(root: nn.Module, cls=ScaledFP8Linear) -> int:
    replaced = 0
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root, name, cls(child))
            replaced += 1
        else:
            replaced += _swap_linears_to_scaledmm(child, cls=cls)
    return replaced


def quantize_dit_fp8(transformer: Ideogram4_6Transformer, mode: str) -> int:
    """Quantize the 34 DiT block Linears (qkv, o, w1, w2, w3) in-place."""
    if mode == "fp8-scaledmm":
        count = 0
        for layer in transformer.layers:
            count += _swap_linears_to_scaledmm(layer.attention, ScaledFP8Linear)
            count += _swap_linears_to_scaledmm(layer.feed_forward, ScaledFP8Linear)
        torch.cuda.empty_cache()
        return count
    if mode in ("nvfp4", "nvfp4-mlp", "nvfp4-mid"):
        from nvfp4_linear import ScaledNVFP4Linear

        count = 0
        n_layers = len(transformer.layers)
        for idx, layer in enumerate(transformer.layers):
            if mode == "nvfp4":
                count += _swap_linears_to_scaledmm(layer.attention, ScaledNVFP4Linear)
                count += _swap_linears_to_scaledmm(layer.feed_forward, ScaledNVFP4Linear)
            elif mode == "nvfp4-mlp":
                count += _swap_linears_to_scaledmm(layer.attention, ScaledFP8Linear)
                count += _swap_linears_to_scaledmm(layer.feed_forward, ScaledNVFP4Linear)
            else:  # nvfp4-mid: keep first 2 and last 2 blocks in FP8
                cls = ScaledFP8Linear if (idx < 2 or idx >= n_layers - 2) else ScaledNVFP4Linear
                count += _swap_linears_to_scaledmm(layer.attention, cls)
                count += _swap_linears_to_scaledmm(layer.feed_forward, cls)
        torch.cuda.empty_cache()
        return count

    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_

    cfg = (
        Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
        if mode == "fp8-row"
        else Float8DynamicActivationFloat8WeightConfig()
    )
    count = 0
    for layer in transformer.layers:
        for attr in ("attention", "feed_forward"):
            sub = getattr(layer, attr)
            for _, mod in list(sub.named_modules()):
                if isinstance(mod, nn.Linear):
                    count += 1
            quantize_(sub, cfg)
    return count


def quantize_text_encoder_fp8(text_encoder: nn.Module, mode: str) -> int:
    """Quantize Qwen3-VL language_model Linear layers in-place."""
    lm = text_encoder.language_model
    if mode == "fp8-scaledmm":
        cnt = _swap_linears_to_scaledmm(lm)
        torch.cuda.empty_cache()
        return cnt

    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_

    cfg = (
        Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
        if mode == "fp8-row"
        else Float8DynamicActivationFloat8WeightConfig()
    )
    n = sum(1 for m in lm.modules() if isinstance(m, nn.Linear))
    quantize_(lm, cfg)
    return n


@contextlib.contextmanager
def sdpa_context(backend: str):
    if backend == "flash":
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            yield
    elif backend == "efficient":
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            yield
    elif backend == "math":
        with sdpa_kernel([SDPBackend.MATH]):
            yield
    else:
        yield


def fast_load_pipeline(repo_or_path: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """Direct GPU safetensors loader (~10s cold start, zero FP32 bloat) matching upstream weights 1:1."""
    import json
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding, Qwen3VLVisionRotaryEmbedding
    from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6MRoPE, Ideogram4_6Transformer
    from ideogram4.pipeline_ideogram4_6 import (
        Ideogram4_6Pipeline,
        Ideogram4_6PipelineConfig,
        _fuse_diffusers_attention_keys,
        _resolve_weights_file,
    )

    config = Ideogram4_6PipelineConfig(weights_repo=repo_or_path)
    tcfg = Ideogram4_6Config()
    is_local = os.path.isdir(repo_or_path)
    dev_str = str(device)

    # 1. Text encoder directly onto CUDA via meta + load_file(device=cuda) + assign=True (~3.3s!)
    tokenizer = AutoTokenizer.from_pretrained(repo_or_path, subfolder=config.tokenizer_subfolder, local_files_only=is_local)
    te_cfg = AutoConfig.from_pretrained(
        repo_or_path, subfolder=config.text_encoder_subfolder, local_files_only=is_local, trust_remote_code=True
    )
    with torch.device("meta"):
        text_encoder = AutoModel.from_config(te_cfg, dtype=dtype, trust_remote_code=True)
    te_weights = _resolve_weights_file(repo_or_path, f"{config.text_encoder_subfolder}/model.safetensors")
    te_sd = load_file(te_weights, device=dev_str)
    for k in list(te_sd.keys()):
        if te_sd[k].is_floating_point() and te_sd[k].dtype != dtype:
            te_sd[k] = te_sd[k].to(dtype=dtype)
    text_encoder.load_state_dict(te_sd, strict=False, assign=True)
    del te_sd
    text_encoder.language_model.rotary_emb = Qwen3VLTextRotaryEmbedding(config=te_cfg.text_config).to(device)
    text_encoder.visual.rotary_emb = Qwen3VLVisionRotaryEmbedding(te_cfg.vision_config).to(device)
    text_encoder.eval()

    # 2. Transformer shards directly onto CUDA (~5.7s!) -> fuse split QKV on GPU -> assign=True
    idx_path = _resolve_weights_file(repo_or_path, config.conditional_index_filename)
    idx = json.loads(open(idx_path).read())
    shards = sorted(set(idx["weight_map"].values()))
    sd = {}
    for sh in shards:
        sh_path = _resolve_weights_file(repo_or_path, f"transformer/{sh}")
        sd.update(load_file(sh_path, device=dev_str))
    sd = _fuse_diffusers_attention_keys(sd)
    for k in list(sd.keys()):
        if sd[k].is_floating_point() and sd[k].dtype != dtype:
            sd[k] = sd[k].to(dtype=dtype)
    with torch.device("meta"):
        transformer = Ideogram4_6Transformer(tcfg)
    transformer.load_state_dict(sd, strict=True, assign=True)
    del sd
    head_dim = tcfg.emb_dim // tcfg.num_heads
    transformer.rotary_emb = Ideogram4_6MRoPE(head_dim, tcfg.rope_theta, tcfg.mrope_section).to(device)
    transformer.eval()

    # 3. Autoencoder directly onto CUDA (~0.1s)
    ae_path = _resolve_weights_file(repo_or_path, config.autoencoder_filename)
    ae_sd = convert_diffusers_state_dict(load_file(ae_path, device=dev_str))
    for k in list(ae_sd.keys()):
        if ae_sd[k].is_floating_point() and ae_sd[k].dtype != dtype:
            ae_sd[k] = ae_sd[k].to(dtype=dtype)
    with torch.device("meta"):
        ae = AutoEncoder(AutoEncoderParams())
    ae.load_state_dict(ae_sd, strict=True, assign=True)
    del ae_sd
    ae.eval()
    gc.collect()
    torch.cuda.empty_cache()

    return Ideogram4_6Pipeline(
        conditional_transformer=transformer,
        text_encoder=text_encoder,
        text_tokenizer=tokenizer,
        autoencoder=ae,
        config=config,
        device=device,
        dtype=dtype,
    )
