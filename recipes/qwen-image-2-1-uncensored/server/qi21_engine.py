"""Standalone PyTorch Engine for Qwen-Image-2.1 Uncensored (DGX Spark sm_121).

Implements exact ComfyUI QwenImage21 math without ComfyUI runtime dependency,
plus modular optimization switches for systematic A/B benchmarking:
  - fast_load: meta + direct safetensors(..., device="cuda") loading
  - prefix_cache: step-independent prefix K/V cache across all 32 blocks + attn_mask=None SDPA
  - fuse_weights: fuse (to_q, to_k, to_v) -> qkv and (gate_layer, proj) -> gate_up
  - compile_dit: torch.compile(model, mode="default", dynamic=True)
  - compile_vae: torch.compile(vae.decoder, mode="default", dynamic=True)
  - precision: "bf16" | "fp8" | "fp8_sel" | "nvfp4" | "nvfp4_sel"
  - te_precision: "bf16" | "fp8"
  - te_lru_cache: in-memory LRU cache for encoded prompt embeddings
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from wan_vae22 import Wan22VAE

# Reuse proven Blackwell PTX NVFP4 kernel from ideogram46-lab
IDEO_SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
if IDEO_SERVER_DIR not in sys.path:
    sys.path.insert(0, IDEO_SERVER_DIR)

VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
SYSTEM_PROMPT = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
T2I_TEMPLATE = SYSTEM_PROMPT + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

LATENTS_MEAN = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
]
LATENTS_STD = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
]


def flux_time_shift(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
    return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0) ** sigma)


def simple_flux_sigmas(steps: int, shift: float = 0.69, total_timesteps: int = 10000) -> torch.Tensor:
    ts = torch.arange(1, total_timesteps + 1, dtype=torch.float64) / total_timesteps
    base_sigmas = math.exp(shift) / (math.exp(shift) + (1.0 / ts - 1.0))
    sigs = []
    ss = len(base_sigmas) / steps
    for x in range(steps):
        sigs.append(float(base_sigmas[-(1 + int(x * ss))]))
    sigs.append(0.0)
    return torch.tensor(sigs, dtype=torch.float32)


def rope_1d(pos: torch.Tensor, dim: int, theta: int = 10000) -> torch.Tensor:
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=pos.device)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float32), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).to(dtype=torch.float32)


def embed_nd_rope(ids: torch.Tensor, axes_dim: Tuple[int, int, int] = (16, 56, 56), theta: int = 10000) -> torch.Tensor:
    emb = torch.cat([rope_1d(ids[..., i], axes_dim[i], theta) for i in range(len(axes_dim))], dim=-3)
    return emb.unsqueeze(1).transpose(1, 2).contiguous()  # (B, N, 1, D//2, 2, 2)


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    # x: (B, N, H, D), freqs_cis: (1, N, 1, D//2, 2, 2)
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    x_out = freqs_cis[..., 0] * x_[..., 0] + freqs_cis[..., 1] * x_[..., 1]
    return x_out.reshape(*x.shape).to(dtype=x.dtype)


def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: int = 10000, time_factor: float = 1000.0) -> torch.Tensor:
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ScaledFP8Linear(nn.Module):
    """Per-row dynamic FP8 activation + per-channel FP8 weight via torch._scaled_mm (plain buffers)."""
    def __init__(self, in_features: int, out_features: int, weight: torch.Tensor):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        w_f32 = weight.float()
        w_amax = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        w_scale = w_amax / 448.0
        w_fp8 = (w_f32 / w_scale).to(torch.float8_e4m3fn)
        self.register_buffer("weight_fp8", w_fp8.contiguous())  # column-major for scaled_mm (.t())
        self.register_buffer("weight_scale", w_scale.to(torch.float32).reshape(1, -1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        x_amax = x2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        x_scale = (x_amax / 448.0).to(torch.float32)
        x_fp8 = (x2d / x_scale).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.weight_fp8.t(),
            scale_a=x_scale,
            scale_b=self.weight_scale,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.reshape(*orig_shape, self.out_features)


class ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=torch.float32, device=x.device) + 1.0
        return F.rms_norm(x.float(), w.shape, weight=w, eps=self.eps).to(x.dtype)


class TextProjection(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = ZeroCenteredRMSNorm(in_dim, eps=eps)
        self.in_layer = nn.Linear(in_dim, hidden_size, bias=False)
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(F.gelu(self.in_layer(self.text_norm(x)), approximate="tanh"))


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=False)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(256, embedding_dim)

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.timestep_embedder(timestep_embedding(timestep.float(), 256).to(dtype))


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fused = False
        self.gate_layer = nn.Linear(dim, hidden_dim, bias=False)
        self.proj = nn.Linear(dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, dim, bias=False)
        self.gate_up: Optional[nn.Module] = None

    def fuse(self):
        if self.fused:
            return
        w = torch.cat([self.gate_layer.weight.data, self.proj.weight.data], dim=0).contiguous()
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=w.dtype, device=w.device)
        lin.weight = nn.Parameter(w, requires_grad=False)
        self.gate_up = lin
        del self.gate_layer, self.proj
        self.fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            g, p = self.gate_up(x).chunk(2, dim=-1)
            return self.out(F.silu(g) * p)
        return self.out(F.silu(self.gate_layer(x)) * self.proj(x))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = heads * dim_head
        self.fused = False
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.qkv: Optional[nn.Module] = None
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim, bias=False)])
        self.norm_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps)

    def fuse(self):
        if self.fused:
            return
        w = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data], dim=0).contiguous()
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=w.dtype, device=w.device)
        lin.weight = nn.Parameter(w, requires_grad=False)
        self.qkv = lin
        del self.to_q, self.to_k, self.to_v
        self.fused = True

    def forward_qk_v(self, x: torch.Tensor, pe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        if self.fused:
            q, k, v = self.qkv(x).view(B, N, 3 * self.heads, self.dim_head).split(self.heads, dim=2)
        else:
            q = self.to_q(x).view(B, N, self.heads, self.dim_head)
            k = self.to_k(x).view(B, N, self.heads, self.dim_head)
            v = self.to_v(x).view(B, N, self.heads, self.dim_head)
        q = apply_rope1(self.norm_q(q), pe)
        k = apply_rope1(self.norm_k(k), pe)
        return q, k, v

    def forward_full(self, x: torch.Tensor, pe: torch.Tensor, segments: Sequence[Tuple[int, int, Optional[torch.Tensor]]]) -> torch.Tensor:
        q, k, v = self.forward_qk_v(x, pe)
        q_h = q.transpose(1, 2)  # (B, H, N, D)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        outs = []
        for start, end, mask in segments:
            o = F.scaled_dot_product_attention(q_h[:, :, start:end], k_h[:, :, :end], v_h[:, :, :end], attn_mask=mask)
            outs.append(o.transpose(1, 2).flatten(2))
        cat = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
        return self.to_out[0](cat)

    def forward_prefix_fill(self, x_pref: torch.Tensor, pe_pref: torch.Tensor, segments_pref: Sequence[Tuple[int, int, Optional[torch.Tensor]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self.forward_qk_v(x_pref, pe_pref)
        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        outs = []
        for start, end, mask in segments_pref:
            o = F.scaled_dot_product_attention(q_h[:, :, start:end], k_h[:, :, :end], v_h[:, :, :end], attn_mask=mask)
            outs.append(o.transpose(1, 2).flatten(2))
        cat = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
        return self.to_out[0](cat), k_h, v_h

    def forward_target_cached(self, x_tgt: torch.Tensor, pe_tgt: torch.Tensor, k_pref_h: torch.Tensor, v_pref_h: torch.Tensor) -> torch.Tensor:
        q, k, v = self.forward_qk_v(x_tgt, pe_tgt)
        q_h = q.transpose(1, 2)
        k_h = torch.cat([k_pref_h, k.transpose(1, 2)], dim=2)
        v_h = torch.cat([v_pref_h, v.transpose(1, 2)], dim=2)
        o = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=None)
        return self.to_out[0](o.transpose(1, 2).flatten(2))


def _modulated_norm(norm: nn.LayerNorm, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return norm(x) * (1.0 + scale)


class QwenImage21TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, mlp_ratio: int = 3, eps: float = 1e-6):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Attention(dim, num_attention_heads, attention_head_dim, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = SwiGLUFeedForward(dim, dim * mlp_ratio)

    def forward_full(self, x: torch.Tensor, mod_pref, mod_tgt, pe: torch.Tensor, segments, prefix_len: int) -> torch.Tensor:
        s1_p, g1_p, s2_p, g2_p = mod_pref
        s1_t, g1_t, s2_t, g2_t = mod_tgt
        n1 = self.img_norm1(x)
        if prefix_len > 0:
            h1 = torch.cat([n1[:, :prefix_len] * (1.0 + s1_p), n1[:, prefix_len:] * (1.0 + s1_t)], dim=1)
        else:
            h1 = n1 * (1.0 + s1_t)
        a = self.attn.forward_full(h1, pe, segments)
        if prefix_len > 0:
            x = x + torch.cat([a[:, :prefix_len] * g1_p, a[:, prefix_len:] * g1_t], dim=1)
        else:
            x = x + a * g1_t
        n2 = self.img_norm2(x)
        if prefix_len > 0:
            h2 = torch.cat([n2[:, :prefix_len] * (1.0 + s2_p), n2[:, prefix_len:] * (1.0 + s2_t)], dim=1)
        else:
            h2 = n2 * (1.0 + s2_t)
        m = self.img_mlp(h2)
        if prefix_len > 0:
            x = x + torch.cat([m[:, :prefix_len] * g2_p, m[:, prefix_len:] * g2_t], dim=1)
        else:
            x = x + m * g2_t
        return x

    def forward_prefix_fill(self, x_pref: torch.Tensor, mod_pref, pe_pref: torch.Tensor, segments_pref):
        s1_p, g1_p, s2_p, g2_p = mod_pref
        h1 = _modulated_norm(self.img_norm1, x_pref, s1_p)
        a, k_h, v_h = self.attn.forward_prefix_fill(h1, pe_pref, segments_pref)
        x_pref = x_pref + a * g1_p
        h2 = _modulated_norm(self.img_norm2, x_pref, s2_p)
        x_pref = x_pref + self.img_mlp(h2) * g2_p
        return x_pref, k_h, v_h

    def forward_target_cached(self, x_tgt: torch.Tensor, mod_tgt, pe_tgt: torch.Tensor, k_pref_h: torch.Tensor, v_pref_h: torch.Tensor) -> torch.Tensor:
        s1_t, g1_t, s2_t, g2_t = mod_tgt
        h1 = _modulated_norm(self.img_norm1, x_tgt, s1_t)
        x_tgt = x_tgt + self.attn.forward_target_cached(h1, pe_tgt, k_pref_h, v_pref_h) * g1_t
        h2 = _modulated_norm(self.img_norm2, x_tgt, s2_t)
        x_tgt = x_tgt + self.img_mlp(h2) * g2_t
        return x_tgt


class LastLayer(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale = self.linear(F.silu(temb)).unsqueeze(1)
        return self.norm(x) * (1.0 + scale)


class QwenImage21DiT(nn.Module):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.in_channels = cfg["in_channels"]
        self.out_channels = cfg["out_channels"]
        self.num_layers = cfg["num_layers"]
        self.num_heads = cfg["num_attention_heads"]
        self.head_dim = cfg["attention_head_dim"]
        self.inner_dim = self.num_heads * self.head_dim
        self.axes_dims_rope = tuple(cfg["axes_dims_rope"])
        self.mlp_ratio = cfg.get("mlp_ratio", 3)
        self.eps = cfg.get("eps", 1e-6)

        self.time_text_embed = TimestepProjEmbeddings(self.inner_dim)
        self.txt_in = TextProjection(cfg["context_in_dim"], self.inner_dim, eps=self.eps)
        self.img_in = nn.Linear(self.in_channels, self.inner_dim, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False))
        self.transformer_blocks = nn.ModuleList([
            QwenImage21TransformerBlock(self.inner_dim, self.num_heads, self.head_dim, self.mlp_ratio, self.eps)
            for _ in range(self.num_layers)
        ])
        self.norm_out = LastLayer(self.inner_dim, eps=self.eps)
        self.proj_out = nn.Linear(self.inner_dim, self.out_channels, bias=False)

    def fuse_weights(self):
        for b in self.transformer_blocks:
            b.attn.fuse()
            b.img_mlp.fuse()

    def quantize(self, precision: str):
        if precision == "bf16":
            return
        from nvfp4_linear import ScaledNVFP4Linear
        for b in self.transformer_blocks:
            if precision in ("fp8", "fp8_sel"):
                if b.attn.fused:
                    b.attn.qkv = ScaledFP8Linear(b.attn.qkv.in_features, b.attn.qkv.out_features, b.attn.qkv.weight.data)
                else:
                    b.attn.to_q = ScaledFP8Linear(b.attn.to_q.in_features, b.attn.to_q.out_features, b.attn.to_q.weight.data)
                    b.attn.to_k = ScaledFP8Linear(b.attn.to_k.in_features, b.attn.to_k.out_features, b.attn.to_k.weight.data)
                    b.attn.to_v = ScaledFP8Linear(b.attn.to_v.in_features, b.attn.to_v.out_features, b.attn.to_v.weight.data)
                b.attn.to_out[0] = ScaledFP8Linear(b.attn.to_out[0].in_features, b.attn.to_out[0].out_features, b.attn.to_out[0].weight.data)
                if b.img_mlp.fused:
                    b.img_mlp.gate_up = ScaledFP8Linear(b.img_mlp.gate_up.in_features, b.img_mlp.gate_up.out_features, b.img_mlp.gate_up.weight.data)
                else:
                    b.img_mlp.gate_layer = ScaledFP8Linear(b.img_mlp.gate_layer.in_features, b.img_mlp.gate_layer.out_features, b.img_mlp.gate_layer.weight.data)
                    b.img_mlp.proj = ScaledFP8Linear(b.img_mlp.proj.in_features, b.img_mlp.proj.out_features, b.img_mlp.proj.weight.data)
                if precision == "fp8":
                    b.img_mlp.out = ScaledFP8Linear(b.img_mlp.out.in_features, b.img_mlp.out.out_features, b.img_mlp.out.weight.data)
            elif precision in ("nvfp4", "nvfp4_sel"):
                if b.attn.fused:
                    b.attn.qkv = ScaledNVFP4Linear(b.attn.qkv)
                else:
                    b.attn.to_q = ScaledNVFP4Linear(b.attn.to_q)
                    b.attn.to_k = ScaledNVFP4Linear(b.attn.to_k)
                    b.attn.to_v = ScaledNVFP4Linear(b.attn.to_v)
                b.attn.to_out[0] = ScaledNVFP4Linear(b.attn.to_out[0])
                if b.img_mlp.fused:
                    b.img_mlp.gate_up = ScaledNVFP4Linear(b.img_mlp.gate_up)
                else:
                    b.img_mlp.gate_layer = ScaledNVFP4Linear(b.img_mlp.gate_layer)
                    b.img_mlp.proj = ScaledNVFP4Linear(b.img_mlp.proj)
                if precision == "nvfp4":
                    b.img_mlp.out = ScaledNVFP4Linear(b.img_mlp.out)

    @torch.no_grad()
    def prepare_geometry(self, h: int, w: int, context: torch.Tensor, ref_latents: Sequence[torch.Tensor], image_slots: Sequence[int], device: torch.device):
        txt = self.txt_in(context)
        slots = (list(image_slots) + [txt.shape[1]] * len(ref_latents))[:len(ref_latents)]
        bounds = [0] + slots + [txt.shape[1]]

        pref_parts, pref_ids, pref_segs = [], [], []
        pos, length = 0, 0
        for (start, end), ref in zip(zip(bounds[:-1], bounds[1:]), ref_latents):
            n = end - start
            if n > 0:
                pref_parts.append(txt[:, start:end])
                pref_ids.append(torch.arange(pos, pos + n, device=device, dtype=torch.float32).unsqueeze(1).expand(n, 3))
                pref_segs.append((length, length + n, torch.ones((n, length + n), dtype=torch.bool, device=device).tril(length)))
                pos += n
                length += n
            rh, rw = ref.shape[-2:]
            pref_parts.append(self.img_in(ref.flatten(2).transpose(1, 2)))
            hh = torch.arange(rh, device=device, dtype=torch.float32) - (rh - rh // 2) + 0.5 * (rh % 2 - h % 2)
            ww = torch.arange(rw, device=device, dtype=torch.float32) - (rw - rw // 2) + 0.5 * (rw % 2 - w % 2)
            pref_ids.append(torch.stack([torch.full((rh, rw), pos, device=device, dtype=torch.float32), hh[:, None].expand(rh, rw), ww[None, :].expand(rh, rw)], dim=-1).flatten(0, 1))
            pref_segs.append((length, length + rh * rw, None))
            pos += max(rh, rw)
            length += rh * rw

        # trailing text segment
        start, end = bounds[-2], bounds[-1]
        n = end - start
        if n > 0:
            pref_parts.append(txt[:, start:end])
            pref_ids.append(torch.arange(pos, pos + n, device=device, dtype=torch.float32).unsqueeze(1).expand(n, 3))
            pref_segs.append((length, length + n, torch.ones((n, length + n), dtype=torch.bool, device=device).tril(length)))
            pos += n
            length += n

        pref_states = torch.cat(pref_parts, dim=1) if len(pref_parts) > 1 else pref_parts[0]
        pref_pe = embed_nd_rope(torch.cat(pref_ids, dim=0).unsqueeze(0), self.axes_dims_rope)

        hh = torch.arange(h, device=device, dtype=torch.float32) - (h - h // 2)
        ww = torch.arange(w, device=device, dtype=torch.float32) - (w - w // 2)
        tgt_ids = torch.stack([torch.full((h, w), pos, device=device, dtype=torch.float32), hh[:, None].expand(h, w), ww[None, :].expand(h, w)], dim=-1).flatten(0, 1)
        tgt_pe = embed_nd_rope(tgt_ids.unsqueeze(0), self.axes_dims_rope)
        full_segs = pref_segs + [(length, length + h * w, None)]
        return pref_states, pref_pe, pref_segs, tgt_pe, full_segs, length

    @torch.no_grad()
    def compute_prefix_kv(self, pref_states: torch.Tensor, pref_pe: torch.Tensor, pref_segs, dtype: torch.dtype):
        temb0 = self.time_text_embed(torch.zeros(1, device=pref_states.device, dtype=dtype), dtype)
        s1, g1, s2, g2 = self.modulation(temb0).chunk(4, dim=-1)
        mod_pref = (s1.unsqueeze(1), g1.tanh().unsqueeze(1), s2.unsqueeze(1), g2.tanh().unsqueeze(1))
        x = pref_states
        k_list, v_list = [], []
        for b in self.transformer_blocks:
            x, k_h, v_h = b.forward_prefix_fill(x, mod_pref, pref_pe, pref_segs)
            k_list.append(k_h)
            v_list.append(v_h)
        return k_list, v_list

    @torch.no_grad()
    def forward_cached_step(
        self,
        x_lat: torch.Tensor,
        t: torch.Tensor,
        tgt_pe: torch.Tensor,
        k_list: List[torch.Tensor],
        v_list: List[torch.Tensor],
    ) -> torch.Tensor:
        B, C, H, W = x_lat.shape
        dtype = x_lat.dtype
        temb = self.time_text_embed(t, dtype)
        s1, g1, s2, g2 = self.modulation(temb).chunk(4, dim=-1)
        mod_tgt = (s1.unsqueeze(1), g1.tanh().unsqueeze(1), s2.unsqueeze(1), g2.tanh().unsqueeze(1))
        h = self.img_in(x_lat.flatten(2).transpose(1, 2))
        for i, b in enumerate(self.transformer_blocks):
            h = b.forward_target_cached(h, mod_tgt, tgt_pe, k_list[i], v_list[i])
        h = self.norm_out(h, temb)
        h = self.proj_out(h)
        return h.transpose(1, 2).reshape(B, self.out_channels, H, W)

    @torch.no_grad()
    def forward_cached_step_bcfg(
        self,
        x_lat: torch.Tensor,
        t2: torch.Tensor,
        tgt_pe: torch.Tensor,
        c_k_list: List[torch.Tensor],
        c_v_list: List[torch.Tensor],
        u_k_list: List[torch.Tensor],
        u_v_list: List[torch.Tensor],
    ) -> torch.Tensor:
        # B=2 batched target GEMMs/norms/MLPs + split attn_mask=None FlashAttention (cond & uncond)
        B, C, H, W = x_lat.shape  # B == 2: [cond, uncond]
        dtype = x_lat.dtype
        temb = self.time_text_embed(t2, dtype)
        s1, g1, s2, g2 = self.modulation(temb).chunk(4, dim=-1)
        g1 = g1.tanh()
        g2 = g2.tanh()
        s1_u, g1_u, s2_u, g2_u = s1.unsqueeze(1), g1.unsqueeze(1), s2.unsqueeze(1), g2.unsqueeze(1)
        h = self.img_in(x_lat.flatten(2).transpose(1, 2))
        N = h.shape[1]
        for i, b in enumerate(self.transformer_blocks):
            h1 = b.img_norm1(h) * (1.0 + s1_u)
            attn = b.attn
            if attn.fused:
                q, k, v = attn.qkv(h1).view(B, N, 3 * attn.heads, attn.dim_head).split(attn.heads, dim=2)
            else:
                q = attn.to_q(h1).view(B, N, attn.heads, attn.dim_head)
                k = attn.to_k(h1).view(B, N, attn.heads, attn.dim_head)
                v = attn.to_v(h1).view(B, N, attn.heads, attn.dim_head)
            q = apply_rope1(attn.norm_q(q), tgt_pe).transpose(1, 2)
            k = apply_rope1(attn.norm_k(k), tgt_pe).transpose(1, 2)
            v = v.transpose(1, 2)
            # Split FlashAttention (zero padding, attn_mask=None)
            o_c = F.scaled_dot_product_attention(q[:1], torch.cat([c_k_list[i], k[:1]], dim=2), torch.cat([c_v_list[i], v[:1]], dim=2), attn_mask=None)
            o_u = F.scaled_dot_product_attention(q[1:2], torch.cat([u_k_list[i], k[1:2]], dim=2), torch.cat([u_v_list[i], v[1:2]], dim=2), attn_mask=None)
            o = torch.cat([o_c, o_u], dim=0).transpose(1, 2).flatten(2)
            h = h + attn.to_out[0](o) * g1_u
            h2 = b.img_norm2(h) * (1.0 + s2_u)
            h = h + b.img_mlp(h2) * g2_u
        h = self.norm_out(h, temb)
        h = self.proj_out(h)
        return h.transpose(1, 2).reshape(B, self.out_channels, H, W)

    @torch.no_grad()
    def forward_full_step(
        self,
        x_lat: torch.Tensor,
        sigma: float,
        pref_states: torch.Tensor,
        pref_pe: torch.Tensor,
        tgt_pe: torch.Tensor,
        full_segs,
        prefix_len: int,
    ) -> torch.Tensor:
        B, C, H, W = x_lat.shape
        dtype = x_lat.dtype
        t_val = float(torch.tensor(sigma * 1000.0, dtype=dtype).item()) / 1000.0
        t = torch.cat([
            torch.full((B,), t_val, device=x_lat.device, dtype=dtype),
            torch.zeros(1, device=x_lat.device, dtype=dtype),
        ])
        temb = self.time_text_embed(t, dtype)
        s1, g1, s2, g2 = self.modulation(temb).chunk(4, dim=-1)
        g1 = g1.tanh()
        g2 = g2.tanh()
        mod_pref = (s1[-1:].unsqueeze(1), g1[-1:].unsqueeze(1), s2[-1:].unsqueeze(1), g2[-1:].unsqueeze(1))
        mod_tgt = (s1[:-1].unsqueeze(1), g1[:-1].unsqueeze(1), s2[:-1].unsqueeze(1), g2[:-1].unsqueeze(1))
        tgt_states = self.img_in(x_lat.flatten(2).transpose(1, 2))
        h = torch.cat([pref_states, tgt_states], dim=1)
        pe = torch.cat([pref_pe, tgt_pe], dim=1)
        for b in self.transformer_blocks:
            h = b.forward_full(h, mod_pref, mod_tgt, pe, full_segs, prefix_len)
        h = self.norm_out(h[:, prefix_len:], temb[:-1])
        h = self.proj_out(h)
        return h.transpose(1, 2).reshape(B, self.out_channels, H, W)


@dataclass
class EngineConfig:
    model_root: str = "/models"
    vae_path: str = "/models/vae/qwen_image_2.1_vae_bf16.safetensors"
    fast_load: bool = True
    prefix_cache: bool = True
    fuse_weights: bool = True
    compile_dit: bool = True
    compile_vae: bool = False
    precision: str = "bf16"  # bf16 | fp8 | fp8_sel | nvfp4 | nvfp4_sel
    te_precision: str = "bf16"  # bf16 | fp8
    te_lru_cache: bool = True
    te_cache_size: int = 32
    batched_cfg: bool = False
    lora_path: Optional[str] = None
    lora_scale: float = 1.0


class QwenImage21Engine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.latents_mean = torch.tensor(LATENTS_MEAN, device=self.device, dtype=self.dtype).view(1, 64, 1, 1)
        self.latents_std = torch.tensor(LATENTS_STD, device=self.device, dtype=self.dtype).view(1, 64, 1, 1)
        self._te_cache: OrderedDict[Tuple[Any, ...], Tuple[torch.Tensor, List[int]]] = OrderedDict()
        self._pre_norm_hidden: Optional[torch.Tensor] = None
        self.load_s = 0.0
        self.load_breakdown: Dict[str, float] = {}
        self._load_all()

    def _load_all(self):
        t0 = time.perf_counter()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        te_dir = os.environ.get("TE_DIR", os.path.join(self.cfg.model_root, "text_encoder"))
        dit_dir = os.environ.get("DIT_DIR", os.path.join(self.cfg.model_root, "dit"))

        # 1. Text Encoder
        t_te0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(te_dir, local_files_only=True)
        if self.cfg.fast_load:
            from accelerate import init_empty_weights
            with open(os.path.join(te_dir, "config.json")) as f:
                te_cfg = self._load_te_config(te_dir)
            with init_empty_weights():
                self.te_model = Qwen3VLForConditionalGeneration(te_cfg)
            shards = sorted(glob.glob(os.path.join(te_dir, "model-*.safetensors")))
            for sh in shards:
                sd = load_file(sh, device="cuda")
                self.te_model.load_state_dict(sd, strict=False, assign=True)
                del sd
            # tie lm_head if needed, eval
            self.te_model.eval()
        else:
            self.te_model = Qwen3VLForConditionalGeneration.from_pretrained(
                te_dir, torch_dtype=torch.bfloat16, local_files_only=True
            ).to(self.device).eval()

        # Register hook on last decoder layer BEFORE final RMSNorm (layer_norm_hidden_state=False)
        last_layer = self.te_model.model.language_model.layers[-1]
        def _hook(_mod, _inp, out):
            self._pre_norm_hidden = out[0] if isinstance(out, tuple) else out
        self._hook_handle = last_layer.register_forward_hook(_hook)

        if self.cfg.te_precision == "fp8":
            self._quantize_te_fp8()
        self.load_breakdown["te_s"] = round(time.perf_counter() - t_te0, 3)

        # 2. DiT
        t_dit0 = time.perf_counter()
        with open(os.path.join(dit_dir, "config.json")) as f:
            dit_cfg = json.load(f)
        dit_path = os.path.join(dit_dir, "diffusion_pytorch_model.safetensors")
        if self.cfg.fast_load:
            sd = load_file(dit_path, device="cuda")
            with torch.device("meta"):
                self.dit = QwenImage21DiT(dit_cfg)
            self.dit.load_state_dict(sd, strict=True, assign=True)
            del sd
        else:
            sd = load_file(dit_path, device="cpu")
            self.dit = QwenImage21DiT(dit_cfg)
            self.dit.load_state_dict(sd, strict=True)
            del sd
            self.dit.to(device=self.device, dtype=self.dtype)
        self.dit.eval()
        if self.cfg.lora_path:
            self._merge_lora(self.cfg.lora_path, self.cfg.lora_scale)
        if self.cfg.fuse_weights:
            self.dit.fuse_weights()
        if self.cfg.precision != "bf16":
            self.dit.quantize(self.cfg.precision)
        if self.cfg.compile_dit:
            self._compiled_cached_step = torch.compile(self.dit.forward_cached_step, mode="default", dynamic=True)
            self._compiled_bcfg_step = torch.compile(self.dit.forward_cached_step_bcfg, mode="default", dynamic=True)
        else:
            self._compiled_cached_step = None
            self._compiled_bcfg_step = None
        self.load_breakdown["dit_s"] = round(time.perf_counter() - t_dit0, 3)

        # 3. VAE
        t_vae0 = time.perf_counter()
        if self.cfg.fast_load:
            vsd = load_file(self.cfg.vae_path, device="cuda")
            with torch.device("meta"):
                self.vae = Wan22VAE()
            self.vae.load_state_dict(vsd, strict=True, assign=True)
            del vsd
        else:
            vsd = load_file(self.cfg.vae_path, device="cpu")
            self.vae = Wan22VAE()
            self.vae.load_state_dict(vsd, strict=True)
            del vsd
            self.vae.to(device=self.device, dtype=self.dtype)
        self.vae.eval().to(self.dtype)
        if self.cfg.compile_vae:
            self.vae.decoder = torch.compile(self.vae.decoder, mode="default", dynamic=True)
        self.load_breakdown["vae_s"] = round(time.perf_counter() - t_vae0, 3)

        torch.cuda.synchronize()
        self.load_s = round(time.perf_counter() - t0, 3)

    def _merge_lora(self, lora_path: str, scale: float = 1.0):
        lsd = load_file(lora_path, device=str(self.device))
        # Group pairs transformer.<module_path>.lora_{A,B}.weight
        pairs = {}
        for k, v in lsd.items():
            if k.endswith(".lora_A.weight"):
                pairs.setdefault(k[:-len(".lora_A.weight")], {})["A"] = v
            elif k.endswith(".lora_B.weight"):
                pairs.setdefault(k[:-len(".lora_B.weight")], {})["B"] = v
        merged = 0
        for mod_key, ab in pairs.items():
            rel = mod_key[len("transformer."):] if mod_key.startswith("transformer.") else mod_key
            obj = self.dit
            for part in rel.split("."):
                obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
            delta = (ab["B"].float() @ ab["A"].float()) * float(scale)
            obj.weight.data = (obj.weight.data.float() + delta).to(obj.weight.dtype)
            merged += 1
        del lsd, pairs
        torch.cuda.empty_cache()
        print(f"[qi21] Merged {merged} LoRA layers from {os.path.basename(lora_path)} (scale={scale})")

    def _load_te_config(self, te_dir: str):
        from transformers import AutoConfig
        return AutoConfig.from_pretrained(te_dir, local_files_only=True)

    def _quantize_te_fp8(self):
        # Dynamic FP8 on Qwen3VL text decoder MLP/attn linear layers (non-vision)
        for layer in self.te_model.model.language_model.layers:
            for attr_path in [
                ("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
                ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"),
            ]:
                parent = getattr(layer, attr_path[0])
                lin = getattr(parent, attr_path[1])
                setattr(parent, attr_path[1], ScaledFP8Linear(lin.in_features, lin.out_features, lin.weight.data))

    @torch.no_grad()
    def encode_prompt(self, prompt: str, images: Optional[List[Image.Image]] = None) -> Tuple[torch.Tensor, List[int]]:
        images = images or []
        if not images and self.cfg.te_lru_cache:
            key = (prompt,)
            if key in self._te_cache:
                self._te_cache.move_to_end(key)
                emb, slots = self._te_cache[key]
                return emb, list(slots)

        if images:
            refs = " ".join(f"<image{i+1}>{VISION_BLOCK}" for i in range(len(images)))
            text = T2I_TEMPLATE.replace("{}", refs + prompt, 1)
            inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt").to(self.device)
        else:
            text = T2I_TEMPLATE.format(prompt)
            inputs = self.processor(text=[text], return_tensors="pt").to(self.device)

        input_ids = inputs["input_ids"][0]
        self._pre_norm_hidden = None
        _ = self.te_model(**inputs, use_cache=False)
        hidden = self._pre_norm_hidden  # (1, L, 4096) in bf16

        # Drop everything before 2nd <|im_start|> (151644) and drop image_pad (151655) spans
        im_starts = (input_ids == 151644).nonzero(as_tuple=False).flatten().tolist()
        cut = im_starts[1] if len(im_starts) > 1 else 0
        keep = torch.ones(input_ids.shape[0], dtype=torch.bool)
        keep[:cut] = False

        slots: List[int] = []
        if images:
            is_img = (input_ids == 151655).cpu().tolist()
            i = 0
            while i < len(is_img):
                if is_img[i]:
                    j = i
                    while j < len(is_img) and is_img[j]:
                        j += 1
                    keep[i:j] = False
                    slots.append(int(keep[:i].sum()))
                    i = j
                else:
                    i += 1

        out = hidden[:, keep.to(self.device)].contiguous()
        if not images and self.cfg.te_lru_cache:
            key = (prompt,)
            self._te_cache[key] = (out, list(slots))
            if len(self._te_cache) > self.cfg.te_cache_size:
                self._te_cache.popitem(last=False)
        return out, slots

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        steps: int = 25,
        cfg_scale: float = 5.0,
        seed: int = 42,
        ref_images: Optional[List[Image.Image]] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        ref_images = ref_images or []
        if cfg_scale > 1.0 and negative_prompt == "":
            negative_prompt = " "

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 1. Text + ref latent encode
        cond_emb, cond_slots = self.encode_prompt(prompt, ref_images)
        if cfg_scale > 1.0:
            uncond_emb, uncond_slots = self.encode_prompt(negative_prompt, ref_images)
        else:
            uncond_emb, uncond_slots = None, []

        ref_latents: List[torch.Tensor] = []
        if ref_images:
            import torchvision.transforms.functional as TF
            for im in ref_images:
                rgb = im.convert("RGB")
                t_im = TF.to_tensor(rgb).unsqueeze(0).to(device=self.device, dtype=self.dtype) * 2.0 - 1.0
                lat = self.vae.encode_img(t_im)
                lat = (lat - self.latents_mean) / self.latents_std
                ref_latents.append(lat)

        torch.cuda.synchronize()
        te_s = time.perf_counter() - t0

        # 2. Sample setup (ComfyUI CPU generator seed semantics!)
        lh, lw = height // 16, width // 16
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.randn((1, 64, lh, lw), generator=gen, dtype=torch.float32).to(device=self.device, dtype=self.dtype)
        sigmas = simple_flux_sigmas(steps, shift=0.69)

        t_dit0 = time.perf_counter()
        c_pref_states, c_pref_pe, c_pref_segs, c_tgt_pe, c_full_segs, c_pref_len = self.dit.prepare_geometry(
            lh, lw, cond_emb, ref_latents, cond_slots, self.device
        )
        if cfg_scale > 1.0:
            u_pref_states, u_pref_pe, u_pref_segs, u_tgt_pe, u_full_segs, u_pref_len = self.dit.prepare_geometry(
                lh, lw, uncond_emb, ref_latents, uncond_slots, self.device
            )

        t_sched = ((sigmas[:-1].to(device=self.device, dtype=torch.float32) * 1000.0).to(self.dtype) / 1000.0).to(self.dtype)
        use_bcfg = bool(self.cfg.prefix_cache and self.cfg.batched_cfg and cfg_scale > 1.0 and not ref_latents)
        if self.cfg.prefix_cache:
            c_k, c_v = self.dit.compute_prefix_kv(c_pref_states, c_pref_pe, c_pref_segs, self.dtype)
            if cfg_scale > 1.0:
                u_k, u_v = self.dit.compute_prefix_kv(u_pref_states, u_pref_pe, u_pref_segs, self.dtype)
            step_fn = self._compiled_cached_step if self._compiled_cached_step is not None else self.dit.forward_cached_step
            bcfg_fn = self._compiled_bcfg_step if self._compiled_bcfg_step is not None else self.dit.forward_cached_step_bcfg

        for i in range(steps):
            sigma_hat = float(sigmas[i].item())
            sigma_next = float(sigmas[i + 1].item())
            t_i = t_sched[i:i+1]
            if use_bcfg:
                # Note: cond and uncond may differ in trailing text length so c_tgt_pe[pos] differs from u_tgt_pe[pos]!
                # Pass cat([c_tgt_pe, u_tgt_pe], dim=0)? Actually in T2I, pos=len(txt_cond) vs pos=len(txt_uncond), so tgt_pe only differs by scalar pos offset on axis 0 (16 dims)!
                t2 = t_i.expand(2)
                pe2 = torch.cat([c_tgt_pe, u_tgt_pe], dim=0)
                v_cu = bcfg_fn(torch.cat([x, x], dim=0), t2, pe2, c_k, c_v, u_k, u_v)
                v_cond, v_uncond = v_cu[:1], v_cu[1:2]
                model_out = v_uncond + cfg_scale * (v_cond - v_uncond)
            elif self.cfg.prefix_cache:
                v_cond = step_fn(x, t_i, c_tgt_pe, c_k, c_v)
                if cfg_scale > 1.0:
                    v_uncond = step_fn(x, t_i, u_tgt_pe, u_k, u_v)
                    model_out = v_uncond + cfg_scale * (v_cond - v_uncond)
                else:
                    model_out = v_cond
            else:
                v_cond = self.dit.forward_full_step(x, sigma_hat, c_pref_states, c_pref_pe, c_tgt_pe, c_full_segs, c_pref_len)
                if cfg_scale > 1.0:
                    v_uncond = self.dit.forward_full_step(x, sigma_hat, u_pref_states, u_pref_pe, u_tgt_pe, u_full_segs, u_pref_len)
                    model_out = v_uncond + cfg_scale * (v_cond - v_uncond)
                else:
                    model_out = v_cond

            # CONST Euler: denoised = x - model_out * sigma; d = (x - denoised) / sigma = model_out
            dt = sigma_next - sigma_hat
            x = (x.float() + model_out.float() * dt).to(self.dtype)

        torch.cuda.synchronize()
        dit_s = time.perf_counter() - t_dit0

        # 3. VAE Decode
        t_vae0 = time.perf_counter()
        z = x * self.latents_std + self.latents_mean
        dec = self.vae.decode_img(z)
        rgb = ((dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)[0]
        arr = (rgb.permute(1, 2, 0).mul(255.0).round().to(torch.uint8)).cpu().numpy()
        out_img = Image.fromarray(arr, mode="RGB")
        torch.cuda.synchronize()
        vae_s = time.perf_counter() - t_vae0

        total_s = time.perf_counter() - t0
        peak_gib = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        metrics = {
            "te_s": round(te_s, 3),
            "dit_s": round(dit_s, 3),
            "dit_step_ms": round(dit_s * 1000.0 / steps, 2),
            "vae_s": round(vae_s, 3),
            "total_s": round(total_s, 3),
            "peak_vram_gib": round(peak_gib, 2),
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg_scale,
            "seed": seed,
        }
        return out_img, metrics
