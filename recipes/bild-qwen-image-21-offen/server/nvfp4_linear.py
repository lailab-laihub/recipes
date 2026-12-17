"""Native Blackwell (sm_121) NVFP4 Linear via fused Triton quant+swizzle + torch.nn.functional.scaled_mm."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
E4M3_EPS = 0.015625


@triton.jit
def _nvfp4_quant_swizzle_kernel(
    x_ptr,
    t_scale_ptr,
    q_ptr,
    s_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    n_col_blocks,
):
    pid_m32 = tl.program_id(0)
    pid_cb = tl.program_id(1)

    rb = pid_m32 // 4
    r_hi = pid_m32 % 4
    r_lo = tl.arange(0, 32)
    row = pid_m32 * 32 + r_lo
    row_mask = row < M

    col_base = pid_cb * 64
    g = tl.arange(0, 4)  # 4 blocks of 16 columns
    p = tl.arange(0, 8)  # 8 pairs per block
    offs_base = row[:, None, None] * stride_xm + (col_base + g[None, :, None] * 16 + p[None, None, :] * 2)
    m_col = (col_base + g[None, :, None] * 16 + p[None, None, :] * 2) < K
    m_even = row_mask[:, None, None] & m_col

    x_even = tl.load(x_ptr + offs_base, mask=m_even, other=0.0).to(tl.float32)
    x_odd = tl.load(x_ptr + offs_base + 1, mask=m_even, other=0.0).to(tl.float32)

    amax_blk = tl.max(tl.maximum(tl.abs(x_even), tl.abs(x_odd)), axis=2)  # (32, 4)

    t_scale = tl.load(t_scale_ptr).to(tl.float32)
    scaled_bs = tl.clamp(amax_blk / (6.0 * t_scale), 0.015625, 448.0)
    bs_fp8 = scaled_bs.to(tl.float8e4nv)
    bs_f32 = bs_fp8.to(tl.float32)

    recip = 1.0 / (t_scale * bs_f32)
    s_even = x_even * recip[:, :, None]
    s_odd = x_odd * recip[:, :, None]

    # cvt.rn.satfinite.e2m1x2.f32 d, a, b packs b in bits 0..3 (even) and a in bits 4..7 (odd)
    packed = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 tmp;
            cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1;
            cvt.u32.u8 $0, tmp;
        }
        """,
        constraints="=r,f,f",
        args=[s_even, s_odd],
        dtype=tl.uint8,
        is_pure=True,
        pack=1,
    )

    q_offs = row[:, None, None] * stride_qm + (col_base // 2 + g[None, :, None] * 8 + p[None, None, :])
    tl.store(q_ptr + q_offs, packed, mask=m_col)

    tile_base = (rb * n_col_blocks + pid_cb) * 512
    s_offs = tile_base + r_lo[:, None] * 16 + r_hi * 4 + g[None, :]
    tl.store(s_ptr + s_offs, bs_fp8)


@torch.library.custom_op("ideogram_nvfp4::quantize_swizzle", mutates_args=())
def nvfp4_quantize_swizzle(x2d: torch.Tensor, t_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x2d.shape
    M_pad = ((M + 127) // 128) * 128
    n_rb = M_pad // 128
    n_cb = (K + 63) // 64
    q_out = torch.empty((M_pad, K // 2), dtype=torch.uint8, device=x2d.device)
    s_out = torch.empty((n_rb * n_cb * 512,), dtype=torch.float8_e4m3fn, device=x2d.device)
    _nvfp4_quant_swizzle_kernel[(M_pad // 32, n_cb)](
        x2d,
        t_scale,
        q_out,
        s_out,
        M,
        K,
        x2d.stride(0),
        q_out.stride(0),
        n_cb,
    )
    return q_out, s_out


@nvfp4_quantize_swizzle.register_fake
def _(x2d: torch.Tensor, t_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x2d.shape
    M_pad = ((M + 127) // 128) * 128
    n_rb = M_pad // 128
    n_cb = (K + 63) // 64
    q_out = torch.empty((M_pad, K // 2), dtype=torch.uint8, device=x2d.device)
    s_out = torch.empty((n_rb * n_cb * 512,), dtype=torch.float8_e4m3fn, device=x2d.device)
    return q_out, s_out


def quantize_weight_nvfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize static weight matrix (N, K) -> (w_fp4_uint8 [N_pad, K//2], w_scale_swizzled, t_scale [1])."""
    w = w.detach().contiguous()
    N, K = w.shape
    assert N % 128 == 0 and K % 64 == 0, f"NVFP4 requires N%128==0 and K%64==0, got ({N}, {K})"
    t_scale = (w.abs().amax().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX)).clamp(min=1e-12).reshape(1)
    q_w, s_w = nvfp4_quantize_swizzle(w.to(torch.bfloat16), t_scale.reshape(()))
    return q_w, s_w, t_scale


def nvfp4_linear_op(
    x2d: torch.Tensor,
    w_q_u8: torch.Tensor,
    w_s_blk: torch.Tensor,
    w_t_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply NVFP4 scaled_mm for (M, K) x (N, K)^T -> (M, N)."""
    M = x2d.shape[0]
    t_x = (x2d.abs().amax().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX)).clamp(min=1e-12)
    q_x, s_x = nvfp4_quantize_swizzle(x2d, t_x)
    y = scaled_mm(
        q_x.view(torch.float4_e2m1fn_x2),
        w_q_u8.view(torch.float4_e2m1fn_x2).t(),
        scale_a=[s_x, t_x.reshape(1)],
        scale_recipe_a=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
        scale_b=[w_s_blk, w_t_scale],
        scale_recipe_b=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
        swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
        swizzle_b=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
        output_dtype=x2d.dtype,
    )
    return y[:M]


class ScaledNVFP4Linear(nn.Module):
    """Plain-buffer NVFP4 Linear for Blackwell sm_121 via scaled_mm."""

    def __init__(self, lin: nn.Linear) -> None:
        super().__init__()
        w_q, w_s, w_t = quantize_weight_nvfp4(lin.weight)
        self.register_buffer("w_q_u8", w_q)
        self.register_buffer("w_s_blk", w_s)
        self.register_buffer("w_t_scale", w_t)
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().clone())
        else:
            self.bias = None
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.compute_dtype = lin.weight.dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        y = nvfp4_linear_op(x2d, self.w_q_u8, self.w_s_blk, self.w_t_scale)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)
