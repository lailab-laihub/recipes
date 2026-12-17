"""Standalone PyTorch Wan2.2 VAE for Qwen-Image-2.1 (64 latent channels, 16x spatial, RGBA)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

CACHE_T = 2
STRIP_ELEMS = 2 ** 24


class CausalConv3d(nn.Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = 2 * self.padding[0]
        self.padding = (0, self.padding[1], self.padding[2])

    def forward(self, x, cache_x=None, cache_list=None, cache_idx=None):
        if cache_list is not None:
            cache_x = cache_list[cache_idx]
            cache_list[cache_idx] = None
        if cache_x is None and x.shape[2] == 1:
            k_t = min(self.weight.shape[2], x.shape[2])
            w = self.weight[:, :, -k_t:, :, :]
            return F.conv3d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self._padding > 0:
            padding_needed = self._padding
            if cache_x is not None:
                cache_x = cache_x.to(x.device)
                x = torch.cat([cache_x, x], dim=2)
                padding_needed -= cache_x.shape[2]
            if padding_needed > 0:
                x = F.pad(x, (0, 0, 0, 0, padding_needed, 0))
        return super().forward(x)


class RMS_norm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None

    def forward(self, x):
        dim = 1 if self.channel_first else -1
        out = F.normalize(x, dim=dim) * self.scale * self.gamma.to(dtype=x.dtype, device=x.device)
        if self.bias is not None:
            out = out + self.bias.to(dtype=x.dtype, device=x.device)
        return out


def strip_apply(fn, x, scale=1, halo=1, out=None):
    n = -(-x.numel() * scale * scale // STRIP_ELEMS)
    if n <= 1 and out is None:
        return fn(x)
    add = out is not None
    size = x.shape[-2]
    step = -(-size // n)
    for a in range(0, size, step):
        b = min(size, a + step)
        lo = max(0, a - halo)
        y = fn(x.narrow(-2, lo, min(size, b + halo) - lo)).narrow(-2, (a - lo) * scale, (b - a) * scale)
        if out is None:
            out = y.new_empty(*y.shape[:-2], size * scale, y.shape[-1])
        dst = out.narrow(-2, a * scale, (b - a) * scale)
        if add:
            dst.add_(y)
        else:
            dst.copy_(y)
    return out


class Resample(nn.Module):
    def __init__(self, dim, mode, temporal_kernel=3):
        super().__init__()
        self.dim = dim
        self.mode = mode
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (temporal_kernel, 1, 1), padding=(temporal_kernel // 2, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
            self.time_conv = CausalConv3d(dim, dim, (temporal_kernel, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        if feat_cache is None and self.mode in ("upsample2d", "upsample3d"):
            x = strip_apply(self.resample, x, scale=2)
        else:
            x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)
        return x


def conv3x3(in_dim, out_dim, temporal_kernel=3):
    return CausalConv3d(in_dim, out_dim, (temporal_kernel, 3, 3), padding=(temporal_kernel // 2, 1, 1))


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0, temporal_kernel=3):
        super().__init__()
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            conv3x3(in_dim, out_dim, temporal_kernel),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            conv3x3(out_dim, out_dim, temporal_kernel),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_cache is None:
            return strip_apply(lambda s: self.residual(s).add_(self.shortcut(s)), x, halo=2)
        return self.residual(x) + self.shortcut(x)


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        # (bt, 1, hw, c) for single-head SDPA
        bt, ch, hh, ww = q.shape
        n = hh * ww
        q = q.reshape(bt, 1, ch, n).transpose(-1, -2)
        k = k.reshape(bt, 1, ch, n).transpose(-1, -2)
        v = v.reshape(bt, 1, ch, n).transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(bt, ch, hh, ww)
        out = self.proj(out)
        out = rearrange(out, "(b t) c h w -> b c t h w", t=t)
        return out + identity


class AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.out_channels = out_channels
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x):
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        x = x.view(B, C, T // self.factor_t, self.factor_t, H // self.factor_s, self.factor_s, W // self.factor_s, self.factor_s)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(B, C * self.factor, T // self.factor_t, H // self.factor_s, W // self.factor_s)
        x = x.view(B, self.out_channels, self.group_size, T // self.factor_t, H // self.factor_s, W // self.factor_s)
        return x.mean(dim=2)


class DupUp3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x, first_chunk=False):
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(x.size(0), self.out_channels, self.factor_t, self.factor_s, self.factor_s, x.size(2), x.size(3), x.size(4))
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(x.size(0), self.out_channels, x.size(2) * self.factor_t, x.size(4) * self.factor_s, x.size(6) * self.factor_s)
        if first_chunk:
            x = x[:, :, self.factor_t - 1:, :, :]
        return x


class Down_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_downsample=False, down_flag=False, temporal_kernel=3):
        super().__init__()
        self.avg_shortcut = AvgDown3D(in_dim, out_dim, factor_t=2 if temperal_downsample else 1, factor_s=2 if down_flag else 1)
        layers = []
        for _ in range(mult):
            layers.append(ResidualBlock(in_dim, out_dim, dropout, temporal_kernel=temporal_kernel))
            in_dim = out_dim
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            layers.append(Resample(out_dim, mode=mode, temporal_kernel=temporal_kernel))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, x):
        x_copy = x
        for module in self.downsamples:
            x = module(x)
        return x + self.avg_shortcut(x_copy)


class Up_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_upsample=False, up_flag=False, temporal_kernel=3):
        super().__init__()
        self.avg_shortcut = DupUp3D(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2 if up_flag else 1) if up_flag else None
        layers = []
        for _ in range(mult):
            layers.append(ResidualBlock(in_dim, out_dim, dropout, temporal_kernel=temporal_kernel))
            in_dim = out_dim
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            layers.append(Resample(out_dim, mode=mode, temporal_kernel=temporal_kernel))
        self.upsamples = nn.Sequential(*layers)

    def forward(self, x, first_chunk=False):
        x_main = x
        for module in self.upsamples:
            x_main = module(x_main)
        if self.avg_shortcut is not None:
            return strip_apply(lambda s: self.avg_shortcut(s, first_chunk), x, scale=self.avg_shortcut.factor_s, halo=0, out=x_main)
        return x_main


class Encoder3d(nn.Module):
    def __init__(self, dim=128, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[True, True, False], dropout=0.0, in_channels=12, temporal_kernel=3):
        super().__init__()
        dims = [dim * u for u in [1] + dim_mult]
        self.conv1 = conv3x3(in_channels, dims[0], temporal_kernel)
        downsamples = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_flag = temperal_downsample[i] if i < len(temperal_downsample) else False
            downsamples.append(Down_ResidualBlock(in_d, out_d, dropout, num_res_blocks, temperal_downsample=t_flag, down_flag=i != len(dim_mult) - 1, temporal_kernel=temporal_kernel))
        self.downsamples = nn.Sequential(*downsamples)
        out_dim = dims[-1]
        self.middle = nn.Sequential(ResidualBlock(out_dim, out_dim, dropout, temporal_kernel), AttentionBlock(out_dim), ResidualBlock(out_dim, out_dim, dropout, temporal_kernel))
        self.head = nn.Sequential(RMS_norm(out_dim, images=False), nn.SiLU(), conv3x3(out_dim, z_dim, temporal_kernel))

    def forward(self, x):
        x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x)
        for layer in self.middle:
            x = layer(x)
        for layer in self.head:
            x = layer(x)
        return x


class Decoder3d(nn.Module):
    def __init__(self, dim=128, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_upsample=[False, True, True], dropout=0.0, out_channels=12, temporal_kernel=3):
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv1 = conv3x3(z_dim, dims[0], temporal_kernel)
        self.middle = nn.Sequential(ResidualBlock(dims[0], dims[0], dropout, temporal_kernel), AttentionBlock(dims[0]), ResidualBlock(dims[0], dims[0], dropout, temporal_kernel))
        upsamples = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_flag = temperal_upsample[i] if i < len(temperal_upsample) else False
            upsamples.append(Up_ResidualBlock(in_d, out_d, dropout, num_res_blocks + 1, temperal_upsample=t_flag, up_flag=i != len(dim_mult) - 1, temporal_kernel=temporal_kernel))
        self.upsamples = nn.Sequential(*upsamples)
        self.head = nn.Sequential(RMS_norm(dims[-1], images=False), nn.SiLU(), conv3x3(dims[-1], out_channels, temporal_kernel))

    def forward(self, x, first_chunk=True):
        x = self.conv1(x)
        for layer in self.middle:
            x = layer(x)
        for layer in self.upsamples:
            x = layer(x, first_chunk=first_chunk)
        for layer in self.head:
            x = layer(x)
        return x


class Wan22VAE(nn.Module):
    def __init__(self, dim=96, dec_dim=144, z_dim=64, dim_mult=(1, 2, 4, 8, 8), num_res_blocks=2, temperal_downsample=(False, True, True, True), image_channels=4, temporal_kernel=1):
        super().__init__()
        dim_mult = list(dim_mult)
        temperal_downsample = list(temperal_downsample)
        self.encoder = Encoder3d(dim, z_dim * 2, dim_mult, num_res_blocks, [], temperal_downsample, 0.0, in_channels=image_channels, temporal_kernel=temporal_kernel)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dec_dim, z_dim, dim_mult, num_res_blocks, [], temperal_downsample[::-1], 0.0, out_channels=image_channels, temporal_kernel=temporal_kernel)

    @torch.no_grad()
    def encode_img(self, x_rgb):
        # x_rgb: (B, 3, H, W) in [-1, 1]
        if x_rgb.shape[1] == 3:
            alpha = torch.ones_like(x_rgb[:, :1])
            x_rgba = torch.cat([x_rgb, alpha], dim=1)
        else:
            x_rgba = x_rgb
        return self.conv1(self.encoder(x_rgba.unsqueeze(2))).chunk(2, dim=1)[0].squeeze(2)

    @torch.no_grad()
    def decode_img(self, z):
        # z: (B, 64, h, w)
        out = self.decoder(self.conv2(z.unsqueeze(2)), first_chunk=True).squeeze(2)
        return out[:, :3]
