"""
L1-Resident Cortical Microcolumn & Shared Polymorphic Attention Banks
=====================================================================
Defines the `O(1)` shared nonlinear circuit libraries reused across cortical width and depth.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalDWConv1D(nn.Module):
    """Causal depthwise 1D convolution providing local shift/tuple context (`k=4`)."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=self.pad, groups=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.transpose(1, 2))
        return y[..., : -self.pad].transpose(1, 2)


class CorticalMicrocolumnBank(nn.Module):
    """
    Global L1-resident library of `M` nonlinear SwiGLU microcolumns `f_m : R^r_in -> R^h_col -> R^r_out`.

    Its parameter count `M * (2 * r_in * h_col + h_col * r_out + 2 * h_col + r_out)` is strictly `O(1)`
    with respect to model width `D` and network depth `L`.
    """

    def __init__(self, num_circuits: int = 4, r_in: int = 36, h_col: int = 32, r_out: int = 16):
        super().__init__()
        self.num_circuits = num_circuits
        self.r_in = r_in
        self.h_col = h_col
        self.r_out = r_out

        self.W_g = nn.Parameter(
            torch.stack([nn.init.orthogonal_(torch.empty(r_in, h_col)) * 1.05 for _ in range(num_circuits)])
        )
        self.b_g = nn.Parameter(torch.randn(num_circuits, 1, h_col) * 0.15)
        self.W_u = nn.Parameter(
            torch.stack([nn.init.orthogonal_(torch.empty(r_in, h_col)) * 1.05 for _ in range(num_circuits)])
        )
        self.b_u = nn.Parameter(torch.zeros(num_circuits, 1, h_col))
        self.W_d = nn.Parameter(
            torch.stack([nn.init.orthogonal_(torch.empty(h_col, r_out)) * 0.65 for _ in range(num_circuits)])
        )
        self.b_d = nn.Parameter(torch.zeros(num_circuits, 1, r_out))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def l1_footprint_bytes(self, bytes_per_param: float = 2.0) -> int:
        """Working L1 SRAM footprint in bytes (default `2.0` bytes/param for FP16/BF16; `0.2` for `.tritq`)."""
        return int(math.ceil(self.num_parameters() * bytes_per_param))

    def forward(self, patches: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Evaluates the shared microcolumn bank on `patches` `(..., K, r_in)` and combines
        outputs with dispatch `weights` `(..., K, M)` -> returns `(..., K, r_out)`.
        """
        lead = patches.shape[:-2]
        k_zones = patches.shape[-2]
        n_sites = int(math.prod(lead)) * k_zones

        u_flat = patches.reshape(1, n_sites, self.r_in).expand(self.num_circuits, n_sites, self.r_in)
        gate = F.silu(torch.bmm(u_flat, self.W_g) + self.b_g) * (torch.bmm(u_flat, self.W_u) + self.b_u)
        out = torch.bmm(gate, self.W_d) + self.b_d  # (M, n_sites, r_out)
        out_shaped = out.reshape(self.num_circuits, *lead, k_zones, self.r_out).movedim(0, -2)
        return torch.einsum("...km,...kmr->...kr", weights, out_shaped)


class SharedPolymorphicAttentionBank(nn.Module):
    """
    Global shared bank of `M_a` causal multi-head attention circuits reused across layers
    when `sharing_mode='attn_and_ffn'`. Uses content-only QKV synthesis prior to causal SDPA
    to maintain exact `1x` quadratic attention FLOPs.
    """

    def __init__(self, d_model: int, num_heads: int = 4, d_head: int = 8, num_modes: int = 2):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_head
        self.num_modes = num_modes
        self.inner = num_heads * d_head

        self.dw_conv = CausalDWConv1D(d_model, kernel_size=4)
        self.Wqkv = nn.Parameter(torch.randn(num_modes, d_model, 3 * self.inner) / math.sqrt(d_model))
        self.Wo = nn.Parameter(torch.randn(num_modes, self.inner, d_model) / math.sqrt(self.inner) * 0.65)
        self.router = nn.Linear(d_model, num_modes)

    def forward(self, x_norm: torch.Tensor, tau: float = 0.70) -> torch.Tensor:
        b, t, d = x_norm.shape
        u = self.dw_conv(x_norm)
        u_m = u.reshape(1, b * t, d).expand(self.num_modes, b * t, d)
        qkv_all = torch.bmm(u_m, self.Wqkv).view(self.num_modes, b, t, 3 * self.inner).permute(1, 2, 0, 3)

        alpha = F.softmax(self.router(x_norm) / max(tau, 0.20), dim=-1)  # (B, T, M_a)
        qkv = torch.einsum("btm,btmc->btc", alpha, qkv_all).view(b, t, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        ao = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)

        ao_flat = ao.transpose(1, 2).reshape(1, b * t, self.inner).expand(self.num_modes, b * t, self.inner)
        yo_all = torch.bmm(ao_flat, self.Wo).view(self.num_modes, b, t, d).permute(1, 2, 0, 3)
        return torch.einsum("btm,btmd->btd", alpha, yo_all)
