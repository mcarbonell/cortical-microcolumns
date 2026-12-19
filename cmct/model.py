"""
Cortical Microcolumn Transformer & Reference Baselines
======================================================
Supports both `sharing_mode='ffn_only'` (standard per-layer MHA + shared L1 2D Microcolumn FFN)
and `sharing_mode='attn_and_ffn'` (shared Polymorphic Attention Bank + shared L1 2D Microcolumn FFN).
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .microcolumn import CausalDWConv1D, CorticalMicrocolumnBank, SharedPolymorphicAttentionBank
from .routing import ContentPositionInvariantRouter
from .sheet import CorticalSheet2D


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)) * self.weight


class PerLayerCausalAttention(nn.Module):
    """Standard per-layer causal multi-head attention used when `sharing_mode='ffn_only'`."""

    def __init__(self, d_model: int, num_heads: int = 4, d_head: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_head
        self.inner = num_heads * d_head
        self.dw_conv = CausalDWConv1D(d_model, kernel_size=4)
        self.qkv = nn.Linear(d_model, 3 * self.inner, bias=False)
        self.proj = nn.Linear(self.inner, d_model, bias=False)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        b, t, _ = x_norm.shape
        u = self.dw_conv(x_norm)
        qkv = self.qkv(u).view(b, t, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        ao = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        return self.proj(ao.transpose(1, 2).reshape(b, t, self.inner))


class CorticalMicrocolumnTransformer(nn.Module):
    """
    Autoregressive Transformer replacing `O(L * D^2)` layer-specific FFNs (and optionally Attention)
    with an `O(1)` L1-resident bank of 2D cortical microcolumns reused `L * K` times per token.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_layers: int = 6,
        max_seq_len: int = 128,
        grid_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Tuple[int, int] = (4, 4),
        halo: int = 1,
        num_microcolumns: int = 4,
        h_col: int = 32,
        sharing_mode: str = "attn_and_ffn",
        num_heads: int = 4,
        d_head: int = 8,
        num_attn_modes: int = 2,
        router_scope: str = "alu",
        dispatch_mode: str = "soft",
        tie_embeddings: bool = True,
    ):
        super().__init__()
        if sharing_mode not in {"ffn_only", "attn_and_ffn"}:
            raise ValueError(f"Unknown sharing_mode '{sharing_mode}'. Expected 'ffn_only' or 'attn_and_ffn'.")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.sharing_mode = sharing_mode
        self.tie_embeddings = tie_embeddings
        self.tau = 0.70

        self.sheet = CorticalSheet2D(
            d_model=d_model,
            grid_shape=grid_shape,
            tile_shape=tile_shape,
            halo=halo,
        )
        self.sheet.verify_bit_exact()

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.04)

        if sharing_mode == "attn_and_ffn":
            self.shared_attn = SharedPolymorphicAttentionBank(
                d_model=d_model,
                num_heads=num_heads,
                d_head=d_head,
                num_modes=num_attn_modes,
            )
            self.layer_attns = None
        else:
            self.shared_attn = None
            self.layer_attns = nn.ModuleList(
                [PerLayerCausalAttention(d_model, num_heads=num_heads, d_head=d_head) for _ in range(num_layers)]
            )

        self.microcolumn_bank = CorticalMicrocolumnBank(
            num_circuits=num_microcolumns,
            r_in=self.sheet.r_in,
            h_col=h_col,
            r_out=self.sheet.r_out,
        )
        self.router = ContentPositionInvariantRouter(
            r_in=self.sheet.r_in,
            num_circuits=num_microcolumns,
            d_model=d_model,
            scope=router_scope,
            dispatch_mode=dispatch_mode,
        )

        self.norm_a = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.norm_f = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = None if tie_embeddings else nn.Linear(d_model, vocab_size, bias=False)
        self.last_aux_loss = torch.tensor(0.0)

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb = self.tok_emb.weight.numel() + self.pos_emb.numel() + self.final_norm.weight.numel()
        if self.lm_head is not None:
            emb += self.lm_head.weight.numel()
        ffn_bank = self.microcolumn_bank.num_parameters()
        return {
            "total_params": total,
            "core_params": total - emb,
            "ffn_bank_params": ffn_bank,
            "ffn_l1_fp16_bytes": self.microcolumn_bank.l1_footprint_bytes(2.0),
            "reuses_per_token": self.num_layers * self.sheet.num_zones,
        }

    def cortical_topographic_sheets(self) -> List[Tuple[torch.Tensor, bool]]:
        """
        Exposes `(sheet_tensor, is_toroidal)` pairs for `CorticalRayleighLoss`,
        smoothing cortical interface coordinates while leaving `h_col` free.
        """
        hc, wc = self.sheet.hc, self.sheet.wc
        ph, pw = self.sheet.patch_h, self.sheet.patch_w
        th, tw = self.sheet.tile_h, self.sheet.tile_w
        mf = self.microcolumn_bank.num_circuits

        sheets: List[Tuple[torch.Tensor, bool]] = []
        if self.shared_attn is not None:
            ma = self.shared_attn.num_modes
            sheets.append((self.shared_attn.Wqkv.view(ma, hc, wc, -1), True))
            sheets.append((self.shared_attn.Wo.permute(0, 2, 1).contiguous().view(ma, hc, wc, -1), True))
        elif self.layer_attns is not None:
            for attn in self.layer_attns:
                sheets.append((attn.qkv.weight.t().contiguous().view(hc, wc, -1), True))
                sheets.append((attn.proj.weight.view(hc, wc, -1), True))

        sheets.append((self.microcolumn_bank.W_g.view(mf, ph, pw, -1), False))
        sheets.append((self.microcolumn_bank.W_u.view(mf, ph, pw, -1), False))
        sheets.append((self.microcolumn_bank.W_d.permute(0, 2, 1).contiguous().view(mf, th, tw, -1), False))
        return sheets

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        return_maps: bool = False,
    ):
        _, t = tokens.shape
        h = self.tok_emb(tokens) + self.pos_emb[:, :t, :]
        maps = []
        aux_list = []

        for l_idx in range(self.num_layers):
            xa = self.norm_a[l_idx](h)
            if self.shared_attn is not None:
                h = h + self.shared_attn(xa, tau=self.tau)
            else:
                assert self.layer_attns is not None
                h = h + self.layer_attns[l_idx](xa)

            xf = self.norm_f[l_idx](h)
            patches = self.sheet.extract_patches(xf)  # (B, T, K, r_in)
            weights, aux = self.router(patches, token_state=xf, tau=self.tau)
            aux_list.append(aux)
            if return_maps:
                maps.append(weights.detach())

            tiles = self.microcolumn_bank(patches, weights)  # (B, T, K, r_out)
            h = h + self.sheet.assemble_tiles(tiles)

        self.last_aux_loss = sum(aux_list) / max(len(aux_list), 1)
        return (h, maps) if return_maps else h

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(tokens)
        hn = self.final_norm(h)
        if self.tie_embeddings:
            return F.linear(hn, self.tok_emb.weight)
        assert self.lm_head is not None
        return self.lm_head(hn)


class _StandardBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_head: int, d_ff: int):
        super().__init__()
        self.attn = PerLayerCausalAttention(d_model, num_heads=num_heads, d_head=d_head)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.w_g = nn.Linear(d_model, d_ff)
        self.w_u = nn.Linear(d_model, d_ff)
        self.w_d = nn.Linear(d_ff, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.norm1(h))
        y = self.norm2(h)
        return h + self.w_d(F.silu(self.w_g(y)) * self.w_u(y))


class StandardTransformerBaseline(nn.Module):
    """
    Reference Pre-LN SwiGLU Transformer supporting both untied (`GPT-Iso` / `GPT-Big`)
    and depth-tied (`tied_layers=True`, clean `ALBERT`) baselines.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_layers: int = 6,
        max_seq_len: int = 128,
        num_heads: int = 4,
        d_head: int = 16,
        d_ff: int = 256,
        tied_layers: bool = False,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.tied_layers = tied_layers
        self.tie_embeddings = tie_embeddings

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.04)
        if tied_layers:
            self.shared_block = _StandardBlock(d_model, num_heads, d_head, d_ff)
            self.blocks = None
        else:
            self.shared_block = None
            self.blocks = nn.ModuleList([_StandardBlock(d_model, num_heads, d_head, d_ff) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = None if tie_embeddings else nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, t = tokens.shape
        h = self.tok_emb(tokens) + self.pos_emb[:, :t, :]
        if self.tied_layers:
            assert self.shared_block is not None
            for _ in range(self.num_layers):
                h = self.shared_block(h)
        else:
            assert self.blocks is not None
            for blk in self.blocks:
                h = blk(h)
        hn = self.final_norm(h)
        if self.tie_embeddings:
            return F.linear(hn, self.tok_emb.weight)
        assert self.lm_head is not None
        return self.lm_head(hn)


class Unshared2DCorticalBaseline(nn.Module):
    """
    2D Falsification Control: Identical toroidal 2D sheet and `(patch_h x patch_w) -> (tile_h x tile_w)`
    windows across `num_layers`, but every `(layer, zone)` site owns private unshared weights.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_layers: int = 6,
        max_seq_len: int = 128,
        grid_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Tuple[int, int] = (4, 4),
        halo: int = 1,
        num_heads: int = 4,
        d_head: int = 4,
        h_private: int = 4,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.tie_embeddings = tie_embeddings
        self.sheet = CorticalSheet2D(d_model, grid_shape=grid_shape, tile_shape=tile_shape, halo=halo)
        k_zones = self.sheet.num_zones
        r_in, r_out = self.sheet.r_in, self.sheet.r_out

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.04)
        self.norm1 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.attns = nn.ModuleList([PerLayerCausalAttention(d_model, num_heads, d_head) for _ in range(num_layers)])
        self.norm2 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])

        self.Wg = nn.ParameterList(
            [nn.Parameter(torch.randn(k_zones, r_in, h_private) / (r_in ** 0.5)) for _ in range(num_layers)]
        )
        self.Wu = nn.ParameterList(
            [nn.Parameter(torch.randn(k_zones, r_in, h_private) / (r_in ** 0.5)) for _ in range(num_layers)]
        )
        self.Wd = nn.ParameterList(
            [nn.Parameter(torch.randn(k_zones, h_private, r_out) / (h_private ** 0.5) * 0.65) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = None if tie_embeddings else nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, t = tokens.shape
        h = self.tok_emb(tokens) + self.pos_emb[:, :t, :]
        for l_idx in range(self.num_layers):
            h = h + self.attns[l_idx](self.norm1[l_idx](h))
            patches = self.sheet.extract_patches(self.norm2[l_idx](h))
            gate = F.silu(torch.einsum("btkr,krh->btkh", patches, self.Wg[l_idx])) * torch.einsum(
                "btkr,krh->btkh", patches, self.Wu[l_idx]
            )
            tiles = torch.einsum("btkh,khr->btkr", gate, self.Wd[l_idx])
            h = h + self.sheet.assemble_tiles(tiles)

        hn = self.final_norm(h)
        if self.tie_embeddings:
            return F.linear(hn, self.tok_emb.weight)
        assert self.lm_head is not None
        return self.lm_head(hn)
