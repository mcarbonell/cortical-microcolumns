"""
2D Toroidal Cortical Sheet Geometry
===================================
Maps flat hidden vectors `x in R^D` onto a periodic (toroidal) 2D cortical sheet `H_c x W_c`,
extracting overlapping `(tile_h + 2*halo) x (tile_w + 2*halo)` receptive fields and
reassembling `tile_h x tile_w` microcolumn outputs with bit-exact spatial alignment.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def factor_cortical_grid(
    d_model: int,
    tile_h: int = 4,
    tile_w: int = 4,
) -> Tuple[int, int]:
    """
    Finds `(H_c, W_c)` with `H_c * W_c == d_model`, `H_c % tile_h == 0`, `W_c % tile_w == 0`,
    and aspect ratio closest to 1.0.
    """
    if d_model <= 0 or d_model % (tile_h * tile_w) != 0:
        raise ValueError(
            f"d_model ({d_model}) must be a positive multiple of tile_h * tile_w ({tile_h * tile_w})."
        )
    blocks = d_model // (tile_h * tile_w)
    best_pair: Optional[Tuple[int, int]] = None
    best_ratio = float("inf")
    for qh in range(1, int(math.isqrt(blocks)) + 1):
        if blocks % qh == 0:
            qw = blocks // qh
            for a, b in ((qh, qw), (qw, qh)):
                hc, wc = a * tile_h, b * tile_w
                ratio = max(hc / wc, wc / hc)
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_pair = (hc, wc)
    assert best_pair is not None
    return best_pair


class CorticalSheet2D(nn.Module):
    """
    Toroidal 2D cortical manifold operator for arbitrary width `D = H_c * W_c`.

    Because `(tile_h, tile_w)` and `halo` stay fixed while `(H_c, W_c)` scales,
    the receptive-field size `r_in` and output size `r_out` of every microcolumn
    remain strictly `O(1)` (L1-cache invariant) at any model width `D`.
    """

    def __init__(
        self,
        d_model: int,
        grid_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Tuple[int, int] = (4, 4),
        halo: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.tile_h, self.tile_w = tile_shape
        self.halo = halo
        if halo < 0:
            raise ValueError(f"halo must be >= 0, got {halo}")

        if grid_shape is None:
            self.hc, self.wc = factor_cortical_grid(d_model, self.tile_h, self.tile_w)
        else:
            self.hc, self.wc = grid_shape

        if self.hc * self.wc != d_model:
            raise ValueError(f"grid_shape {(self.hc, self.wc)} does not multiply to d_model={d_model}")
        if self.hc % self.tile_h != 0 or self.wc % self.tile_w != 0:
            raise ValueError(
                f"grid_shape {(self.hc, self.wc)} must be divisible by tile_shape {tile_shape}"
            )

        self.qh = self.hc // self.tile_h
        self.qw = self.wc // self.tile_w
        self.num_zones = self.qh * self.qw

        self.patch_h = self.tile_h + 2 * self.halo
        self.patch_w = self.tile_w + 2 * self.halo
        self.r_in = self.patch_h * self.patch_w
        self.r_out = self.tile_h * self.tile_w

    def extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts `K = num_zones` overlapping toroidal 2D patches from `x` of shape `(..., D)`,
        returning `(..., K, r_in)`.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {x.shape[-1]}")
        lead = x.shape[:-1]
        n = int(math.prod(lead))
        sheet = x.reshape(n, 1, self.hc, self.wc)
        if self.halo > 0:
            padded = F.pad(sheet, (self.halo, self.halo, self.halo, self.halo), mode="circular")
        else:
            padded = sheet
        patches = F.unfold(
            padded,
            kernel_size=(self.patch_h, self.patch_w),
            stride=(self.tile_h, self.tile_w),
        )
        return patches.transpose(1, 2).reshape(*lead, self.num_zones, self.r_in)

    def assemble_tiles(self, tiles: torch.Tensor) -> torch.Tensor:
        """
        Reassembles microcolumn outputs `(..., K, r_out)` back onto the flat cortical vector `(..., D)`.
        """
        if tiles.shape[-2:] != (self.num_zones, self.r_out):
            raise ValueError(
                f"Expected trailing shape {(self.num_zones, self.r_out)}, got {tiles.shape[-2:]}"
            )
        lead = tiles.shape[:-2]
        grid = tiles.reshape(*lead, self.qh, self.qw, self.tile_h, self.tile_w)
        return grid.transpose(-3, -2).reshape(*lead, self.d_model)

    def verify_bit_exact(self) -> bool:
        """Asserts that slicing the center `tile_h x tile_w` of each patch reconstructs `x` with 0 error."""
        ref = torch.arange(self.d_model, dtype=torch.float32).view(1, 1, self.d_model)
        patches = self.extract_patches(ref).view(1, 1, self.num_zones, self.patch_h, self.patch_w)
        h0, h1 = self.halo, self.halo + self.tile_h
        w0, w1 = self.halo, self.halo + self.tile_w
        centers = patches[:, :, :, h0:h1, w0:w1].reshape(1, 1, self.num_zones, self.r_out)
        recon = self.assemble_tiles(centers)
        if not torch.equal(ref, recon):
            raise AssertionError("CorticalSheet2D center-alignment check failed!")
        return True
