"""
Cortical Topographic Regularization ("Smooth Cortex, Sharp Microcolumn")
========================================================================
Applies scale-invariant 2D Riemannian Rayleigh smoothing exclusively along the
cortical coordinate axes (`H_c x W_c` and `patch_h x patch_w`), leaving the `h_col`
internal logic neurons of each shared microcolumn orthogonal and unconstrained.
Integrates cleanly with `dirichlet-regularization` (`dreg`) schedulers.
"""

from typing import List, Tuple

import torch
import torch.nn as nn


def toroidal_rayleigh_2d(sheet: torch.Tensor, detach_norm: bool = False) -> torch.Tensor:
    """
    Scale-invariant 2D Rayleigh quotient on a periodic (toroidal) cortical lattice `(..., H, W, C)`.
    Satisfies `<S, grad R(S)> = 0` when `detach_norm=False` (tangential diffusion on Frobenius sphere).
    """
    dh = sheet - torch.roll(sheet, shifts=1, dims=-3)
    dw = sheet - torch.roll(sheet, shifts=1, dims=-2)
    sum_sq = dh.pow(2).sum(dim=(-3, -2, -1)) + dw.pow(2).sum(dim=(-3, -2, -1))
    frob_sq = sheet.pow(2).sum(dim=(-3, -2, -1))
    if detach_norm:
        frob_sq = frob_sq.detach()
    return (sum_sq / (2.0 * frob_sq + 1e-8)).mean()


def neumann_patch_rayleigh_2d(sheet: torch.Tensor, detach_norm: bool = False) -> torch.Tensor:
    """
    Scale-invariant 2D Neumann Rayleigh quotient across local patch axes `(..., H_p, W_p, C)`,
    leaving the trailing internal neuron channel axis `C = h_col` completely unsmoothed.
    """
    dh = sheet[..., 1:, :, :] - sheet[..., :-1, :, :]
    dw = sheet[..., :, 1:, :] - sheet[..., :, :-1, :]
    sum_sq = dh.pow(2).sum(dim=(-3, -2, -1)) + dw.pow(2).sum(dim=(-3, -2, -1))
    frob_sq = sheet.pow(2).sum(dim=(-3, -2, -1))
    if detach_norm:
        frob_sq = frob_sq.detach()
    return (sum_sq / (2.0 * frob_sq + 1e-8)).mean()


class CorticalRayleighLoss(nn.Module):
    """
    Parameter-weighted cortical surface-tension loss compatible with `dreg` cooldown schedules.
    """

    def __init__(self, weight_decay: float = 0.15, detach_norm: bool = False):
        super().__init__()
        self.weight_decay = float(weight_decay)
        self.detach_norm = detach_norm

    def forward(self, model: nn.Module) -> torch.Tensor:
        if self.weight_decay <= 0.0:
            return torch.zeros((), device=next(model.parameters()).device)

        terms: List[Tuple[torch.Tensor, int]] = []
        if hasattr(model, "cortical_topographic_sheets"):
            for sheet_tensor, is_toroidal in model.cortical_topographic_sheets():
                if is_toroidal:
                    val = toroidal_rayleigh_2d(sheet_tensor, detach_norm=self.detach_norm)
                else:
                    val = neumann_patch_rayleigh_2d(sheet_tensor, detach_norm=self.detach_norm)
                terms.append((val, sheet_tensor.numel()))

        if not terms:
            return torch.zeros((), device=next(model.parameters()).device)

        total_numel = float(sum(n for _, n in terms))
        agg = sum(val * (n / total_numel) for val, n in terms)
        return self.weight_decay * agg


class CorticalCooldownScheduler:
    """
    Two-stage or half-cosine surface-tension scheduler (`lambda_0 -> min_weight_decay`),
    matching `dreg.StepCooldownScheduler` so `CorticalRayleighLoss` works identically
    with or without importing `dreg` directly.
    """

    def __init__(
        self,
        loss_fn: CorticalRayleighLoss,
        total_steps: int,
        cooldown_ratio: float = 0.20,
        min_weight_decay: float = 0.0,
    ):
        self.loss_fn = loss_fn
        self.initial_weight_decay = float(loss_fn.weight_decay)
        self.total_steps = max(int(total_steps), 1)
        self.cooldown_ratio = float(cooldown_ratio)
        self.min_weight_decay = float(min_weight_decay)
        self.current_step = 0

    def step(self) -> float:
        cutoff = int((1.0 - self.cooldown_ratio) * self.total_steps)
        wd = self.initial_weight_decay if self.current_step < cutoff else self.min_weight_decay
        self.loss_fn.weight_decay = wd
        self.current_step += 1
        return wd
