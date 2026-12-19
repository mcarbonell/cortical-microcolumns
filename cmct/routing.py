"""
Position-Invariant Content Routers
==================================
Implements routers with strictly zero `(layer l, zone k)` index parameters,
preserving translational and depth equivariance across the cortical sheet.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContentPositionInvariantRouter(nn.Module):
    """
    Dispatches cortical patches across `num_circuits` learned operators based purely on content.

    Args:
        r_in: Receptive field dimension of each local patch.
        num_circuits: Number of shared circuits `M` in the bank.
        d_model: Full token dimension (required when `scope='alu'`).
        scope:
            - `'local'`: Routes solely from the local patch `u in R^r_in` (maximizes multi-hop depth invariance).
            - `'alu'`: Combines a 2-layer global token opcode summary `h in R^D` with a local patch hint.
        dispatch_mode:
            - `'soft'`: Dense polymorphic LERP (`softmax(logits / tau)`).
            - `'balanced'`: Soft LERP with Switch-MoE auxiliary load-balancing loss.
            - `'top1_ste'`: Hard Top-1 Straight-Through Estimator (executes 1 circuit at inference) + load balance.
    """

    def __init__(
        self,
        r_in: int,
        num_circuits: int,
        d_model: int = 0,
        scope: str = "alu",
        dispatch_mode: str = "soft",
        opcode_hidden: int = 16,
    ):
        super().__init__()
        if scope not in {"local", "alu"}:
            raise ValueError(f"Unknown router scope '{scope}'. Expected 'local' or 'alu'.")
        if dispatch_mode not in {"soft", "balanced", "top1_ste"}:
            raise ValueError(f"Unknown dispatch_mode '{dispatch_mode}'.")

        self.r_in = r_in
        self.num_circuits = num_circuits
        self.d_model = d_model
        self.scope = scope
        self.dispatch_mode = dispatch_mode

        if scope == "alu":
            if d_model <= 0:
                raise ValueError("d_model must be > 0 when scope='alu'.")
            self.opcode_net = nn.Sequential(
                nn.Linear(d_model, opcode_hidden),
                nn.SiLU(),
                nn.Linear(opcode_hidden, num_circuits),
            )
            self.patch_proj = nn.Linear(r_in, num_circuits, bias=False)
            nn.init.normal_(self.patch_proj.weight, std=0.05)
        else:
            self.patch_proj = nn.Linear(r_in, num_circuits, bias=True)

    def forward(
        self,
        patches: torch.Tensor,
        token_state: torch.Tensor | None = None,
        tau: float = 0.70,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            patches: `(..., K, r_in)` local receptive fields.
            token_state: `(..., D)` global normalized token state (used if `scope='alu'`).
            tau: Softmax temperature.

        Returns:
            weights: `(..., K, M)` dispatch weights.
            aux_loss: Scalar load-balancing auxiliary loss (`0.0` when `dispatch_mode='soft'`).
        """
        logits = self.patch_proj(patches)
        if self.scope == "alu":
            if token_state is None:
                raise ValueError("token_state is required when router scope='alu'.")
            logits = logits + self.opcode_net(token_state).unsqueeze(-2)

        probs = F.softmax(logits / max(tau, 0.10), dim=-1)
        if self.dispatch_mode == "soft":
            return probs, torch.zeros((), device=patches.device, dtype=patches.dtype)

        flat_probs = probs.reshape(-1, self.num_circuits)
        mean_prob = flat_probs.mean(dim=0)
        hard_idx = probs.argmax(dim=-1)
        hard_oh = F.one_hot(hard_idx, num_classes=self.num_circuits).to(probs.dtype)
        mean_frac = hard_oh.reshape(-1, self.num_circuits).mean(dim=0)
        aux_loss = self.num_circuits * torch.sum(mean_prob * mean_frac)

        if self.dispatch_mode == "top1_ste":
            weights = hard_oh + (probs - probs.detach())
        else:
            weights = probs
        return weights, aux_loss
