"""
Cortical Microcolumn Transformers (`cmct`)
==========================================
L1-resident `O(1)` functional convolutions over 2D topographic hidden manifolds.
"""

from .kernel_bridge import L1MicrocolumnKernel
from .microcolumn import CausalDWConv1D, CorticalMicrocolumnBank, SharedPolymorphicAttentionBank
from .model import (
    CorticalMicrocolumnTransformer,
    PerLayerCausalAttention,
    RMSNorm,
    StandardTransformerBaseline,
    Unshared2DCorticalBaseline,
)
from .routing import ContentPositionInvariantRouter
from .sheet import CorticalSheet2D, factor_cortical_grid
from .topology import (
    CorticalCooldownScheduler,
    CorticalRayleighLoss,
    neumann_patch_rayleigh_2d,
    toroidal_rayleigh_2d,
)

__version__ = "0.1.0"

__all__ = [
    "CausalDWConv1D",
    "ContentPositionInvariantRouter",
    "CorticalCooldownScheduler",
    "CorticalMicrocolumnBank",
    "CorticalMicrocolumnTransformer",
    "CorticalRayleighLoss",
    "CorticalSheet2D",
    "L1MicrocolumnKernel",
    "PerLayerCausalAttention",
    "RMSNorm",
    "SharedPolymorphicAttentionBank",
    "StandardTransformerBaseline",
    "Unshared2DCorticalBaseline",
    "factor_cortical_grid",
    "neumann_patch_rayleigh_2d",
    "toroidal_rayleigh_2d",
]
