<div align="center">

# Cortical Microcolumn Transformers (`cmct`)
### L1-Resident $\mathcal{O}(1)$ Functional Convolutions over 2D Topographic Hidden Manifolds

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Overview

Standard neural networks only share a fixed 1D scalar activation ($\sigma : \mathbb{R} \to \mathbb{R}$, 0 parameters) across units, forcing gradient descent to redundantly re-learn composite nonlinear circuits across layers and subspaces. Monolithic depth-tied models (`ALBERT`) share weights vertically, but their layer matrices still scale as $\mathcal{O}(D^2)$ — spilling out of CPU L1/L2 cache at realistic model widths (`D >= 512`).

**Cortical Microcolumn Transformers (`cmct`)** generalize spatial convolution to **learned multivariate nonlinear circuits** inside arbitrary Transformers by uniting two principles:

1. **Toroidal 2D Cortical Manifolds (powered by [`dirichlet-regularization`](https://github.com/mcarbonell/dirichlet-regularization)):** The residual stream $h \in \mathbb{R}^D$ is embedded onto a periodic 2D sheet $H_c \times W_c$. Scale-invariant Riemannian Rayleigh smoothing aligns cortical coordinates across zones (*"Smooth Cortex, Sharp Microcolumn"* — smoothing interface axes while keeping the internal $h_{\text{col}}$ logic neurons orthogonal).
2. **L1-Resident $\mathcal{O}(1)$ Microcolumn Bank:** Instead of $\mathcal{O}(L D^2)$ dense FFNs, a single global bank of $M$ nonlinear 2D microcolumns (e.g., $6 \times 6 \to 4 \times 4$ SwiGLU circuits occupying `< 48 KB` in FP16 or `< 3 KB` in `.tritq`) slides across the 2D cortical sheet at every layer via **position-invariant content routing** (`L * (D / 16)` reuses per token from L1 cache).

---

## Four Architectural Laws

Empirical ablations establish four design conditions required for functional circuit reuse:

1. **Topographic Coherence vs. "Tower of Babel":** Without a shared cortical coordinate frame, gradients accumulated across $L \times K$ call-sites destructively cancel in rotated bases.
2. **Collision-Free Argument Slots:** Multivariate circuits require concatenated spatial neighborhoods (overlapping 2D patches or binary `[slot_1 || slot_2]` registers) rather than additive subspace superposition.
3. **Position-Invariant Content Routing:** Neither the circuit bank nor the polymorphic dispatcher $\alpha(u)$ may depend on `(layer l, zone k)` indices — preserving vertical and horizontal equivariance for multi-hop reuse.
4. **Smooth Cortex, Sharp Microcolumn:** Rayleigh surface tension (`StepCooldownScheduler`, $\lambda \to 0$) must regularize cortical input/output coordinates while leaving internal microcolumn hidden units unconstrained.

---

## Quick Start

```bash
pip install -e ".[dev]"
python kernel/build_kernel.py
pytest
```

### Both Sharing Scopes (`ffn_only` and `attn_and_ffn`)

```python
import torch
from cmct import (
    CorticalCooldownScheduler,
    CorticalMicrocolumnTransformer,
    CorticalRayleighLoss,
)

# sharing_mode="ffn_only"     -> Per-layer causal MHA + shared O(1) L1 2D Microcolumn FFN
# sharing_mode="attn_and_ffn" -> Both Attention & 2D Microcolumn FFN shared across width and depth
model = CorticalMicrocolumnTransformer(
    vocab_size=4096,
    d_model=512,              # 16 x 32 toroidal cortical sheet (K = 32 tiles of 4x4)
    num_layers=6,             # 6 * 32 = 192 microcolumn invocations per token!
    num_microcolumns=4,
    h_col=32,
    sharing_mode="ffn_only",
    dispatch_mode="top1_ste", # or "soft" / "balanced"
)

print(model.parameter_summary())
# -> ffn_l1_fp16_bytes = 23,168 bytes (22.6 KB pinned in L1D cache even at D=512 or D=2048!)

topo_loss = CorticalRayleighLoss(weight_decay=0.15)
topo_sched = CorticalCooldownScheduler(topo_loss, total_steps=5000, cooldown_ratio=0.20)

tokens = torch.randint(0, 4096, (8, 64))
logits = model(tokens)
```

---

## Repository Structure

```text
cortical-microcolumns/
├── cmct/                             # Core PyTorch package
│   ├── sheet.py                      # Bit-exact 2D toroidal cortical unfold & tile assembly (any D)
│   ├── microcolumn.py                # O(1) CorticalMicrocolumnBank & SharedPolymorphicAttentionBank
│   ├── routing.py                    # Position-invariant local & ALU content routers (soft / Top-1 STE)
│   ├── topology.py                   # Cortical Toroidal 2D Rayleigh loss & cooldown scheduler
│   ├── model.py                      # CorticalMicrocolumnTransformer (ffn_only & attn_and_ffn) + baselines
│   └── kernel_bridge.py              # ctypes interface to native C11 L1-resident micro-kernel
├── kernel/                           # Native C11 silicon verification
│   ├── cortical_l1_kernel.c          # C11 AVX2/FMA L1-resident microcolumn engine vs DRAM SwiGLU GEMV
│   └── build_kernel.py               # Cross-platform compiler (gcc / clang / cl)
├── examples/                         # Fast local CPU ablations & silicon benchmarks
│   ├── ablation_sharing_modes.py     # Compares ffn_only vs attn_and_ffn vs ALBERT vs Unshared-2D
│   └── benchmark_l1_silicon.py       # Measures real L1-cache tok/s speedup across D = 128..2048
├── benchmarks/                       # Scaling experiments
│   └── scaling_width_vs_albert.py    # Fixed-L1 budget scaling curve: CorticalCol O(1) vs ALBERT O(D^2)
└── tests/                            # Automated pytest suite (geometry, equivariance, Rayleigh, C11 parity)
```

---

## License

MIT License — Copyright (c) 2026 Mario Raúl Carbonell Martínez.
