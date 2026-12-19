import os
import sys

import torch
import torch.nn.functional as F

from cmct import CorticalMicrocolumnBank, L1MicrocolumnKernel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kernel"))
import build_kernel  # noqa: E402


def test_c11_kernel_float32_parity_soft_and_top1():
    lib_path = build_kernel.build()
    kernel = L1MicrocolumnKernel(lib_path=lib_path)

    torch.manual_seed(2026)
    bank = CorticalMicrocolumnBank(num_circuits=4, r_in=36, h_col=32, r_out=16)
    patches = torch.randn(8, 36)

    # 1. Soft dense LERP dispatch parity
    soft_w = F.softmax(torch.randn(8, 4), dim=-1)
    ref_soft = bank(patches, soft_w)
    c_soft = kernel.eval_bank(bank, patches, soft_w)
    assert torch.allclose(ref_soft, c_soft, atol=1e-5, rtol=1e-5)

    # 2. Sparse Top-1 STE dispatch parity (zero-skip path in C11)
    idx = torch.randint(0, 4, (8,))
    top1_w = F.one_hot(idx, num_classes=4).float()
    ref_top1 = bank(patches, top1_w)
    c_top1 = kernel.eval_bank(bank, patches, top1_w)
    assert torch.allclose(ref_top1, c_top1, atol=1e-5, rtol=1e-5)

    # 3. Verify silicon benchmark entrypoints return positive microsecond timings
    us_l1 = kernel.bench_l1_microcolumns_us(num_layers=4, k_zones=16, m_circuits=1, iters=20)
    us_dram = kernel.bench_dram_dense_swiglu_us(num_layers=4, d_model=256, d_ff=1024, tied_albert=False, iters=20)
    assert us_l1 > 0.0
    assert us_dram > 0.0
