"""
Native C11 Silicon Benchmark: L1-Resident O(1) Microcolumns vs O(D^2) ALBERT & O(L*D^2) Dense
=============================================================================================
Measures real batch=1 autoregressive FFN latency (microseconds/token) across increasing
model widths `D in {128, 256, 512, 1024, 2048}` (`L = 12` layers).

Shows how the `O(1)` microcolumn bank (`46.3 KB` in FP32, `23.2 KB` in FP16) stays pinned inside
CPU L1/L2 SRAM across all widths `D`, whereas `ALBERT O(D^2)` and `Standard Dense O(L*D^2)`
spill out into L3/DRAM as `D` grows.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "kernel"))

import build_kernel  # noqa: E402

from cmct import CorticalMicrocolumnBank, L1MicrocolumnKernel  # noqa: E402


def main():
    lib_path = build_kernel.build()
    kernel = L1MicrocolumnKernel(lib_path=lib_path)

    num_layers = 12
    m_circuits = 4
    r_in, h_col, r_out = 36, 32, 16
    bank = CorticalMicrocolumnBank(num_circuits=m_circuits, r_in=r_in, h_col=h_col, r_out=r_out)
    bank_kb_f32 = bank.l1_footprint_bytes(4.0) / 1024.0
    bank_kb_f16 = bank.l1_footprint_bytes(2.0) / 1024.0

    print("\n=========================================================================================================")
    print(f" C11 SILICON BENCHMARK (batch=1, L={num_layers} layers) | Microcolumn Bank: {bank_kb_f32:.1f} KB FP32 ({bank_kb_f16:.1f} KB FP16)")
    print("=========================================================================================================")
    print(
        f"  {'Width D':>7s} | {'Zones K':>7s} | {'CMCT Top-1 (us)':>15s} | "
        f"{'ALBERT Mem':>10s} | {'ALBERT (us)':>11s} | {'Dense Mem':>10s} | {'Dense (us)':>11s} | {'Speedup vs Dense':>16s}"
    )
    print("  " + "-" * 101)

    for d_model in [128, 256, 512, 1024, 2048]:
        k_zones = d_model // r_out
        d_ff = 4 * d_model
        iters = 300 if d_model <= 512 else (80 if d_model == 1024 else 20)

        # Top-1 STE active microcolumn (m_circuits=1 evaluated per zone from the 4-circuit L1 bank)
        us_cmct = kernel.bench_l1_microcolumns_us(
            num_layers=num_layers,
            k_zones=k_zones,
            m_circuits=1,
            r_in=r_in,
            h_col=h_col,
            r_out=r_out,
            iters=iters,
        )
        us_albert = kernel.bench_dram_dense_swiglu_us(
            num_layers=num_layers, d_model=d_model, d_ff=d_ff, tied_albert=True, iters=iters
        )
        us_dense = kernel.bench_dram_dense_swiglu_us(
            num_layers=num_layers, d_model=d_model, d_ff=d_ff, tied_albert=False, iters=iters
        )

        albert_mb = (3.0 * d_model * d_ff * 4.0) / (1024.0 * 1024.0)
        dense_mb = num_layers * albert_mb
        speedup = us_dense / max(us_cmct, 1e-6)

        print(
            f"  {d_model:>7d} | {k_zones:>7d} | {us_cmct:>12.1f} us | "
            f"{albert_mb:>7.2f} MB | {us_albert:>8.1f} us | {dense_mb:>7.2f} MB | {us_dense:>8.1f} us | {speedup:>14.1f}x"
        )


if __name__ == "__main__":
    main()
