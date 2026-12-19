"""
Anchor Paper Benchmark: Fixed-L1 FFN Budget Scaling (`CorticalCol O(1)` vs `ALBERT O(D^2)`)
===========================================================================================
Sweeps model width `D in {64, 128, 256, 512}` while constraining the FFN nonlinear parameter
budget strictly to the L1-resident microcolumn bank (`~23 KB` FP16 = `11,584` FFN params).

As `D` grows:
  - `CorticalCol` (`ffn_only`) keeps rich `36 -> 32 -> 16` microcolumns (`h_col = 32`) and applies
    them `K = D / 16` times per layer (`4x -> 8x -> 16x -> 32x` per layer!).
  - `ALBERT-FFN` (1 shared `D -> d_ff -> D` SwiGLU across layers with the same `11,584` FFN params)
    suffers catastrophic rank starvation (`d_ff = 11584 // (3 * D)` -> `d_ff = 60` at `D=64`,
    `30` at `D=128`, `15` at `D=256`, and only `7` neurons at `D=512`!).
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cmct import CorticalMicrocolumnTransformer, StandardTransformerBaseline  # noqa: E402


def inspect_l1_scaling_curve(widths=(64, 128, 256, 512, 1024), num_layers: int = 6):
    print("=================================================================================================")
    print(f" FIXED-L1 FFN BUDGET SCALING TABLE (L={num_layers} layers, FFN Bank <= 23.2 KB FP16)")
    print("=================================================================================================")
    print(
        f"  {'Width D':>7s} | {'Cortex Grid':>11s} | {'CMCT FFN KB':>11s} | {'CMCT Reuses':>11s} | "
        f"{'ALBERT d_ff (same L1)':>21s} | {'Full ALBERT FFN MB':>18s}"
    )
    print("  " + "-" * 93)

    for d in widths:
        cmct_m = CorticalMicrocolumnTransformer(
            vocab_size=256, d_model=d, num_layers=num_layers, num_microcolumns=4, h_col=32, sharing_mode="ffn_only"
        )
        info = cmct_m.parameter_summary()
        ffn_params = info["ffn_bank_params"]
        l1_kb = info["ffn_l1_fp16_bytes"] / 1024.0
        grid_str = f"{cmct_m.sheet.hc}x{cmct_m.sheet.wc}"

        # Equivalent ALBERT d_ff if constrained to the exact same L1 FFN parameter budget
        albert_l1_dff = max(1, ffn_params // (3 * d))
        # Unconstrained ALBERT (d_ff = 4*D) FP16 footprint in MB
        full_albert_mb = (3 * d * (4 * d) * 2.0) / (1024.0 * 1024.0)

        print(
            f"  {d:>7d} | {grid_str:>11s} | {l1_kb:>8.2f} KB | {info['reuses_per_token']:>9d}x | "
            f"{'d_ff = ' + str(albert_l1_dff):>21s} | {full_albert_mb:>15.2f} MB"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=6)
    args = parser.parse_args()
    torch.manual_seed(42)
    _ = StandardTransformerBaseline(256, d_model=64, num_layers=2, tied_layers=True)
    inspect_l1_scaling_curve(num_layers=args.layers)
