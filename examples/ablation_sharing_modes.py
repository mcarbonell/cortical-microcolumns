"""
Ablation Example: `ffn_only` vs `attn_and_ffn` Sharing Scopes
=============================================================
Compares both sharing scopes of `CorticalMicrocolumnTransformer` against
`GPT-Iso`, `ALBERT`, and `Unshared-2D` on a character/token corpus.
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cmct import (  # noqa: E402
    CorticalCooldownScheduler,
    CorticalMicrocolumnTransformer,
    CorticalRayleighLoss,
    StandardTransformerBaseline,
    Unshared2DCorticalBaseline,
)


def make_synthetic_markov_corpus(n_chars: int = 200_000, vocab_size: int = 48, seed: int = 42) -> torch.Tensor:
    """Generates a structured multi-scale sequence corpus when no external `--text-file` is passed."""
    g = torch.Generator().manual_seed(seed)
    trans = F.softmax(torch.randn(vocab_size, vocab_size, generator=g) * 2.5, dim=-1)
    seq = torch.zeros(n_chars, dtype=torch.long)
    cur = 0
    for i in range(1, n_chars):
        if i % 8 == 0:
            cur = int((seq[i - 7] ^ seq[i - 3]) % vocab_size)
        else:
            cur = int(torch.multinomial(trans[cur], 1, generator=g).item())
        seq[i] = cur
    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-file", type=str, default="", help="Optional path to UTF-8 text corpus.")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=6)
    args = parser.parse_args()

    if args.text_file and os.path.exists(args.text_file):
        text = open(args.text_file, "r", encoding="utf-8").read()
        chars = sorted(list(set(text)))
        stoi = {c: i for i, c in enumerate(chars)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        vocab_size = len(chars)
    else:
        vocab_size = 48
        data = make_synthetic_markov_corpus(200_000, vocab_size=vocab_size)

    split = int(0.9 * len(data))
    tr_data, va_data = data[:split], data[split:]
    seq_len = 64

    starts = torch.arange(min(256, (len(va_data) - 1) // seq_len)) * seq_len
    offs = torch.arange(seq_len)
    xv = va_data[starts.unsqueeze(1) + offs.unsqueeze(0)]
    yv = va_data[starts.unsqueeze(1) + offs.unsqueeze(0) + 1]

    torch.manual_seed(42)
    models = {
        "CMCT (attn_and_ffn)": CorticalMicrocolumnTransformer(
            vocab_size, d_model=args.d_model, num_layers=args.layers, sharing_mode="attn_and_ffn"
        ),
        "CMCT (ffn_only)": CorticalMicrocolumnTransformer(
            vocab_size, d_model=args.d_model, num_layers=args.layers, sharing_mode="ffn_only", d_head=8
        ),
        "ALBERT-Clean": StandardTransformerBaseline(
            vocab_size, d_model=args.d_model, num_layers=args.layers, d_head=12, d_ff=56, tied_layers=True
        ),
        "Unshared-2D": Unshared2DCorticalBaseline(
            vocab_size, d_model=args.d_model, num_layers=args.layers, d_head=4, h_private=4
        ),
        "GPT-Iso": StandardTransformerBaseline(
            vocab_size, d_model=args.d_model, num_layers=args.layers, d_head=4, d_ff=16, tied_layers=False
        ),
    }

    print(f"=== Sharing Scope Ablation (D={args.d_model}, L={args.layers}, steps={args.steps}, V={vocab_size}) ===")
    for name, model in models.items():
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(1234)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=0.01)
        reg = CorticalRayleighLoss(weight_decay=0.10 if isinstance(model, CorticalMicrocolumnTransformer) else 0.0)
        sched = CorticalCooldownScheduler(reg, total_steps=args.steps, cooldown_ratio=0.20)

        model.train()
        for _ in range(args.steps):
            ix = torch.randint(0, len(tr_data) - seq_len - 1, (32,), generator=g)
            xb = tr_data[ix.unsqueeze(1) + offs.unsqueeze(0)]
            yb = tr_data[ix.unsqueeze(1) + offs.unsqueeze(0) + 1]
            opt.zero_grad(set_to_none=True)
            sched.step()
            loss = F.cross_entropy(model(xb).reshape(-1, vocab_size), yb.reshape(-1))
            if isinstance(model, CorticalMicrocolumnTransformer):
                loss = loss + reg(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(model(xv).reshape(-1, vocab_size), yv.reshape(-1)).item())
        bpc = val_loss / math.log(2.0)
        p_tot = sum(p.numel() for p in model.parameters())
        print(f"  {name:<22s} | Params: {p_tot:>7,d} | Val BPC: {bpc:.4f} | PPL: {math.exp(val_loss):6.2f} | {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
