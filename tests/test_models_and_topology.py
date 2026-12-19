import pytest
import torch

from cmct import (
    CorticalCooldownScheduler,
    CorticalMicrocolumnTransformer,
    CorticalRayleighLoss,
    StandardTransformerBaseline,
    Unshared2DCorticalBaseline,
    neumann_patch_rayleigh_2d,
    toroidal_rayleigh_2d,
)


@pytest.mark.parametrize("sharing_mode", ["ffn_only", "attn_and_ffn"])
def test_transformer_modes_forward_backward_and_maps(sharing_mode: str):
    model = CorticalMicrocolumnTransformer(
        vocab_size=32,
        d_model=64,
        num_layers=3,
        max_seq_len=32,
        sharing_mode=sharing_mode,
        dispatch_mode="balanced",
    )
    tokens = torch.randint(0, 32, (2, 16))
    h, maps = model.forward_hidden(tokens, return_maps=True)
    assert h.shape == (2, 16, 64)
    assert len(maps) == 3
    assert maps[0].shape == (2, 16, 4, 4)

    logits = model(tokens)
    assert logits.shape == (2, 16, 32)

    reg = CorticalRayleighLoss(weight_decay=0.1)
    loss = logits.pow(2).mean() + reg(model) + 0.01 * model.last_aux_loss
    loss.backward()
    assert model.microcolumn_bank.W_g.grad is not None


def test_rayleigh_scale_invariance_tangential_orthogonality_and_sharp_interior():
    w = torch.randn(4, 8, 8, 16, requires_grad=True)
    r1 = toroidal_rayleigh_2d(w)
    r2 = toroidal_rayleigh_2d(w * 7.25)
    assert torch.allclose(r1, r2, atol=1e-5)

    # Tangential projection property: <W, grad_W R(W)> == 0
    r1.backward()
    assert w.grad is not None
    inner_prod = torch.sum(w.detach() * w.grad).abs().item()
    assert inner_prod < 1e-4

    # Permuting internal hidden logic channels C must NOT alter patch Rayleigh energy ("Sharp Microcolumn")
    patch_w = torch.randn(4, 6, 6, 32)
    e_orig = neumann_patch_rayleigh_2d(patch_w)
    perm_internal = torch.randperm(32)
    e_perm_internal = neumann_patch_rayleigh_2d(patch_w[..., perm_internal])
    assert torch.allclose(e_orig, e_perm_internal, atol=1e-6)


def test_cooldown_scheduler_and_baselines():
    reg = CorticalRayleighLoss(weight_decay=0.5)
    sched = CorticalCooldownScheduler(reg, total_steps=10, cooldown_ratio=0.2)
    wds = [sched.step() for _ in range(10)]
    assert wds[:8] == [0.5] * 8
    assert wds[8:] == [0.0, 0.0]

    tokens = torch.randint(0, 32, (2, 16))
    for baseline in [
        StandardTransformerBaseline(vocab_size=32, d_model=64, num_layers=2, tied_layers=False),
        StandardTransformerBaseline(vocab_size=32, d_model=64, num_layers=2, tied_layers=True),
        Unshared2DCorticalBaseline(vocab_size=32, d_model=64, num_layers=2),
    ]:
        out = baseline(tokens)
        assert out.shape == (2, 16, 32)
