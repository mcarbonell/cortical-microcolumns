import torch

from cmct import ContentPositionInvariantRouter, CorticalMicrocolumnBank, CorticalMicrocolumnTransformer


def test_l1_footprint_invariance_across_model_widths():
    m_small = CorticalMicrocolumnTransformer(vocab_size=64, d_model=64, num_layers=4, sharing_mode="ffn_only")
    m_large = CorticalMicrocolumnTransformer(vocab_size=64, d_model=1024, num_layers=12, sharing_mode="ffn_only")

    s_small = m_small.parameter_summary()
    s_large = m_large.parameter_summary()

    # FFN Microcolumn Bank stays strictly O(1) in parameters and L1 SRAM bytes even as D grows 16x and L grows 3x
    assert s_small["ffn_bank_params"] == s_large["ffn_bank_params"]
    assert s_small["ffn_l1_fp16_bytes"] == s_large["ffn_l1_fp16_bytes"]
    assert s_small["ffn_l1_fp16_bytes"] < 32 * 1024  # Fits inside 32 KB L1D cache
    assert s_large["reuses_per_token"] == 12 * (1024 // 16)


def test_top1_ste_forward_one_hot_and_backward_gradients():
    router = ContentPositionInvariantRouter(r_in=36, num_circuits=4, d_model=64, scope="alu", dispatch_mode="top1_ste")
    patches = torch.randn(3, 8, 4, 36, requires_grad=True)
    tok_state = torch.randn(3, 8, 64, requires_grad=True)

    weights, aux_loss = router(patches, token_state=tok_state, tau=0.5)
    assert weights.shape == (3, 8, 4, 4)
    # Forward values must be exact binary {0.0, 1.0} one-hot vectors
    assert torch.all((weights == 0.0) | (weights == 1.0))
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3, 8, 4))
    assert aux_loss.item() > 0.0

    bank = CorticalMicrocolumnBank(num_circuits=4, r_in=36, h_col=16, r_out=16)
    out = bank(patches, weights)
    (out.pow(2).mean() + 0.01 * aux_loss).backward()

    # Straight-Through Estimator must deliver non-zero gradients to router parameters
    assert patches.grad is not None
    assert tok_state.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in router.parameters())


def test_local_router_zone_equivariance():
    router = ContentPositionInvariantRouter(r_in=36, num_circuits=3, scope="local", dispatch_mode="soft")
    p = torch.randn(2, 4, 36)
    p_swapped = torch.roll(p, shifts=1, dims=1)

    w1, _ = router(p)
    w2, _ = router(p_swapped)
    assert torch.allclose(torch.roll(w1, shifts=1, dims=1), w2, atol=1e-6)
