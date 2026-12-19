import pytest
import torch

from cmct import CorticalSheet2D, factor_cortical_grid


@pytest.mark.parametrize("d_model", [64, 128, 256, 512, 1024])
def test_bit_exact_center_alignment_and_o1_patch_invariance(d_model: int):
    sheet = CorticalSheet2D(d_model=d_model, tile_shape=(4, 4), halo=1)
    assert sheet.verify_bit_exact() is True
    # Receptive field and output tile stay strictly O(1) across all model widths D
    assert sheet.r_in == 36
    assert sheet.r_out == 16
    assert sheet.num_zones == d_model // 16


def test_toroidal_wrap_around_and_gradient_flow():
    sheet = CorticalSheet2D(d_model=64, grid_shape=(8, 8), tile_shape=(4, 4), halo=1)
    x = torch.randn(2, 5, 64, requires_grad=True)
    patches = sheet.extract_patches(x)
    assert patches.shape == (2, 5, 4, 36)

    # Shift by 4 along both 2D axes swaps opposite quadrants without losing any energy
    x_2d = x.detach().view(2, 5, 8, 8)
    x_shifted = torch.roll(x_2d, shifts=(4, 4), dims=(-2, -1)).reshape(2, 5, 64)
    p_orig = patches.detach()
    p_shift = sheet.extract_patches(x_shifted)
    # Quadrant 0 (0,0) after (4,4) roll equals Quadrant 3 (1,1) before roll
    assert torch.allclose(p_shift[:, :, 0, :], p_orig[:, :, 3, :])

    centers = patches.view(2, 5, 4, 6, 6)[..., 1:5, 1:5].reshape(2, 5, 4, 16)
    recon = sheet.assemble_tiles(centers)
    assert torch.allclose(recon, x)
    recon.pow(2).sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, 2.0 * x.detach())


def test_invalid_grid_raises():
    with pytest.raises(ValueError):
        factor_cortical_grid(50, tile_h=4, tile_w=4)
    with pytest.raises(ValueError):
        CorticalSheet2D(d_model=64, grid_shape=(4, 8))
