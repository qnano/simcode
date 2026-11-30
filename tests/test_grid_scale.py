"""Unit tests for DetectorNet super-resolved output grids (grid_scale > 1)."""
import torch
from simcode.detector.model import DetectorNet, build_targets
from simcode.detector.infer import window_rows


SMALL = dict(window=6, max_intensity=20000., max_bg=120., enable3D=True,
             unet_shared_features=(8, 16), unet_combiner_features=(8, 16),
             unet_combiner_output_features=16, output_head_features=4)


def test_grid_scale_1_unchanged():
    m = DetectorNet(**SMALL)
    assert m.grid_scale == 1 and m.upsample is None
    assert 'upsample' not in m.present_base_modules()
    x = torch.randn(2, 6, 16, 16)
    y = m(x)
    assert y.shape == (2, 1, 11, 16, 16)


def test_grid_scale_2_coords_loss_and_subpixel_pair():
    m = DetectorNet(**SMALL, grid_scale=2)
    assert m.grid_scale == 2 and m.upsample is not None
    assert 'upsample' in m.present_base_modules()
    x = torch.randn(2, 6, 16, 16)
    y = m(x)
    assert y.shape == (2, 1, 11, 32, 32)

    # Zero-offset coordinate centres: sub-pixels 0, 1, 2, 3 -> -0.25, +0.25, +0.75, +1.25
    zeros = torch.zeros(1, 1, 11, 8, 8)
    g = m.to_global_coords(zeros)
    expected = torch.tensor([-0.25, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25])
    assert torch.allclose(g[0, 0, 1, 0], expected)
    assert torch.allclose(g[0, 0, 2, :, 0], expected)

    # GMMLoss forward + backward with two emitters inside the same camera pixel (x=4.25 and x=3.75)
    loss_fn = m.create_loss(count_loss_weight=0.01)
    active = torch.ones(2, 2)
    xyz = torch.tensor([[[3.75, 4.0, 0.1], [4.25, 4.0, 0.1]],
                        [[7.25, 8.25, 0.2], [7.75, 8.25, 0.2]]])
    bg = torch.full((2, 2), 12.0)
    phot = torch.full((2, 2), 1000.0)
    targets = build_targets(active, xyz, bg, phot)
    loss = loss_fn(y, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in m.upsample.parameters())

    # Sub-pixel pair separation in window_rows with r0=0.35 (emitters 0.5 px apart inside pixel 4)
    out = torch.zeros(1, 1, 11, 16, 16)
    out[0, 0, 0, 8, 8] = 0.95    # sub-pixel (4.25, 4.25)? cell 8 -> (8.5)/2 - 0.5 = 3.75
    out[0, 0, 1, 8, 8] = 3.75; out[0, 0, 2, 8, 8] = 4.0; out[0, 0, 3, 8, 8] = 0.1
    out[0, 0, 6:8, 8, 8] = 0.05; out[0, 0, 8, 8, 8] = 0.02
    out[0, 0, 0, 8, 9] = 0.95    # cell 9 -> 4.25
    out[0, 0, 1, 8, 9] = 4.25; out[0, 0, 2, 8, 9] = 4.0; out[0, 0, 3, 8, 9] = 0.1
    out[0, 0, 6:8, 8, 9] = 0.05; out[0, 0, 8, 8, 9] = 0.02
    r = window_rows(out, p_min=0.5, rule='merge', rule_kw=dict(r0=0.35, k=1.0, cand_th=0.05), model=m)
    assert len(r['x']) == 2
    xs = sorted(r['x'].tolist())
    assert abs(xs[0] - 3.75) < 1e-5 and abs(xs[1] - 4.25) < 1e-5


def test_gmm_topk_auto_gate():
    """gmm_components automatically stays on exact full GMM when probability is diffuse (early steps)
    and activates top-K once top-K captures >= 99% of probability mass."""
    m = DetectorNet(**SMALL, grid_scale=2)
    loss_full = m.create_loss(count_loss_weight=0.01, gmm_components=0)
    loss_auto = m.create_loss(count_loss_weight=0.01, gmm_components=32, gmm_min_mass=0.99)
    targets = build_targets(torch.ones(1, 2), torch.tensor([[[2.25, 2.25, 0.1], [5.75, 5.75, 0.1]]]),
                            torch.full((1, 2), 10.0), torch.full((1, 2), 1000.0))
    # Diffuse probability (early training): top-32 out of 256 cells captures ~12.5% -> exact full GMM
    diffuse = torch.zeros(1, 1, 11, 16, 16)
    diffuse[0, 0, 0] = 0.5
    diffuse[0, 0, 6:] = 0.2
    diffuse = m.to_global_coords(diffuse)
    assert torch.allclose(loss_auto(diffuse, targets), loss_full(diffuse, targets), atol=1e-6)
    # Sharp probability (converged): >99.9% of mass in 2 cells -> top-32 activates and matches full closely
    sharp = diffuse.clone()
    sharp[0, 0, 0] = 1e-5
    sharp[0, 0, 0, 5, 5] = 0.95
    sharp[0, 0, 0, 12, 12] = 0.95
    assert torch.allclose(loss_auto(sharp, targets), loss_full(sharp, targets), rtol=1e-4, atol=1e-3)


if __name__ == '__main__':
    test_grid_scale_1_unchanged()
    test_grid_scale_2_coords_loss_and_subpixel_pair()
    test_gmm_topk_auto_gate()
    print('ALL OK')
