"""simcode.v1net (port of the preprint network without the intensity U-Net) against the original smlmtorch code (read-only import):
same weights + same input -> same shared-trunk outputs (p, x, y, z, bg and their sigmas); same random features + targets -> same loss."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SM = Path.home()/'smlmtorch'
pytestmark = pytest.mark.skipif(not (SM/'smlmtorch/nn/sf_model.py').exists(), reason='smlmtorch (preprint code) not available')


def _orig():
    import types
    sys.dont_write_bytecode = True
    for name, sub in (('smlmtorch', ''), ('smlmtorch.nn', 'nn')):     # bare package shells: the preprint package __init__ pulls in unrelated, outdated deps
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(SM/'smlmtorch'/sub)]
            sys.modules[name] = m
    from smlmtorch.nn.sf_model import SFLocalizationModel, SFLocalizationModelLoss
    return SFLocalizationModel, SFLocalizationModelLoss


KW = dict(unet_shared_features=[8, 16], unet_combiner_features=[8, 16, 32], unet_combiner_output_features=24, output_head_features=6,
          input_scale=0.01, input_offset=3., max_bg=100, max_intensity=20000)


def test_forward_matches_original():
    Orig, _ = _orig()
    from simcode.detector import DetectorNet
    torch.manual_seed(0)
    mine = DetectorNet(window=3, **KW).eval()
    # the original with the intensity branch present but unused: num_intensities = window, 1 combiner window -> one output frame
    orig = Orig(num_intensities=3, enable3D=True, xyz_scale=[1, 1, 1], unet_intensity_features=[8, 16], output_intensity_features=4,
                ie_input_features=2, unet_batch_norm=True, **{k: v for k, v in KW.items() if k not in ('unet_intensity_features',)}).eval()
    sd = mine.state_dict()
    osd = orig.state_dict()
    # shared trunk: identical module names
    n_out = KW['unet_combiner_output_features']
    for k in sd:
        if k.startswith('unet_combiner.outc'):          # the original combiner also emits the IE inputs: rows beyond n_out stay its own
            osd[k][:n_out] = sd[k]
        elif k.startswith(('unet_shared', 'unet_combiner')):
            assert osd[k].shape == sd[k].shape, k
            osd[k] = sd[k].clone()
    # main head: mine has 11 groups (p, x y z bg N, sigma x y z bg N), the original 9 (no N, N-sigma): copy the matching groups
    g = KW['output_head_features']
    keep = [0, 1, 2, 3, 4, 6, 7, 8, 9]
    w1, b1 = sd['output_heads_layer_main.0.conv.weight'], sd['output_heads_layer_main.0.conv.bias']
    w2, b2 = sd['output_heads_layer_main.1.weight'], sd['output_heads_layer_main.1.bias']
    rows = torch.cat([torch.arange(i*g, (i + 1)*g) for i in keep])
    osd['output_heads_layer_main.0.conv.weight'] = w1[rows].clone()
    osd['output_heads_layer_main.0.conv.bias'] = b1[rows].clone()
    osd['output_heads_layer_main.1.weight'] = w2[keep].clone()
    osd['output_heads_layer_main.1.bias'] = b2[keep].clone()
    orig.load_state_dict(osd)
    x = torch.rand(2, 3, 16, 16)*300
    with torch.no_grad():
        y_mine = mine(x.clone())                         # [2, 1, 11, H, W]
        y_orig = orig(x.clone())[0]                      # [2, 1, 1 + 4 + 3 + 4 + 3, H, W]: p, xyzbg, N0..N2, sigmas xyzbg, N-sigmas
    assert y_mine.shape == (2, 1, 11, 16, 16)
    mine_cols = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10][:0] or [0, 1, 2, 3, 4, 6, 7, 8, 9]
    orig_cols = [0, 1, 2, 3, 4, 8, 9, 10, 11]
    torch.testing.assert_close(y_mine[:, :, mine_cols], y_orig[:, :, orig_cols], rtol=1e-5, atol=1e-5)


def test_loss_matches_original():
    _, OrigLoss = _orig()
    from simcode.detector import DetectorLoss, build_targets
    torch.manual_seed(1)
    b, s, h, w = 3, 5, 12, 12
    names = ['x', 'y', 'z', 'bg', 'N']
    feat = torch.rand(b, 1, 1 + 2*5, h, w) + 0.05
    active = (torch.rand(b, s) < 0.6).float()
    xyz = torch.rand(b, s, 3)*torch.tensor([w, h, 1.])
    bg = torch.rand(b, s)*50
    ph = torch.rand(b, s)*2000 + 100
    loss_mine = DetectorLoss(names, count_loss_weight=0.01)(feat.clone(), build_targets(active, xyz, bg, ph))
    # original: spots [active, intensity, x, y, z, t_start, t_end, bg], intensities [B, F, S, 1]
    spots = torch.zeros(b, 1, s, 8)
    spots[..., 0] = active[:, None]
    spots[..., 2:5] = xyz[:, None]
    spots[..., 7] = bg[:, None]
    ol = OrigLoss(1, names, True, False, 0, count_loss_weight=0.01)
    loss_orig = ol(feat.clone(), dict(spots=spots, intensities=ph[:, None, :, None]))
    torch.testing.assert_close(loss_mine, loss_orig, rtol=1e-6, atol=1e-6)
    assert float(loss_mine) > 0
