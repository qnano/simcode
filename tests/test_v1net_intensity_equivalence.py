"""simcode.v1net.model_i (V1NetI: V1Net + the preprint intensity U-Net) against the original smlmtorch SFLocalizationModel (read-only import)
with num_intensities = window = 6: same weights + input -> same p, x, y, z, bg, N_0..N_5 and sigmas; same features + targets -> same loss
(per-frame intensity targets). Plus: stage-1 weights load into stage 2 and reproduce the base outputs; frozen base gets no gradients."""
import sys
from pathlib import Path

import pytest
import torch

SM = Path.home()/'smlmtorch'
pytestmark = pytest.mark.skipif(not (SM/'smlmtorch/nn/sf_model.py').exists(), reason='smlmtorch (preprint code) not available')

from test_v1net_equivalence import _orig, KW

IE, OIF, UIF = 6, 5, [8, 16, 24]
KWI = dict(unet_intensity_features=UIF, ie_input_features=IE, output_intensity_features=OIF)


def _models():
    Orig, _ = _orig()
    from simcode.v1net.model_i import V1NetI
    torch.manual_seed(0)
    mine = V1NetI(window=6, **KWI, **KW).eval()
    for m in mine.modules():                                    # non-trivial batch-norm statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, .1); m.running_var.uniform_(.5, 1.5)
    orig = Orig(num_intensities=6, enable3D=True, xyz_scale=[1, 1, 1], unet_batch_norm=True, **KWI,
                **{k: v for k, v in KW.items() if k != 'unet_intensity_features'}).eval()
    sd, osd = mine.state_dict(), orig.state_dict()
    n_out = KW['unet_combiner_output_features']
    for k in sd:
        if k.startswith(('unet_shared', 'unet_intensity', 'output_heads_intensities')):
            osd[k] = sd[k].clone()
        elif k.startswith('unet_combiner'):
            if k.startswith('unet_combiner.outc'):               # original: [main rows | ie rows] in one conv
                osd[k] = torch.cat([sd[k], sd['ie_outc.' + k.split('.')[-1]]], 0)
            else:
                osd[k] = sd[k].clone()
    g = KW['output_head_features']
    keep = [0, 1, 2, 3, 4, 6, 7, 8, 9]                           # mine has the total-N groups (5, 10) in addition
    rows = torch.cat([torch.arange(i*g, (i + 1)*g) for i in keep])
    osd['output_heads_layer_main.0.conv.weight'] = sd['output_heads_layer_main.0.conv.weight'][rows].clone()
    osd['output_heads_layer_main.0.conv.bias'] = sd['output_heads_layer_main.0.conv.bias'][rows].clone()
    osd['output_heads_layer_main.1.weight'] = sd['output_heads_layer_main.1.weight'][keep].clone()
    osd['output_heads_layer_main.1.bias'] = sd['output_heads_layer_main.1.bias'][keep].clone()
    orig.load_state_dict(osd)
    return mine, orig


def test_forward_matches_original():
    mine, orig = _models()
    x = torch.rand(2, 6, 16, 16)*300
    with torch.no_grad():
        ym, yo = mine(x.clone()), orig(x.clone())[0]
    assert ym.shape == (2, 1, 1 + 2*11, 16, 16) and yo.shape == (2, 1, 1 + 2*10, 16, 16)
    # mine: p | x y z bg N N0..N5 | sx sy sz sbg sN sN0..5 ; original: p | x y z bg N0..N5 | sx sy sz sbg sN0..5
    mine_cols = [0, 1, 2, 3, 4, *range(6, 12), 12, 13, 14, 15, *range(17, 23)]
    torch.testing.assert_close(ym[:, :, mine_cols], yo, rtol=1e-5, atol=1e-5)


def test_loss_matches_original():
    _, OrigLoss = _orig()
    from simcode.v1net import V1NetLoss
    from simcode.v1net.model_i import build_targets_i
    torch.manual_seed(1)
    b, s, h, w = 3, 5, 12, 12
    names = ['x', 'y', 'z', 'bg', *[f'N{i}' for i in range(6)]]
    feat = torch.rand(b, 1, 1 + 2*len(names), h, w) + 0.05
    active = (torch.rand(b, s) < 0.6).float()
    xyz = torch.rand(b, s, 3)*torch.tensor([w, h, 1.])
    bg, ni = torch.rand(b, s)*50, torch.rand(b, s, 6)*400
    loss_mine = V1NetLoss(names, count_loss_weight=0.01)(feat.clone(), build_targets_i(active, xyz, bg, None, ni))
    spots = torch.zeros(b, 6, s, 8)           # the original's targets span the whole window; frame 0 is the output frame (offset 0)
    spots[..., 0] = active[:, None]; spots[..., 2:5] = xyz[:, None]; spots[..., 7] = bg[:, None]
    loss_orig = OrigLoss(6, names, True, False, 0, count_loss_weight=0.01)(feat.clone(), dict(spots=spots, intensities=ni[:, None].expand(-1, 6, -1, -1)))
    torch.testing.assert_close(loss_mine, loss_orig, rtol=1e-6, atol=1e-6)


def test_stage1_weights_load_and_freeze():
    from simcode.v1net import V1Net
    from simcode.v1net.model_i import V1NetI
    torch.manual_seed(2)
    base = V1Net(window=6, **KW).eval()
    net = V1NetI(window=6, **KWI, **KW)
    net.load_base(base.state_dict())
    net.freeze_base(True); net.train()
    assert not any(p.requires_grad for n in net.base_modules for p in getattr(net, n).parameters())
    x = torch.rand(2, 6, 16, 16)*300
    net.eval()
    with torch.no_grad():
        yb, yi = base(x.clone()), net(x.clone())
    torch.testing.assert_close(yi[:, :, :6], yb[:, :, :6])                  # p, x, y, z, bg, N
    net.train()
    net(x).sum().backward()
    assert all(p.grad is None for n in net.base_modules for p in getattr(net, n).parameters())
    assert net.ie_outc.weight.grad is not None and net.unet_intensity.inc.conv.weight.grad is not None
    bn = net.unet_shared.inc.bn if hasattr(net.unet_shared.inc, 'bn') else None
    assert not net.unet_shared.training            # frozen base stays in eval mode in train()
