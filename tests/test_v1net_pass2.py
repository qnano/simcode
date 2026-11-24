"""Pass 2 of the v1 design: V1NetP2 (intensity U-Net with the per-frame illumination input) = V1NetI at the start (zero-initialised extra input
weights), base frozen, the extra input is used once its weights are non-zero; stage 'p2' of train6 starts from a stage-2 state_dict."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simcode.v1net.model_i import V1NetI, V1NetP2

SMALL = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, unet_shared_features=[8, 16], unet_combiner_features=[8, 16, 32],
             unet_combiner_output_features=32, output_head_features=4, unet_intensity_features=[8, 16, 32], ie_input_features=4,
             output_intensity_features=4)


def _nets():
    torch.manual_seed(0)
    a = V1NetI(**SMALL).eval()
    for m in a.modules():                       # non-trivial batch-norm statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, .1); m.running_var.uniform_(.5, 2)
    b = V1NetP2(**SMALL).eval()
    r = b.load_pass1(a.state_dict())
    assert not r.missing_keys and not r.unexpected_keys
    return a, b


def test_zero_init_equals_pass1():
    a, b = _nets()
    x = torch.rand(2, 6, 32, 32) * 50
    il = torch.randn(2, 12, 32, 32)
    with torch.no_grad():
        o1 = a(x)
        assert torch.equal(o1, b(x, il)) and torch.equal(o1, b(x))          # exactly the pass-1 output, whatever the illumination
        w = b.unet_intensity.inc.conv.weight
        assert w[:, -2:].abs().sum() == 0
        w[:, -2:].normal_()
        o2 = b(x, il)
    assert not torch.equal(o1, o2)                                           # the illumination input acts once its weights are non-zero
    assert torch.equal(o1[:, :, :1 + 5], o2[:, :, :1 + 5])                   # the base outputs (p, x, y, z, bg, N) do not depend on it


def test_frozen_base_trains_only_intensity_part():
    a, b = _nets()
    b.freeze_base(True); b.train()
    x = torch.rand(2, 6, 32, 32) * 50
    b(x, torch.randn(2, 12, 32, 32)).sum().backward()
    for n, p in b.named_parameters():
        base = n.split('.')[0] in V1NetI.base_modules
        assert (p.grad is None) == base, n
    assert b.unet_intensity.inc.conv.weight.grad[:, -2:].abs().sum() > 0


if __name__ == '__main__':
    sys.exit(__import__('pytest').main([__file__, '-q']))
