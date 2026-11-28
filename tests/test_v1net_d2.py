"""The pattern-aware detection network V1NetD2 (simcode.v1net.model_d2): a V1Net with the per-frame illumination as an extra input of
the shared per-frame U-Net through a zero-initialised path. At the start it equals the V1Net it is initialised from exactly (CPU and,
with TF32 off, CUDA), the illumination layout [B, 2 T, H, W] (cos parts, then sin parts) reaches each frame's U-Net as its own two
channels, the path trains, and the Sim6 illumination scenes give the inputs in that layout."""
import os, sys
import pytest
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simcode.v1net.model import V1Net
from simcode.v1net.model_d2 import V1NetD2

SMALL = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, unet_shared_features=[8, 16], unet_combiner_features=[8, 16, 32],
             unet_combiner_output_features=32, output_head_features=4)


def _nets(dev='cpu', **kw):
    torch.manual_seed(0)
    a = V1Net(**SMALL, **kw).to(dev).eval()
    for m in a.modules():                       # non-trivial batch-norm statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, .1); m.running_var.uniform_(.5, 2)
    b = V1NetD2(**SMALL, **kw).to(dev).eval()
    r = b.load_base(a.state_dict())
    assert r.missing_keys == ['illum_in.weight'] and not r.unexpected_keys
    return a, b


@pytest.mark.parametrize('dev', ['cpu', 'cuda'])
@pytest.mark.parametrize('kw', [{}, dict(bg_frames=6)])
def test_step0_equals_v1net(dev, kw):
    if dev == 'cuda' and not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    tf = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    try:
        a, b = _nets(dev, **kw)
        x = torch.rand(2, 6, 32, 32, device=dev) * 50
        il = torch.randn(2, 12, 32, 32, device=dev)
        with torch.no_grad():
            o = a(x)
            assert torch.equal(o, b(x, il)) and torch.equal(o, b(x))      # eval: exactly the V1Net, whatever the illumination
            a.train(); b.train()                                           # train mode (batch statistics): also identical
            assert torch.equal(a(x), b(x, il))
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf


def test_illumination_layout_per_frame():
    """frame t's U-Net sees channels t (cos) and T + t (sin) of the input"""
    _, b = _nets()
    il = torch.arange(2*12, dtype=torch.float32).reshape(2, 12, 1, 1).expand(2, 12, 4, 4)
    f = b.illum_frames(il, 2, 6, 4, 4, torch.float32, 'cpu')
    assert f.shape == (12, 2, 4, 4)
    for bi in range(2):
        for t in range(6):
            assert f[bi*6 + t, 0, 0, 0] == bi*12 + t and f[bi*6 + t, 1, 0, 0] == bi*12 + 6 + t
    with torch.no_grad():
        b.illum_in.weight.normal_()
        x = torch.rand(1, 6, 32, 32) * 50
        il = torch.zeros(1, 12, 32, 32)
        o0 = b(x, il)
        il[:, 3] = 1.                                  # only frame 3's cos map
        o1 = b(x, il)
    assert not torch.equal(o0, o1)


def test_path_trains():
    _, b = _nets(); b.train()
    b(torch.rand(2, 6, 32, 32) * 50, torch.randn(2, 12, 32, 32)).sum().backward()
    assert b.illum_in.weight.grad.abs().sum() > 0
    assert all(p.grad is not None for p in b.parameters())        # nothing frozen


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_sim6_illumination_inputs():
    live = '/mnt/data/dmdsf/simcode2_out/v1net_m1809/live_v3.args.json'
    if not os.path.exists(live):
        pytest.skip('m1809 files not available')
    from simcode.v1net.sim6 import Sim6
    for mix in (None, 'emitter'):
        S = Sim6(live, 5, 2, size=32, illum=True, pert_model='real', label_min=150, photon_label='detected', illum_mix=mix)
        sc = next(S.scenes(1))
        (f, il), t = S.make(sc)
        assert f.shape == (2, 6, 32, 32) and il.shape == (2, 12, 32, 32) and t.shape[-1] == 6
        assert il[:, :6].abs().max() < 2.5 and il[:, 6:].abs().max() < 1.5
    with pytest.raises(ValueError):
        Sim6(live, 5, 2, size=32, illum_mix='emitter')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
