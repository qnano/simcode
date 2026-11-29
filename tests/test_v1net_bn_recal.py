"""simcode.detector.bn_recal: BatchNorm running statistics re-estimated at fixed weights (CPU, a tiny random DetectorNet).
Run: python -m pytest tests/test_v1net_bn_recal.py"""
import copy
import pytest
torch = pytest.importorskip('torch')

TINY = dict(window=6, enable3D=True, unet_shared_features=(4, 8), unet_combiner_features=(4, 8, 16), unet_combiner_output_features=8,
            output_head_features=2)


def nets():
    from simcode.detector.model import DetectorNet
    from simcode.detector.bn_recal import bn_layers
    torch.manual_seed(0)
    a = DetectorNet(**TINY)
    b = copy.deepcopy(a)
    for k, m in enumerate(bn_layers(b)):            # different (garbage) stored moments in the copy
        m.running_mean.normal_(); m.running_var.uniform_(0.1, 5.); m.num_batches_tracked.fill_(1000 + k)
    return a, b


def batches(n=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.poisson(torch.full((3, 6, 16, 16), 4.) + 30*torch.rand(3, 6, 16, 16, generator=g), generator=g) for _ in range(n)]


def test_recal_cumulative_and_weights_fixed():
    from simcode.detector.bn_recal import recalibrate, bn_layers
    a, b = nets()
    params0 = {k: v.clone() for k, v in b.named_parameters()}
    first = bn_layers(a)[0]
    seen = []
    h = first.register_forward_hook(lambda m, i, o: seen.append(i[0].detach().mean((0, 2, 3)).clone()))
    X = batches()
    recalibrate(a, X); h.remove()
    recalibrate(b, X)
    # independent of the stored moments, and the cumulative average (momentum None) of the per-batch means
    for ma, mb in zip(bn_layers(a), bn_layers(b)):
        assert torch.allclose(ma.running_mean, mb.running_mean) and torch.allclose(ma.running_var, mb.running_var)
        assert ma.momentum == 0.1 and not ma.training
    assert torch.allclose(first.running_mean, torch.stack(seen).mean(0), atol=1e-6)
    for k, v in b.named_parameters():
        assert torch.equal(v, params0[k]), k
    assert not b.training
    with torch.no_grad():
        assert torch.equal(a(X[0]), b(X[0]))          # eval-mode output depends only on weights + recalibrated moments


def test_recal_needs_batches():
    from simcode.detector.bn_recal import recalibrate
    a, _ = nets()
    with pytest.raises(ValueError):
        recalibrate(a, [])
