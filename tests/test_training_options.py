import numpy as np
import torch
from unittest.mock import patch

from simcode.emitter.model import build_emitter


def test_plain_free_scaling_is_checkpoint_configuration():
    head = build_emitter(dict(plain=True,readout='free',T=3,free_photon_limit=3400,
                              free_photon_start=721.5),illum=False)
    assert head.free_photon_limit.item()==3400
    torch.testing.assert_close(head.free_mean_bias.sigmoid()*head.free_photon_limit,torch.tensor(721.5))


def _batch():
    x = torch.tensor([4., 5.2, 12., 20.])
    frames = torch.zeros(1, 3, 24, 24)
    gt = dict(x=x, y=torch.full_like(x, 8), z=torch.zeros_like(x),
              fov=torch.zeros_like(x, dtype=torch.long), onf=torch.ones(4, 3),
              phot=torch.full((4, 3), 400.))
    return dict(nb=1, frames=frames, bg=torch.ones_like(frames), gt=gt)


def _maps():
    scores = torch.full((1, 24, 24), -20.)
    scores[0, 8, [4, 5, 12, 20]] = torch.arange(4.) + 5
    return dict(logit=scores, dxy=torch.zeros(1, 2, 24, 24))


def test_second_pass_preserves_first_and_resamples_real_residuals():
    from simcode.simulate.targets import training_matches
    o = _batch()
    x = torch.tensor([4., 6.5, 10.7])
    c = dict(x=x, y=torch.full_like(x, 8), b=torch.zeros(3, dtype=torch.long),
             ix=x.round().long(), iy=torch.full((3,), 8), logit=torch.ones(3))
    first = training_matches(o, c, 0, min_on=.5, min_phot=100)
    assert first['g'][~first['seeded']].tolist() == [0]
    with patch('torch.randint', return_value=torch.tensor([1])) as draw:
        m = training_matches(o, c, 0, 1.5, min_on=.5, min_phot=100)
    assert draw.call_args.args[:2] == (3, (1,))
    assert m['g'].sort().values.tolist() == [0, 1, 2, 3]
    assert m['g'][m['seeded']].tolist() == [3]
    assert set(m['g'][m['second_pass']].tolist()) == {1, 2}
    real = ~m['seeded']
    assert m['ix'][real].unique().numel() == 3
    assert torch.equal(m['x'][:1], first['x'][:1])
    residual = m['x'] - o['gt']['x'][m['g']]
    torch.testing.assert_close(residual[m['second_pass']].abs(), torch.full((2,), 1.3))
    torch.testing.assert_close(residual[-1], residual[1])


def test_position_range_through_localize(tmp_path):
    from simcode.emitter import model
    from simcode.plain.run import localize
    args = dict(plain=True, readout='free', T=3, unet_ch=[4, 8, 12],
                frame_ch=4, bf16=False, head_ch=8)
    net = build_emitter(args, False)
    q = torch.zeros(3, net.out.out_features)
    q[:, 9:11] = torch.tensor([[0., 0.], [3., -3.], [6., -6.]])
    q.requires_grad_()
    pt = torch.zeros(3, 3)
    state = net.state_dict()
    assert 'dxy_range' not in state
    with torch.no_grad():
        net.out.bias[9:11].copy_(q[-1, 9:11])
    for radius in (.5, 1.5):
        saved_args = args if radius == .5 else dict(args, dxy_range=radius)
        path = tmp_path / 'emitter.pt'
        torch.save(dict(args=saved_args, model=state), path)
        with patch.object(model, 'dev', 'cpu'):
            head = model.load(str(path))
        assert head.dxy_range == radius
        xy = model._emitter_outputs(head, pt, q, pt)['dxy']
        if radius == .5:
            assert torch.equal(xy, .5 * q[:, 9:11].tanh())
        else:
            assert (xy[-1].abs() > .5).all()
        slope = torch.autograd.grad(xy[0].sum(), q)[0][0, 9:11]
        assert torch.equal(slope, torch.full((2,), .5))
        with patch.object(model, 'detector_maps', return_value=_maps()), torch.no_grad():
            rows = localize(None, head, None, _batch()['frames'], torch.tensor([1]), .5)
        assert len(rows['x']) == 4
        for index, key in enumerate(('x', 'y')):
            np.testing.assert_allclose(rows[key] - rows[key+'_det'], xy[-1, index].item(), atol=2e-6)


def test_deterministic_replacements_match_the_native_operations():
    from simcode.emitter.model import RepeatableAvgPool2d, lower_median
    torch.manual_seed(3)
    x = torch.randn(5, 7, 11, 21)
    native = torch.nn.AdaptiveAvgPool2d(4)(x), x.median(-1).values
    assert torch.equal(RepeatableAvgPool2d(4)(x), native[0]) and torch.equal(lower_median(x), native[1])
    before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        torch.testing.assert_close(RepeatableAvgPool2d(4)(x), native[0], atol=1e-6, rtol=1e-6)
        assert torch.equal(lower_median(x), native[1])
    finally:
        torch.use_deterministic_algorithms(before)


def test_deterministic_upsampling_matches_native_bilinear():
    from simcode.util.repeatable import upsample_bilinear2
    torch.manual_seed(5)
    before = torch.are_deterministic_algorithms_enabled()
    for shape in ((2, 3, 24, 24), (3, 5, 12, 14)):
        x = torch.randn(shape)
        for value in (x, x.contiguous(memory_format=torch.channels_last)):
            native = torch.nn.functional.interpolate(value, scale_factor=2, mode='bilinear', align_corners=False)
            try:
                torch.use_deterministic_algorithms(False)
                assert torch.equal(upsample_bilinear2(value), native)
                torch.use_deterministic_algorithms(True)
                torch.testing.assert_close(upsample_bilinear2(value), native, atol=1e-6, rtol=1e-6)
            finally:
                torch.use_deterministic_algorithms(before)


def test_sigma_z_starts_at_the_prior_and_keeps_its_gradient(tmp_path):
    from simcode.emitter import model
    args = dict(plain=True, readout='free', T=3, unet_ch=[4, 8, 12], frame_ch=4, bf16=False, head_ch=8)
    smax, start = model.z_sigma_scaling([-7.5, 7.5], 9.)
    assert smax == 27.
    torch.testing.assert_close(torch.tensor(start), torch.tensor(433.0127 / 100))
    old = build_emitter(args, False)
    net = build_emitter(dict(args, z_sigma_max=smax, z_sigma_start=start), False)
    assert set(old.state_dict()) == set(net.state_dict())
    index = 3 + 6 + 4 + 3 + 1       # T + nt + xy outputs + background + the z mean
    q = torch.zeros(3, net.out.out_features)
    q[1, index], q[2, index] = 5., -5.
    q.requires_grad_()
    pt = torch.zeros(3, 3)
    assert torch.equal(model._emitter_outputs(old, pt, q, pt)['lsz'], -4. + 5.5 * q[:, index].sigmoid())
    lsz = model._emitter_outputs(net, pt, q, pt)['lsz']
    torch.testing.assert_close(lsz[0].exp(), torch.tensor(start + smax / 3000.), atol=1e-5, rtol=1e-5)
    assert lsz[1].exp() > 4.5 and lsz[2].exp() < .1
    assert (torch.autograd.grad(lsz.sum(), q)[0][:, index] > 0).all()
    path = tmp_path / 'emitter.pt'
    torch.save(dict(args=dict(args, z_sigma_max=smax, z_sigma_start=start), model=net.state_dict()), path)
    with patch.object(model, 'dev', 'cpu'):
        loaded = model.load(str(path))
    assert torch.equal(model._emitter_outputs(loaded, pt, q, pt)['lsz'], lsz)
