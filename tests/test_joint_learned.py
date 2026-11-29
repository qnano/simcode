"""simcode.intensity_solve.widefield: the excess-variance joint intensity solve (CPU; the m1809 v4 calibration spline; skipped without it)."""
import os
import pytest
import torch

from simcode.intensity_solve import irls as JI
from simcode.intensity_solve import widefield as JL
from simcode.intensity_solve import templates as PI

CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
BASE = '/mnt/data/dmdsf/simcode2_out/v1net_m1809/base_v4/v1net.pt'
pytestmark = pytest.mark.skipif(not os.path.exists(CALIB), reason='m1809 calibration not available')
H = W = 32
BG = torch.tensor([2.0, 1.5, 2.5, 1.0, 3.0, 2.0])


@pytest.fixture(scope='module')
def jf():
    return JL.JointIntensitySolve.make_fitter(CALIB, S=21, bg_poly=3, n_irls0=3, device='cpu')


def net(**kw):
    torch.manual_seed(0)
    C = JL.JointIntensitySolve(wch=16, wblk=2, ch=16, nblk=2, n_proj=4, hidden=32, bf16=False, **kw)
    return C.eval()


def scene(jf, xs, ys, zs, I, B=1):
    x, y, z = (torch.tensor(v, dtype=torch.float32) for v in (xs, ys, zs))
    b = torch.zeros(len(x), dtype=torch.long)
    g, cx, cy = JI.stamps(jf.tmpl, x, y, z)
    G, slot, _ = JI.design(g, b, cx, cy, 1, H, W)
    img = torch.einsum('nt,tnq->tq', torch.as_tensor(I, dtype=torch.float32), G[0].expand(6, -1, -1)[:, slot]).reshape(1, 6, H, W)
    frames = img + BG[None, :, None, None]
    bgA = torch.full((1, H, W), float(BG.sum()))
    det = dict(b=b, x=x, y=y, z=z, p=torch.ones(len(x)), N=torch.as_tensor(I).float().sum(1), sx=torch.full((len(x),), 0.1),
               sy=torch.full((len(x),), 0.1), sz=torch.full((len(x),), 0.05))
    torch.manual_seed(3)
    head, feat = torch.randn(1, 11, H, W), torch.randn(1, 256, H, W)
    return frames, bgA, det, head, feat


def randomise_weights(C):
    """non-trivial excess-variance maps: random output layer of the variance net."""
    with torch.no_grad():
        C.wout.weight.normal_(0, 0.3); C.wout.bias.normal_(0, 0.3)


PAIR = ([15.2, 16.4], [16.0, 16.6], [0.3, 0.2])
IPAIR = torch.tensor([[500., 200., 300., 100., 400., 250.], [300., 300., 100., 500., 200., 150.]])


def test_unbiased_noiseless_pair_learned_weights(jf):
    """any learned weights: the joint solve is exact on a noiseless overlapping pair (1.3 px), the matched filter is not."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    C = net(huber_tau=0.)
    randomise_weights(C)
    o = C(fr, head, feat, bgA, det, jf, rn2=1.0)
    assert o['logw'].abs().max() > 0.1                     # the weights are not Poisson
    assert ((o['I_solve'] - IPAIR).abs() < 0.05).all(), o['I_solve'] - IPAIR
    assert (o['vif'] > 1.2).all()


def test_gradients_flow(jf):
    """the NLL gradient reaches the variance net (through the solve), the per-emitter head and the feature projection."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    torch.manual_seed(1)
    noisy = torch.poisson(fr)
    C = net().train()
    randomise_weights(C)
    with torch.no_grad():
        C.head.out.weight.normal_(0, 0.01)
    o = C(noisy, head, feat, bgA, det, jf, rn2=1.0)
    loss, parts = JL.intensity_solve_loss(o, IPAIR, w_ve=0.02)
    loss.backward()
    for name in ('wcin.weight', 'wout.weight', 'head.out.weight', 'head.cin.weight', 'proj.weight'):
        p = dict(C.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    # the solve path alone (scale head frozen at 0) also carries a gradient
    C.zero_grad()
    o = C(noisy, head, feat, bgA, det, jf, rn2=1.0)
    (o['I_solve'] - IPAIR).pow(2).mean().backward()
    assert C.wout.weight.grad.abs().sum() > 0


def test_own_readout(jf):
    """fixed-neighbour read-out of a detection outside the joint set: exact given the others (noiseless)."""
    I3 = torch.cat([IPAIR, torch.tensor([[200., 100., 50., 300., 0., 80.]])])
    fr, bgA, det, head, feat = scene(jf, [15.2, 16.4, 22.0], [16.0, 16.6, 9.0], [0.3, 0.2, 0.35], I3)
    sub = {k: v[:2] for k, v in det.items()}
    C = net()
    o = C(fr, head, feat, bgA, sub, jf, rn2=1.0, extra=True)
    # the third emitter is not modelled: the bg terms absorb a little of it, so only approximately exact
    Io, vo = C.own_readout(o, fr, det['b'][2:], det['x'][2:], det['y'][2:], det['z'][2:], jf)
    assert ((Io - I3[2:]).abs() < 0.1*I3[2:].max()).all(), Io
    assert (vo > 0).all()


@pytest.mark.skipif(not os.path.exists(BASE), reason='base_v4 not available')
def test_A_frozen_bit_identical(jf):
    """a training step of C leaves A's parameters and outputs bit-identical (A eval, no gradients, not in the optimizer)."""
    from simcode.detector.infer import load_base
    A, _ = load_base(BASE, 'cpu')
    sd0 = {k: v.clone() for k, v in A.state_dict().items()}
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    torch.manual_seed(2)
    noisy = torch.poisson(fr)
    out0, head0, feat0 = PI.a_maps(A, noisy)
    C = net().train()
    C.set_input_stats(head0, feat0)
    opt = torch.optim.AdamW([p for p in C.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(2):
        out, head_, feat_ = PI.a_maps(A, noisy)
        o = C(noisy, head_, feat_, out[:, 0, 4], det, jf, rn2=1.0)
        loss, _ = JL.intensity_solve_loss(o, IPAIR)
        opt.zero_grad(); loss.backward(); opt.step()
    assert all(not p.requires_grad for p in A.parameters()) and not A.training
    for k, v in A.state_dict().items():
        assert torch.equal(v, sd0[k]), k
    out1, _, _ = PI.a_maps(A, noisy)
    assert torch.equal(out1, out0)


def test_fraction_slope_penalty():
    """the batch fraction slope is 1 for the truth (and any per-emitter scale), < 1 for shrinkage towards the window mean."""
    torch.manual_seed(4)
    Ig = torch.rand(200, 6)*400
    assert abs(float(JL.fraction_slope_t(Ig*torch.rand(200, 1)*2, Ig)) - 1) < 1e-4
    shr = 0.7*Ig + 0.3*Ig.mean(1, keepdim=True)
    assert abs(float(JL.fraction_slope_t(shr, Ig)) - 0.7) < 1e-3
    I = shr.clone().requires_grad_(True)
    loss, parts = JL.intensity_solve_loss(dict(I=I, L=torch.diag_embed(torch.full((200, 6), 20.))), Ig, w_slope=10.)
    loss.backward()
    assert I.grad.abs().sum() > 0 and abs(parts['slope'] - 0.7) < 1e-3


def test_fraction_slope_bins():
    """binned slope term: a shrinkage of the bright emitters only is penalised even when the global slope is ~1."""
    torch.manual_seed(5)
    Ig = torch.rand(400, 6)*torch.cat([torch.full((200, 1), 50.), torch.full((200, 1), 400.)])
    I = Ig.clone()
    I[200:] = 0.8*Ig[200:] + 0.2*Ig[200:].mean(1, keepdim=True)
    I[:200] = Ig[:200].mean(1, keepdim=True) + 1.2*(Ig[:200] - Ig[:200].mean(1, keepdim=True))
    L = torch.diag_embed(torch.full((400, 6), 20.))
    _, p0 = JL.intensity_solve_loss(dict(I=I, L=L), Ig, w_slope=10.)
    _, p1 = JL.intensity_solve_loss(dict(I=I, L=L), Ig, w_slope=10., slope_bins=[0, 600])
    assert abs(p0['slope'] - 1) < 0.1 and abs(p1['slope_600'] - 0.8) < 1e-3 and abs(p1['slope_0'] - 1.2) < 0.02


def test_retired_kwargs():
    """stored kwargs of the previous design: the final value (or an option without effect) is accepted, another value refused"""
    net(weight_mode='var_extra', w_frames='shared', learn_bg=False, head_mode='patch', nn_rho=0., nn_iter=3, refine=False,
        pos_gn_iters=0, dI_mode='scale', bg_frames='per_frame', logw_clamp=1.5)
    for kw in (dict(weight_mode='logw'), dict(learn_bg=True), dict(w_frames='per_frame'), dict(nn_rho=1., nn_iter=3), dict(head_mode='scalar')):
        with pytest.raises(ValueError):
            net(**kw)
    with pytest.raises(TypeError):
        net(not_an_option=1)
