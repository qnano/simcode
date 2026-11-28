"""simcode.v1net.joint_learned (model C): the learned-weight joint intensity solve (CPU; the m1809 v4 calibration spline)."""
import os
import pytest
import torch

from simcode.v1net import joint_intensity as JI
from simcode.v1net import joint_learned as JL
from simcode.v1net import patch_int as PI

CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
BASE = '/mnt/data/dmdsf/simcode2_out/v1net_m1809/base_v4/v1net.pt'
pytestmark = pytest.mark.skipif(not os.path.exists(CALIB), reason='m1809 calibration not available')
H = W = 32
BG = torch.tensor([2.0, 1.5, 2.5, 1.0, 3.0, 2.0])


@pytest.fixture(scope='module')
def jf():
    return JL.JointLearnedNet.make_fitter(CALIB, S=21, bg_poly=3, n_irls0=3, device='cpu')


def net(**kw):
    torch.manual_seed(0)
    C = JL.JointLearnedNet(wch=16, wblk=2, ch=16, nblk=2, n_proj=4, hidden=32, bf16=False, **kw)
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


def randomise_weights(C, bg=False):
    """non-trivial learned weight maps (and optionally a bg correction): random output layer of the weight net."""
    with torch.no_grad():
        C.wout.weight.normal_(0, 0.3); C.wout.bias.normal_(0, 0.3)
        if not bg:
            C.wout.weight[C.nw:] = 0; C.wout.bias[C.nw:] = 0


PAIR = ([15.2, 16.4], [16.0, 16.6], [0.3, 0.2])
IPAIR = torch.tensor([[500., 200., 300., 100., 400., 250.], [300., 300., 100., 500., 200., 150.]])


def test_zero_init_reproduces_fixed_joint_fit(jf):
    """W = Poisson (zero-initialised log-weights), no corrections: solve 'nnls' = JointIntensityFit (n_irls 4, same stamps) on a noisy
    scene with a false positive; the zero-init output is the solve itself (scale 1)."""
    I = torch.tensor([[300., 0., 50., 200., 0., 100.], [400., 250., 100., 300., 150., 50.], [0., 0., 0., 0., 0., 0.]])
    fr, bgA, det, head, feat = scene(jf, [12.0, 13.3, 20.5], [12.0, 13.1, 18.2], [0.3, 0.45, 0.4], I)
    torch.manual_seed(0)
    noisy = torch.poisson(fr) + torch.randn_like(fr)
    C = net()
    o = C(noisy, head, feat, bgA, det, jf, rn2=1.0, solve='nnls')
    ref = JI.JointIntensityFit(CALIB, S=21, bg_poly=3, n_irls=4, device='cpu').fit(noisy, bgA, det['b'], det['x'], det['y'], det['z'], rn2=1.0,
                                                                                    N_init=det['N'], cond=False)
    assert torch.allclose(o['I'], ref['I'], atol=1e-3, rtol=1e-5), (o['I'] - ref['I']).abs().max()
    assert torch.allclose(o['scale'], torch.ones(3))
    # the Fisher sigma of jfit = the sandwich at W = 1 / V when no constraint is active (noiseless, positive)
    o2 = C(fr, head, feat, bgA, det, jf, rn2=1.0, solve='soft')
    ref2 = JI.JointIntensityFit(CALIB, S=21, bg_poly=3, n_irls=4, device='cpu').fit(fr, bgA, det['b'], det['x'], det['y'], det['z'], rn2=1.0,
                                                                                     N_init=det['N'])
    act = ref2['I'] > 1
    assert torch.allclose(o2['I'][act], ref2['I'][act], atol=0.05)
    assert torch.allclose(o2['var_solve'][:2].sqrt(), ref2['sig'][:2], rtol=0.02)


def test_unbiased_noiseless_pair_learned_weights(jf):
    """any learned weights: the joint solve is exact on a noiseless overlapping pair (1.3 px), the matched filter is not."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    for wf in ('shared', 'per_frame'):
        C = net(nn_rho=0., w_frames=wf)
        randomise_weights(C)
        o = C(fr, head, feat, bgA, det, jf, rn2=1.0)
        assert o['logw'].abs().max() > 0.1                     # the weights are not Poisson
        assert ((o['I_solve'] - IPAIR).abs() < 0.05).all(), o['I_solve'] - IPAIR
        assert (o['vif'] > 1.2).all()


def test_gradients_flow(jf):
    """the NLL gradient reaches the weight / bg net (through the solve), the per-emitter head and the feature projection."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    torch.manual_seed(1)
    noisy = torch.poisson(fr)
    C = net(dI_mode='full', refine=True, w_frames='per_frame', bg_frames='per_frame').train()
    randomise_weights(C, bg=True)
    with torch.no_grad():
        C.head.out.weight.normal_(0, 0.01); C.rhead.out.weight.normal_(0, 0.01)
    o = C(noisy, head, feat, bgA, det, jf, rn2=1.0)
    loss, parts = JL.jsolve_loss(o, IPAIR, BG[None, :, None, None].expand(1, 6, H, W), w_bg=0.1, w_frac=0.1)
    loss.backward()
    for name in ('wcin.weight', 'wout.weight', 'head.out.weight', 'head.cin.weight', 'proj.weight', 'rhead.out.weight'):
        p = dict(C.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    # the solve path alone (log-weight maps only: no bg term, scale head frozen at 0) also carries a gradient
    C.zero_grad()
    o = C(noisy, head, feat, bgA, det, jf, rn2=1.0)
    (o['I_solve'] - IPAIR).pow(2).mean().backward()
    assert C.wout.weight.grad[:C.nw].abs().sum() > 0


def test_own_readout(jf):
    """fixed-neighbour read-out of a detection outside the joint set: exact given the others (noiseless)."""
    I3 = torch.cat([IPAIR, torch.tensor([[200., 100., 50., 300., 0., 80.]])])
    fr, bgA, det, head, feat = scene(jf, [15.2, 16.4, 22.0], [16.0, 16.6, 9.0], [0.3, 0.2, 0.35], I3)
    sub = {k: v[:2] for k, v in det.items()}
    C = net(nn_rho=0.)
    o = C(fr, head, feat, bgA, sub, jf, rn2=1.0, extra=True)
    # the third emitter is not modelled: the bg terms absorb a little of it, so only approximately exact
    Io, vo = C.own_readout(o, fr, det['b'][2:], det['x'][2:], det['y'][2:], det['z'][2:], jf)
    assert ((Io - I3[2:]).abs() < 0.1*I3[2:].max()).all(), Io
    assert (vo > 0).all()


@pytest.mark.skipif(not os.path.exists(BASE), reason='base_v4 not available')
def test_A_frozen_bit_identical(jf):
    """a training step of C leaves A's parameters and outputs bit-identical (A eval, no gradients, not in the optimizer)."""
    from simcode.v1net.train_pint import load_base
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
        loss, _ = JL.jsolve_loss(o, IPAIR, BG[None, :, None, None].expand(1, 6, H, W))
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
    loss, parts = JL.jsolve_loss(dict(I=I, L=torch.diag_embed(torch.full((200, 6), 20.))), Ig, w_slope=10.)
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
    _, p0 = JL.jsolve_loss(dict(I=I, L=L), Ig, w_slope=10.)
    _, p1 = JL.jsolve_loss(dict(I=I, L=L), Ig, w_slope=10., slope_bins=[0, 600])
    assert abs(p0['slope'] - 1) < 0.1 and abs(p1['slope_600'] - 0.8) < 1e-3 and abs(p1['slope_0'] - 1.2) < 0.02


def test_per_frame_bg_start(jf):
    """A bg_frames = 6 base: its per-frame maps are the bg start (a_bg_frames); with the true per-frame bg (not proportional to the
    window map: a gradient that changes per frame) the zero-init solve is exact, the window split by f_t is not."""
    import json
    from simcode.v1net.model import V1Net
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
    bgt = torch.stack([BG[t] + (0.08*(t - 2.5))*(xx - W/2)/4 for t in range(6)])[None].clamp(min=0.2)     # [1, 6, H, W]
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    fr = fr - BG[None, :, None, None] + bgt
    C = net(nn_rho=0.)
    o = C(fr, head, feat, bgt.sum(1), det, jf, rn2=1.0, bg_t0=bgt)
    assert ((o['I_solve'] - IPAIR).abs() < 0.05).all(), o['I_solve'] - IPAIR
    o1 = C(fr, head, feat, bgt.sum(1), det, jf, rn2=1.0)
    assert (o1['I_solve'] - IPAIR).abs().max() > (o['I_solve'] - IPAIR).abs().max()
    # a_bg_frames: the T maps of a bg_frames 6 V1Net output, None for a window-bg base
    p = os.path.join(os.path.dirname(BASE), 'v1net.json')
    if os.path.exists(p):
        mk = dict(json.load(open(p))['model'])
        A6 = V1Net(**{**mk, 'bg_frames': 6}).eval()
        out6, head6, feat6 = PI.a_maps(A6, fr)
        b6 = JL.a_bg_frames(A6, out6)
        assert b6.shape == (1, 6, H, W) and torch.allclose(b6.sum(1), out6[:, 0, 4], rtol=1e-5, atol=1e-4)
        assert head6.shape[1] == 11
        A1 = V1Net(**mk).eval()
        assert JL.a_bg_frames(A1, PI.a_maps(A1, fr)[0]) is None
        o6 = C(fr, head6, feat6, out6[:, 0, 4], det, jf, rn2=1.0, bg_t0=b6)
        assert torch.isfinite(o6['I']).all()


def test_learn_bg_off_uses_the_start(jf):
    """model.learn_bg False: no learned background correction (no bg output channels, no bg parameters); the solve's background map is
    the start b0 (the detection network's per-frame maps when given, else its window map x f_t); the default keeps the correction."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    torch.manual_seed(1)
    noisy = torch.poisson(fr)
    assert net().wout.out_channels == net().nw + 6
    C = net(learn_bg=False).train()
    assert C.nq == 0 and C.wout.out_channels == C.nw
    randomise_weights(C)
    with torch.no_grad():
        C.head.out.weight.normal_(0, 0.01)
    bt0 = BG[None, :, None, None].expand(1, 6, H, W) * (1 + 0.1*torch.rand(1, 6, H, W))
    o = C(noisy, head, feat, bgA, det, jf, rn2=1.0, bg_t0=bt0)
    assert torch.equal(o['bgmap'], bt0) and not o['bgmap'].requires_grad
    o2 = C(noisy, head, feat, bgA, det, jf, rn2=1.0)
    f = PI.frame_fractions(noisy)
    torch.testing.assert_close(o2['bgmap'], bgA[:, None]*f[:, :, None, None])
    loss, parts = JL.jsolve_loss(o, IPAIR, None, w_bg=0.)
    loss.backward()
    assert 'bg' not in parts and C.wout.weight.grad is not None and C.wout.weight.grad.abs().sum() > 0


def test_solve_anchor_loss(jf):
    """w_solve: the Gaussian NLL of I_solve under its (fixed) sandwich variance; w_solve 0 = the loss without it, bit for bit;
    w_solve > 0 sends a gradient to the weight net through the solve."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    torch.manual_seed(1)
    noisy = torch.poisson(fr)
    C = net(learn_bg=False).train()
    randomise_weights(C)
    o = C(noisy, head, feat, bgA, det, jf, rn2=1.0)
    l0, p0 = JL.jsolve_loss(o, IPAIR, None, w_bg=0.)
    l1, p1 = JL.jsolve_loss(o, IPAIR, None, w_bg=0., w_solve=0.)
    assert torch.equal(l0, l1) and 'solve' not in p1
    l2, p2 = JL.jsolve_loss(o, IPAIR, None, w_bg=0., w_solve=0.2)
    vs = o['var_solve'].clamp(min=1e-6)
    ref = (0.5*(IPAIR - o['I_solve'])**2/vs + 0.5*vs.log()).sum(1).mean()/6
    torch.testing.assert_close(l2 - l0, 0.2*ref)
    C.zero_grad(); (l2 - l0).backward()
    assert C.wout.weight.grad.abs().sum() > 0


def test_logw_clamp(jf):
    """logw_clamp bounds the learned log-weights (default 4 = the original range)."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    for c in (4.0, 1.5):
        C = net(learn_bg=False, logw_clamp=c) if c != 4.0 else net(learn_bg=False)
        with torch.no_grad():
            C.wout.weight.normal_(0, 3.0); C.wout.bias.normal_(0, 3.0)
        o = C(fr, head, feat, bgA, det, jf, rn2=1.0)
        assert float(o['logw'].abs().max()) == pytest.approx(c)


def test_logw_soft_center_and_bg_qmax(jf):
    """logw_soft: m = c tanh(raw / c) (|m| < c, gradient beyond the bound); logw_center: a common offset of the raw log-weight map does not
    change the solve; bg_qmax: |q| <= qmax; all off (default) = the hard clamp, bit for bit."""
    fr, bgA, det, head, feat = scene(jf, *PAIR, IPAIR)
    bt0 = BG[None, :, None, None].expand(1, 6, H, W).clone()
    C0 = net(logw_clamp=1.5); randomise_weights(C0, bg=True)
    C1 = net(logw_clamp=1.5, logw_soft=False, logw_center=False, bg_qmax=0.0); randomise_weights(C1, bg=True)
    o0, o1 = C0(fr, head, feat, bgA, det, jf, rn2=1.0, bg_t0=bt0), C1(fr, head, feat, bgA, det, jf, rn2=1.0, bg_t0=bt0)
    assert torch.equal(o0['I'], o1['I']) and torch.equal(o0['logw'], o1['logw'])
    C = net(learn_bg=False, logw_clamp=1.5, logw_soft=True)
    with torch.no_grad():
        C.wout.weight.zero_(); C.wout.bias.fill_(-5.0)          # raw output far below the bound everywhere
    o = C(fr, head, feat, bgA, det, jf, rn2=1.0)
    assert float(o['logw'].max()) < 1.5 and float(o['logw'].min()) > -1.5
    o['logw'].sum().backward()
    assert C.wout.bias.grad.abs().sum() > 0                    # the hard clamp would give zero here
    Cc = net(learn_bg=False, logw_clamp=1.5, logw_soft=True, logw_center=True); randomise_weights(Cc)
    oa = Cc(fr, head, feat, bgA, det, jf, rn2=1.0)
    with torch.no_grad():
        Cc.wout.bias += 2.0
    ob = Cc(fr, head, feat, bgA, det, jf, rn2=1.0)
    torch.testing.assert_close(oa['I_solve'], ob['I_solve'])
    Cq = net(bg_qmax=0.3)
    with torch.no_grad():
        Cq.wout.weight.normal_(0, 3.0); Cq.wout.bias.normal_(0, 3.0)
    oq = Cq(fr, head, feat, bgA, det, jf, rn2=1.0, bg_t0=bt0)
    q = (oq['bgmap'] - bt0)/(bt0 + 1).sqrt()
    assert float(q.abs().max()) <= 0.3 + 1e-6
