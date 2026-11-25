"""simcode.v1net.joint_intensity: the joint pure-intensity fit at known positions (CPU; the m1809 v4 calibration spline)."""
import os
import pytest
import torch

from simcode.v1net import joint_intensity as JI

CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
pytestmark = pytest.mark.skipif(not os.path.exists(CALIB), reason='m1809 calibration not available')
H = W = 32
BG = torch.tensor([2.0, 1.5, 2.5, 1.0, 3.0, 2.0])           # per-frame background (photons / px)


@pytest.fixture(scope='module')
def jf():
    return JI.JointIntensityFit(CALIB, device='cpu', bg_poly=3, n_irls=4)


def render(jf, xs, ys, zs, I, B=1, bg=BG):
    """noiseless frames [1, 6, H, W] = sum_j I_jt g_j (41 x 41 stamps clipped to the FOV) + bg_t, A's window-bg map = sum_t bg_t."""
    x, y, z = (torch.tensor(v, dtype=torch.float32) for v in (xs, ys, zs))
    b = torch.zeros(len(x), dtype=torch.long)
    g, cx, cy = JI.stamps(jf.tmpl, x, y, z)
    G, slot, mask = JI.design(g, b, cx, cy, 1, H, W)
    img = torch.einsum('nt,tnq->tq', torch.as_tensor(I, dtype=torch.float32), G[0].expand(6, -1, -1)[:, slot]).reshape(1, 6, H, W)
    frames = img + bg[None, :, None, None]
    bgA = torch.full((1, H, W), float(bg.sum()))
    return frames, bgA, b, x, y, z


def test_isolated_exact(jf):
    I = torch.tensor([[400., 150., 0., 800., 300., 50.]])
    fr, bgA, b, x, y, z = render(jf, [15.3], [16.8], [0.35], I)
    o = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1))
    assert torch.allclose(o['I'], I, atol=0.05), o['I']
    assert (o['vif'] - 1).abs().max() < 0.05             # isolated: no variance inflation (only the bg coefficients)


def test_pair_joint_exact_matched_filter_biased(jf):
    I = torch.tensor([[500., 200., 300., 100., 400., 250.], [300., 300., 100., 500., 200., 150.]])
    fr, bgA, b, x, y, z = render(jf, [15.2, 16.4], [16.0, 16.6], [0.3, 0.2], I)
    o = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1))
    assert ((o['I'] - I).abs() < 0.05).all(), o['I'] - I
    # per-emitter matched filter (own template only, known bg): biased up by the neighbour's flux
    g, cx, cy = JI.stamps(jf.tmpl, x, y, z)
    G, slot, _ = JI.design(g, b, cx, cy, 1, H, W)
    Gj = G[0, 0, slot]                                       # [2, HW]
    res = (fr[0] - BG[:, None, None]).reshape(6, -1)
    mf = (res @ Gj.T / (Gj*Gj).sum(1)).T                     # [2, 6]
    assert ((mf - I)/I).min() > 0.05, (mf - I)/I
    assert (o['vif'] > 1.2).all() and torch.isfinite(o['cond']).all()


def test_nonnegative(jf):
    I = torch.tensor([[300., 0., 0., 200., 0., 100.], [0., 0., 0., 0., 0., 0.]])     # second detection: a false positive
    fr, bgA, b, x, y, z = render(jf, [12.0, 20.5], [12.0, 18.2], [0.3, 0.4], I)
    torch.manual_seed(0)
    noisy = torch.poisson(fr) + torch.randn_like(fr)
    o = jf.fit(noisy, bgA, b, x, y, z, rn2=1.0, N_init=torch.tensor([600., 100.]))
    assert (o['I'] >= 0).all()
    assert (o['I'][1] < 40).all()
    o0 = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=torch.tensor([600., 100.]))
    assert ((o0['I'] - I).abs() < 0.05).all()


def test_fov_edge(jf):
    I = torch.tensor([[600., 300., 450., 150., 500., 200.]])
    fr, bgA, b, x, y, z = render(jf, [0.3], [30.6], [0.5], I)     # stamp clipped on two sides
    o = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1))
    assert ((o['I'] - I).abs()/I < 1e-3).all(), o['I']          # the full on-support photons, not the in-FOV part
    oc = jf.fit(*render(jf, [15.3], [15.6], [0.5], I), rn2=1.0, N_init=I.sum(1))
    assert (o['sig'] > oc['sig']).all()                          # less information at the edge


def test_poisson_calibration(jf):
    I = torch.tensor([[300., 100., 200., 50., 400., 150.]])
    fr, bgA, b, x, y, z = render(jf, [15.3], [16.2], [0.25], I)
    torch.manual_seed(1)
    R = 300
    frs = torch.poisson(fr.expand(R, -1, -1, -1).contiguous()) + torch.randn(R, 6, H, W)
    o = jf.fit(frs, bgA.expand(R, -1, -1), torch.arange(R), x.repeat(R), y.repeat(R), z.repeat(R), rn2=1.0, N_init=I.sum(1).repeat(R))
    zsc = (o['I'] - I)/o['sig']
    assert zsc.mean(0).abs().max() < 0.25, zsc.mean(0)           # unbiased (300 reps: se 0.06)
    assert ((zsc.std(0) - 1).abs() < 0.15).all(), zsc.std(0)     # Fisher sigma calibrated


def test_position_kappa(jf):
    I = torch.tensor([[400., 150., 200., 800., 300., 50.]])
    fr, bgA, b, x, y, z = render(jf, [15.3], [16.8], [0.35], I)
    o0 = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1), sxyz=torch.zeros(1, 3))
    assert torch.allclose(o0['kappa'], torch.ones_like(o0['kappa']), atol=1e-5)
    o = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1), sxyz=torch.tensor([[0.3, 0.3, 0.1]]))
    assert (o['kappa'] < 0.99).all() and (o['kappa'] > 0.5).all()
    assert (o['sig_pc'] > o['sig']).all()


def test_fixed_neighbour_model(jf):
    """hybrid mode: neighbours fixed at the true intensities -> exact; neighbours at 0 (independent fit) -> biased up."""
    I = torch.tensor([[500., 200., 300., 100., 400., 250.], [300., 300., 100., 500., 200., 150.]])
    fr, bgA, b, x, y, z = render(jf, [15.2, 16.4], [16.0, 16.6], [0.3, 0.2], I)
    o = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1), neighbour_fixed=I)
    assert ((o['I'] - I).abs() < 0.05).all(), o['I'] - I
    oj = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1))
    assert (o['sig'] < oj['sig']).all()                          # own-only sigma ignores the split uncertainty
    o0 = jf.fit(fr, bgA, b, x, y, z, rn2=1.0, N_init=I.sum(1), neighbour_fixed=torch.zeros_like(I))
    assert (((o0['I'] - I)/I) > 0.05).all()
