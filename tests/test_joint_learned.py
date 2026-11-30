"""simcode.intensity_solve.widefield: 0-parameter physics JointIntensitySolve (CPU; m1809 v4 calibration spline)."""
import os
import pytest
import torch

from simcode.intensity_solve import irls as JI
from simcode.intensity_solve import widefield as WF

CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
pytestmark = pytest.mark.skipif(not os.path.exists(CALIB), reason='m1809 calibration not available')
H = W = 32
BG = torch.tensor([2.0, 1.5, 2.5, 1.0, 3.0, 2.0])


@pytest.fixture(scope='module')
def jf():
    return WF.JointIntensitySolve.make_fitter(CALIB, S=21, bg_poly=1, n_irls0=3, device='cpu')


def solver(**kw):
    return WF.JointIntensitySolve(**kw).eval()


def scene(jf, xs, ys, zs, I):
    x, y, z = (torch.tensor(v, dtype=torch.float32) for v in (xs, ys, zs))
    b = torch.zeros(len(x), dtype=torch.long)
    g, cx, cy = JI.stamps(jf.tmpl, x, y, z)
    G, slot, _ = JI.design(g, b, cx, cy, 1, H, W)
    img = torch.einsum('nt,tnq->tq', torch.as_tensor(I, dtype=torch.float32), G[0].expand(6, -1, -1)[:, slot]).reshape(1, 6, H, W)
    frames = img + BG[None, :, None, None]
    bgA = torch.full((1, H, W), float(BG.sum()))
    det = dict(b=b, x=x, y=y, z=z, p=torch.ones(len(x)), N=torch.as_tensor(I).float().sum(1),
               sx=torch.full((len(x),), 0.1), sy=torch.full((len(x),), 0.1), sz=torch.full((len(x),), 0.05))
    return frames, bgA, det


PAIR = ([15.2, 16.4], [16.0, 16.6], [0.3, 0.2])
IPAIR = torch.tensor([[500., 200., 300., 100., 400., 250.], [300., 300., 100., 500., 200., 150.]])


def test_zero_parameters():
    C = solver()
    assert sum(p.numel() for p in C.parameters()) == 0
    assert C.K == 1
    with pytest.raises(ValueError):
        solver(bg_poly=3)


def test_unbiased_noiseless_pair(jf):
    """Exact recovery on a noiseless overlapping pair (1.3 px), with zero excess variance on clean residuals."""
    fr, bgA, det = scene(jf, *PAIR, IPAIR)
    C = solver()
    o = C(fr, bgA, det, jf, rn2=1.0)
    assert ((o['I'] - IPAIR).abs() < 0.05).all(), o['I'] - IPAIR
    assert (o['vif'] > 1.2).all()
    assert float(o['ve_ratio'].max()) == 0.0
    assert torch.allclose(o['L'], torch.diag_embed(o['sig']))


def test_negative_trough_allowed(jf):
    """Unconstrained WLS allows negative trough counts so modulation stays unbiased."""
    I_zero = torch.tensor([[500., 0., 300., 0., 400., 250.]])
    fr, bgA, det = scene(jf, [15.5], [16.0], [0.25], I_zero)
    fr_neg = fr.clone()
    fr_neg[0, 1, 15:18, 15:18] -= 2.0
    o = solver(huber_tau=0.0)(fr_neg, bgA, det, jf, rn2=1.0)
    assert float(o['I'][0, 1]) < 0.0


def test_residual_excess_variance_downweights_missed_emitter(jf):
    """Unmodeled neighbour creates high local reduced chi^2 -> ve_ratio > 0 near the unmodeled spot, 0 far away."""
    I3 = torch.cat([IPAIR, torch.tensor([[600., 500., 400., 700., 600., 500.]])])
    fr, bgA, det = scene(jf, [15.2, 16.4, 24.0], [16.0, 16.6, 8.0], [0.3, 0.2, 0.25], I3)
    sub = {k: v[:2] for k, v in det.items()}
    o = solver()(fr, bgA, sub, jf, rn2=1.0)
    ve = o['ve_ratio'][0, 0]
    assert float(ve[8, 24]) > 1.0, f'expected excess variance at missed emitter, got {float(ve[8, 24])}'
    assert float(ve[2, 2]) < 0.1, f'expected near-zero excess variance far from missed emitter, got {float(ve[2, 2])}'


def test_own_readout(jf):
    """Fixed-neighbour read-out of a detection outside the joint set: approximately exact given the others."""
    I3 = torch.cat([IPAIR, torch.tensor([[200., 100., 50., 300., 0., 80.]])])
    fr, bgA, det = scene(jf, [15.2, 16.4, 22.0], [16.0, 16.6, 9.0], [0.3, 0.2, 0.35], I3)
    sub = {k: v[:2] for k, v in det.items()}
    C = solver()
    o = C(fr, bgA, sub, jf, rn2=1.0, extra=True)
    Io, vo = C.own_readout(o, fr, det['b'][2:], det['x'][2:], det['y'][2:], det['z'][2:], jf)
    assert ((Io - I3[2:]).abs() < 0.1 * I3[2:].max()).all(), Io
    assert (vo > 0).all()
