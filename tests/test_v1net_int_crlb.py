"""Per-frame intensity CRLB of the v1net TensorBoard panel (simcode.detector.tb.ni_crlb_from_psf / gt_ni_crlb)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from simcode.detector.tb import ni_crlb_from_psf

CALIB = Path('/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip')


def delta(n, p=9):
    g = torch.zeros(n, p, p, dtype=torch.float64)
    g[:, p//2, p//2] = 1.
    return g


def test_delta_psf_pure_poisson_is_sqrt_n():
    N = torch.tensor([10., 100., 1000., 1e4], dtype=torch.float64)
    cr = ni_crlb_from_psf(delta(4), N, torch.zeros(4, dtype=torch.float64))
    assert torch.allclose(cr, N.sqrt(), rtol=1e-6)


def test_delta_psf_background_read_noise_and_mass():
    N, b, v = torch.tensor([50., 500.], dtype=torch.float64), torch.tensor([3., 7.], dtype=torch.float64), 2.5
    # one pixel carries all the signal: Var = N + b + var
    assert torch.allclose(ni_crlb_from_psf(delta(2), N, b, v), (N + b + v).sqrt())
    # a 'detected' label N = mass x model photons on the same pixel: the same bound (the pixel's count is the same)
    m = torch.tensor([0.5, 0.8], dtype=torch.float64)
    g = delta(2)*m[:, None, None]                       # model-normalised PSF, mass m on the support
    assert torch.allclose(ni_crlb_from_psf(g, N, b, v, m), (N + b + v).sqrt())


def test_flat_psf_matches_closed_form():
    """Uniform PSF over P^2 pixels, bg b per pixel: I = P^2 (1/P^2)^2 / (N/P^2 + b) -> CRLB^2 = N + P^2 b."""
    P, N, b = 7, torch.tensor([200.], dtype=torch.float64), torch.tensor([2.], dtype=torch.float64)
    g = torch.full((1, P, P), 1./P**2, dtype=torch.float64)
    assert torch.allclose(ni_crlb_from_psf(g, N, b)**2, N + P*P*b)


@pytest.mark.skipif(not (torch.cuda.is_available() and CALIB.exists()), reason='needs CUDA and the m1809 calibration')
def test_gt_ni_crlb_scene_psf():
    """Scene PSF: bound >= the pure Poisson sqrt(N) bound, close to it for a bright emitter without bg, larger at 0.7 um, per frame."""
    from simcode.detector.tb import gt_ni_crlb
    dev = 'cuda'
    n = 4
    Ni = torch.tensor([[2000.]*6, [2000.]*6, [100.]*6, [0.]*6], device=dev)
    lab = dict(x=torch.tensor([10.2, 10.2, 5., 5.], device=dev), y=torch.tensor([3.9, 3.9, 3., 3.], device=dev),
               z=torch.tensor([0., 0.7, 0.2, 0.2], device=dev), Ni=Ni, bgi=torch.tensor([[1e-6]*6, [1e-6]*6, [3.]*6, [3.]*6], device=dev),
               psf_sum=torch.full((n, 6), 0.9, device=dev))
    from simcode import psf as spsf
    psf = spsf.calib_psf(str(CALIB), 41, device=dev, z_range=(0., 0.7))
    mass = psf.render(torch.stack([lab['x'] - lab['x'].round(), lab['y'] - lab['y'].round(), lab['z']], 1)).sum((1, 2))
    lab['psf_sum'] = mass[:, None].expand(n, 6).float()   # detected units consistent with the render (as the simulator's psf_sum)
    cr = gt_ni_crlb(lab, str(CALIB))
    assert cr.shape == (n, 6) and np.all(np.isfinite(cr))
    s = np.sqrt(Ni.cpu().numpy())
    assert np.all(cr[:3] >= s[:3]*0.999)
    assert np.allclose(cr[:2], s[:2], rtol=1e-3)         # no background, no read noise: sqrt(N) at any PSF shape
    assert np.all(cr[2] > 1.2*s[2])                      # 100 photons on 3 e- / px bg: well above Poisson
    assert np.all(cr[3] > 0)                             # off frame: finite bound from the background
    lab['rn2'] = torch.full((n,), 4., device=dev)
    assert np.all(gt_ni_crlb(lab, str(CALIB))[2:] > cr[2:])   # read noise adds
