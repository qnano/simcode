"""PolarizedFourPiPSF (simcode/psf/fourpi_polarization.py, private): no model equals FourPiPSF, a zero model equals
the default, both channel paths agree, the model equals an explicit Jones calculation on the camera-frame fields,
states keep it (also through SIMCODE's fourpi_psf), spline export inherits it and gradients reach its parameters."""
import math

import pytest
import torch

from torch_psf import FourPiPSF
from torch_psf.spline import to_spline
from simcode.psf.fourpi_polarization import PolarizedFourPiPSF

POS = torch.tensor([[0.2, -0.3, 0.1], [-0.5, 0.4, -0.2]])
POL = dict(delta=0.4, axis=(1.2, 0.1), retardance=(0.6, -0.5))


def model(cls=PolarizedFourPiPSF, **kw):
    torch.manual_seed(0)
    p = cls(13, device='cpu', z_range=(-0.4, 0.4), **kw)
    with torch.no_grad():
        p.top.zcoef.copy_(0.03 * torch.randn(len(p.zidx)))
        p.bot.zcoef.copy_(0.03 * torch.randn(len(p.zidx)))
    return p


def test_no_model_equals_fourpi():
    p, q = model(), model(FourPiPSF)
    assert p.polarization is None and 'polarization' not in p.state()
    torch.testing.assert_close(p.render(POS), q.render(POS), rtol=0, atol=0)
    assert p.state() == q.state()


def test_zero_model_equals_default():
    p = model()
    ref = p.render(POS)
    p.set_polarization()
    assert isinstance(p.polarization, torch.nn.Module)
    torch.testing.assert_close(p.render(POS), ref, rtol=0, atol=1e-6)


def test_channel_paths_agree():
    p = model().set_polarization(**POL)
    shared = p.render(POS)
    per_channel = p(POS, offsets=torch.zeros(len(POS), p.n_channels, 2))     # the _forward_channels path
    torch.testing.assert_close(per_channel, shared, rtol=0, atol=1e-6 * float(shared.max()))
    assert float((shared - model().render(POS)).abs().max() / shared.max()) > 0.01   # the model does change images


@pytest.mark.parametrize('mirror', ['y', 'x'])
def test_explicit_jones(mirror):
    p = model(mirror=mirror).set_polarization(**POL)
    pixels = p._integrator()
    Et, Eb, energy = p.fields(POS, pixels)

    def J(axis, rho):
        c, s = math.cos(axis), math.sin(axis)
        R = torch.tensor([[c, -s], [s, c]], dtype=torch.complex64)
        return R @ torch.diag(torch.tensor([1, complex(math.cos(rho), math.sin(rho))], dtype=torch.complex64)) @ R.T

    Jt, Jb = J(POL['axis'][0], POL['retardance'][0]), J(POL['axis'][1], POL['retardance'][1])
    Et = torch.einsum('ij,bdjuv->bdiuv', Jt, Et)
    Eb = torch.einsum('ij,bdjuv->bdiuv', Jb, Eb)
    pairs = []
    for c in range(p.n_channels):
        a = float(p.pol[c]) * math.pi / 2 + POL['delta']
        pairs.append((math.cos(a) * Et[:, :, 0] + math.sin(a) * Et[:, :, 1], math.cos(a) * Eb[:, :, 0] + math.sin(a) * Eb[:, :, 1]))
    Mc = p._dipole(None, len(POS), POS.device, Et.real.dtype)
    ref = p._channel_pixels(iter(pairs), pixels, energy, Mc, None, False)
    torch.testing.assert_close(p._forward_ref(POS), ref, rtol=0, atol=1e-6 * float(ref.max()))
    per_channel = p(POS, offsets=torch.zeros(len(POS), p.n_channels, 2))
    torch.testing.assert_close(per_channel, p.render(POS), rtol=0, atol=1e-6 * float(ref.max()))


def test_state_roundtrip():
    p = model().set_polarization(**POL)
    st = p.state()
    assert st['polarization']['delta'] == pytest.approx(0.4)
    assert not any(k.startswith('polarization.') for k in st['raw'])
    q = PolarizedFourPiPSF.from_state(st, device='cpu', roisize=13, z_range=(-0.4, 0.4))
    assert isinstance(q, PolarizedFourPiPSF)
    torch.testing.assert_close(q.render(POS), p.render(POS), rtol=0, atol=1e-7)


def test_simcode_fourpi_psf_dispatch():
    from simcode.psf import fourpi_psf
    p = model().set_polarization(**POL)
    q = fourpi_psf(p.state(), device='cpu', roisize=13)
    assert isinstance(q, PolarizedFourPiPSF) and q.polarization is not None
    plain = fourpi_psf(model().state(), device='cpu', roisize=13)
    assert type(plain) is FourPiPSF


def test_spline_inherits_and_grads():
    p = model().set_polarization(**POL)
    s = to_spline(p, (-0.3, 0.3), roisize=13, oversample=2, dz_um=0.02)
    pos = POS * torch.tensor([1.0, 1.0, 0.5])
    ref = p.render(pos)
    assert float((s.render(pos) - ref).abs().max() / ref.max()) < 5e-3
    p.render(POS).sum().backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in p.polarization.parameters())
