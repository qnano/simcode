"""simcode/psf/fourpi_polarization.py (private), on torch-psf with or without the model-extension hook (0.7):
no model renders as FourPiPSF, a zero model equals the default, both channel paths agree, the model equals an explicit
Jones calculation, states keep it (as the 'simcode.fourpi_polarization' extension with the hook, else the
'polarization' key), earlier 'polarization' states still load (also through SIMCODE's fourpi_psf), psf.zip files
need the extension (hook only), spline export inherits it and gradients reach its parameters."""
import math

import pytest
import torch

from torch_psf import FourPiPSF, PSF
from torch_psf.spline import to_spline
from simcode.psf import fourpi_polarization as FP
from simcode.psf.fourpi_polarization import PolarizedFourPiPSF

POS = torch.tensor([[0.2, -0.3, 0.1], [-0.5, 0.4, -0.2]])
POL = dict(delta=0.4, axis=(1.2, 0.1), retardance=(0.6, -0.5))
hook = pytest.mark.skipif(not FP.HAS_HOOK, reason='torch-psf without FourPiPSF.channel_field_weights')


def model(cls=PolarizedFourPiPSF, **kw):
    torch.manual_seed(0)
    p = cls(13, device='cpu', z_range=(-0.4, 0.4), **kw)
    with torch.no_grad():
        p.top.zcoef.copy_(0.03 * torch.randn(len(p.zidx)))
        p.bot.zcoef.copy_(0.03 * torch.randn(len(p.zidx)))
    return p


def polarized(**kw):
    return model(**kw).set_polarization(**POL)


def pol_of(p):
    return p.detection if FP.HAS_HOOK else p.polarization


def test_no_model_equals_fourpi():
    p, q = model(), model(FourPiPSF)
    assert pol_of(p) is None and 'polarization' not in p.state() and 'extensions' not in p.state()
    torch.testing.assert_close(p.render(POS), q.render(POS), rtol=0, atol=0)
    assert p.state() == q.state()


def test_zero_model_equals_default():
    p = model()
    ref = p.render(POS)
    p.set_polarization()
    assert isinstance(pol_of(p), FP.FourPiPolarization)
    torch.testing.assert_close(p.render(POS), ref, rtol=0, atol=1e-6)


def test_channel_paths_agree():
    p = polarized()
    shared = p.render(POS).detach()
    per_channel = p(POS, offsets=torch.zeros(len(POS), p.n_channels, 2)).detach()     # the _forward_channels path
    torch.testing.assert_close(per_channel, shared, rtol=0, atol=1e-6 * float(shared.max()))
    assert float((shared - model().render(POS)).abs().max() / shared.max()) > 0.01   # the model does change images


@pytest.mark.parametrize('mirror', ['y', 'x'])
def test_explicit_jones(mirror):
    p = polarized(mirror=mirror)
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
    with torch.no_grad():
        ref = p._channel_pixels(iter(pairs), pixels, energy, Mc, None, False)
        torch.testing.assert_close(p._forward_ref(POS), ref, rtol=0, atol=1e-6 * float(ref.max()))
        per_channel = p(POS, offsets=torch.zeros(len(POS), p.n_channels, 2))
        torch.testing.assert_close(per_channel, p.render(POS), rtol=0, atol=1e-6 * float(ref.max()))


def test_state_roundtrip():
    p = polarized()
    st = p.state()
    assert not any(k.startswith(('polarization.', 'detection.')) for k in st['raw'])
    if FP.HAS_HOOK:
        (e,) = st['extensions']
        assert e['name'] == FP.NAME and e['required'] and e['state']['delta'] == pytest.approx(0.4)
        assert 'polarization' not in st
        q = FourPiPSF.from_state(st, device='cpu', roisize=13, z_range=(-0.4, 0.4))        # plain class: the extension
    else:
        assert st['polarization']['delta'] == pytest.approx(0.4)
        q = PolarizedFourPiPSF.from_state(st, device='cpu', roisize=13, z_range=(-0.4, 0.4))
    with torch.no_grad():
        torch.testing.assert_close(q.render(POS), p.render(POS), rtol=0, atol=1e-7)


def test_earlier_polarization_states_load():
    p = polarized()
    st = {k: v for k, v in model().state().items()}
    st['polarization'] = dict(delta=POL['delta'], axis=list(POL['axis']), retardance=list(POL['retardance']))
    q = PolarizedFourPiPSF.from_state(st, device='cpu', roisize=13, z_range=(-0.4, 0.4))
    with torch.no_grad():
        torch.testing.assert_close(q.render(POS), p.render(POS), rtol=0, atol=1e-6)


def test_simcode_fourpi_psf_dispatch():
    from simcode.psf import fourpi_psf
    st = model().state()
    st['polarization'] = dict(delta=POL['delta'], axis=list(POL['axis']), retardance=list(POL['retardance']))
    q = fourpi_psf(st, device='cpu', roisize=13)
    assert isinstance(q, PolarizedFourPiPSF) and q.polarization is not None
    assert type(fourpi_psf(model(FourPiPSF).state(), device='cpu', roisize=13)) is FourPiPSF
    if FP.HAS_HOOK:     # new states: any FourPiPSF reads the extension
        r = fourpi_psf(polarized().state(), device='cpu', roisize=13)
        assert isinstance(r.detection, FP.FourPiPolarization)


@hook
def test_zip_needs_the_extension(tmp_path):
    from torch_psf import extensions as ext
    from torch_psf.io import save_zip
    p = polarized()
    with torch.no_grad():
        meta = save_zip(tmp_path / 'pol.psf.zip', p)
        assert meta['version'] == '0.7.0'
        q = PSF.load(tmp_path / 'pol.psf.zip', device='cpu')
        torch.testing.assert_close(q.render(POS), p.render(POS), rtol=0, atol=1e-6)
    ext.unregister_extension(FP.NAME)
    try:
        with pytest.raises(ext.ExtensionError, match=FP.NAME):
            PSF.load(tmp_path / 'pol.psf.zip', device='cpu')
    finally:
        ext.register_extension(FP.NAME, FP.load, version=FP.VERSION)


def test_spline_inherits_and_grads():
    p = polarized()
    s = to_spline(p, (-0.3, 0.3), roisize=13, oversample=2, dz_um=0.02)
    pos = POS * torch.tensor([1.0, 1.0, 0.5])
    with torch.no_grad():
        ref = p.render(pos)
        assert float((s.render(pos) - ref).abs().max() / ref.max()) < 5e-3
    p.render(POS).sum().backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in pol_of(p).parameters())


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
def test_read_to_device(tmp_path, device):
    """States (both torch-psf variants) and psf.zip files (with the hook) read to another device render there."""
    p = polarized()
    pos = POS.to(device)
    with torch.no_grad():
        ref = p.render(POS)
        cls = FourPiPSF if FP.HAS_HOOK else PolarizedFourPiPSF
        q = cls.from_state(p.state(), device=device, roisize=13, z_range=(-0.4, 0.4))
        assert next(pol_of(q).parameters()).device.type == torch.device(device).type
        torch.testing.assert_close(q.render(pos).cpu(), ref, rtol=0, atol=1e-5 * float(ref.max()))
        if FP.HAS_HOOK:
            from torch_psf.io import save_zip
            save_zip(tmp_path / 'pol.psf.zip', p)
            z = PSF.load(tmp_path / 'pol.psf.zip', device=device)
            torch.testing.assert_close(z.render(pos).cpu(), ref, rtol=0, atol=1e-5 * float(ref.max()))
