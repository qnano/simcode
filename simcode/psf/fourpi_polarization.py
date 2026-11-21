"""Polarisation model of the 4Pi detection: a private extension of torch_psf's FourPiPSF.

Both arms' camera-frame fields pass a retarder J_k = R(axis_k) diag(1, exp(i retardance_k)) R(-axis_k)
(k = top, bottom), then channel c detects the component along its analyser at pol_c * 90 deg + delta:
E_c = (cos a_c, sin a_c) . J_k (E_x, E_y). Parameters (rad): delta, axis [2], retardance [2] (top, bottom).

With torch-psf's model extensions (format 0.7: FourPiPSF.channel_field_weights / FourPiPSF.detection and
torch_psf.extensions), this module is the extension 'simcode.fourpi_polarization' (version 1):
- set_polarization(psf, ...) attaches a FourPiPolarization as psf.detection;
- states and psf.zip files store it as an extensions entry;
- any FourPiPSF.from_state / PSF.load restores it once this module is imported, or through the entry point
  [project.entry-points."torch_psf.extensions"] "simcode.fourpi_polarization" = "simcode.psf.fourpi_polarization:load"
  in pyproject.toml.
Without the extension installed, public torch-psf refuses such files (required extension) instead of silently
dropping the polarisation.

PolarizedFourPiPSF is kept for compatibility. It reads the earlier state key 'polarization' (states written before
the extension, e.g. NPC_pol.json), and has .set_polarization() and .polarization.

On a torch-psf without the hook (before 0.7, e.g. SIMCODE's pin 272eb24) it falls back to overriding
FourPiPSF._forward_ref / _forward_channels. States then keep the 'polarization' key, and psf.zip files are not
protected: public torch-psf would load them as a plain FourPiPSF.
"""
import math

import torch
from torch_psf.fourpi import FourPiPSF

NAME, VERSION = 'simcode.fourpi_polarization', 1
HAS_HOOK = hasattr(FourPiPSF, 'channel_field_weights')
if HAS_HOOK:
    from torch_psf import extensions as _ext


def _list(t):
    return t.detach().cpu().reshape(-1).tolist()


class FourPiPolarization(torch.nn.Module):
    """Retarder per arm + analyser rotation (module doc). weights(pol) -> complex [2 (arm), C, 2 (E_x, E_y)]."""

    def __init__(self, delta=0.0, axis=(0.0, 0.0), retardance=(0.0, 0.0), device=None):
        super().__init__()
        f = lambda v: torch.nn.Parameter(torch.as_tensor(v, dtype=torch.float32, device=device).clone())
        self.delta, self.axis, self.retardance = f(float(delta)), f(list(axis)), f(list(retardance))

    def weights(self, pol):
        """Complex channel weights [2 (arm), C, 2 (E_x, E_y)] in the camera frame: w_kc = a_c^T J_k."""
        a = pol.to(self.delta.dtype) * (math.pi / 2) + self.delta
        an = torch.stack([torch.cos(a), torch.sin(a)], -1).to(torch.complex64)       # [C, 2]
        c, s_ = torch.cos(self.axis), torch.sin(self.axis)
        R = torch.stack([torch.stack([c, -s_], -1), torch.stack([s_, c], -1)], -2).to(torch.complex64)   # [2, 2, 2]
        D = torch.zeros(2, 2, 2, dtype=torch.complex64, device=a.device)
        D[:, 0, 0] = 1
        D[:, 1, 1] = torch.exp(1j * self.retardance.to(torch.complex64))
        J = R @ D @ R.transpose(-1, -2)                                                # [2, 2, 2]
        return torch.einsum('ci,kij->kcj', an, J)

    def state(self):
        return dict(delta=float(self.delta.detach()), axis=_list(self.axis), retardance=_list(self.retardance))

    def extension_entry(self):
        return _ext.entry(NAME, self.state(), version=VERSION, required=True)


def set_polarization(psf, delta=0.0, axis=(0.0, 0.0), retardance=(0.0, 0.0), trainable=True):
    """Attach the polarisation model to a FourPiPSF (angles in rad); returns psf. psf.detection = None removes it."""
    pol = FourPiPolarization(delta, axis, retardance, device=psf.dev)
    for q in pol.parameters():
        q.requires_grad_(trainable)
    if HAS_HOOK:
        psf.detection = pol
    elif isinstance(psf, PolarizedFourPiPSF):
        psf.polarization = pol
    else:
        raise TypeError('this torch-psf has no FourPiPSF.channel_field_weights hook: use PolarizedFourPiPSF')
    return psf


def load(model, state, version):
    """torch_psf.extensions loader of 'simcode.fourpi_polarization'."""
    return set_polarization(model, **state)


load.extension_version = VERSION
if HAS_HOOK:
    _ext.register_extension(NAME, load, version=VERSION)


class PolarizedFourPiPSF(FourPiPSF):
    """FourPiPSF with .set_polarization() / .polarization, and from_state reading the earlier 'polarization' key
    (module doc). With the torch-psf hook, the model lives in self.detection."""

    def set_polarization(self, delta=0.0, axis=(0.0, 0.0), retardance=(0.0, 0.0), trainable=True):
        return set_polarization(self, delta, axis, retardance, trainable)

    @classmethod
    def from_state(cls, s, device=None, roisize=None, z_range=(-0.6, 0.6)):
        legacy = s.get('polarization')
        if legacy is not None:
            s = {k: v for k, v in s.items() if k != 'polarization'}
        p = super().from_state(s, device=device, roisize=roisize, z_range=z_range)
        if legacy is not None:
            p.set_polarization(**legacy)
        return p

    if HAS_HOOK:
        @property
        def polarization(self):
            return self.detection

    else:      # torch-psf without the hook: the earlier implementation (overrides of the two render paths)
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.polarization = None

        def _forward_ref(self, pos, dipM=None, phi=None, basis=False):
            if getattr(self, 'polarization', None) is None:     # (also while FourPiPSF.__init__ runs)
                return super()._forward_ref(pos, dipM, phi, basis)
            pixels = self._integrator()
            Et, Eb, energy = self.fields(pos, pixels)
            Mc = None if basis else self._dipole(dipM, len(pos), pos.device, Et.real.dtype)
            w = self.polarization.weights(self.pol)
            pairs = ((torch.einsum('j,bdjuv->bduv', w[0, c], Et), torch.einsum('j,bdjuv->bduv', w[1, c], Eb))
                     for c in range(len(self.pol)))
            return self._channel_pixels(pairs, pixels, energy, Mc, phi, basis)

        def _forward_channels(self, pos_c, dipM=None, phi=None, basis=False):
            if getattr(self, 'polarization', None) is None:
                return super()._forward_channels(pos_c, dipM, phi, basis)
            B, C, dev = pos_c.shape[0], pos_c.shape[1], pos_c.device
            pos = pos_c[:, 0]
            pu = self.pixel_um
            sh = (pos_c[:, :, :2] - pos[:, None, :2]) * (pos.new_tensor(pu) if isinstance(pu, tuple) else pu)
            pixels = self._integrator()
            top = self._pupil_at_depth(self.top, pos, pixels)
            pb = pos + self.d_bot[None]
            if self.mirror == 'y':
                pb = torch.stack([pb[:, 0], -pb[:, 1], -pb[:, 2]], 1)
                sgn_b, sb, flip_dim, neg_pol = torch.tensor([1.0, -1.0, -1.0], device=dev), (1.0, -1.0), -2, 1
            else:
                pb = torch.stack([-pb[:, 0], pb[:, 1], -pb[:, 2]], 1)
                sgn_b, sb, flip_dim, neg_pol = torch.tensor([-1.0, 1.0, -1.0], device=dev), (-1.0, 1.0), -1, 0
            bot = self._pupil_at_depth(self.bot, pb, pixels)
            Pt, Pb = (arm.fields.unflatten(1, (3, 2)) for arm in (top, bot))
            Mc = None if basis else self._dipole(dipM, B, dev, Pt.real.dtype)
            w = self.polarization.weights(self.pol).clone()
            w[1, :, neg_pol] = -w[1, :, neg_pol]

            def channel_fields():
                for c in range(C):
                    sx, sy = sh[:, c, 0, None, None], sh[:, c, 1, None, None]
                    rt = torch.exp(-1j * (top.kx * sx + top.ky * sy))[:, None]
                    rb = torch.exp(-1j * (bot.kx * (sb[0] * sx) + bot.ky * (sb[1] * sy)))[:, None]
                    et = top.image_fields(torch.einsum('j,bdjuv->bduv', w[0, c], Pt) * rt) * top.amplitude_scale
                    eb = bot.image_fields(torch.einsum('j,bdjuv->bduv', w[1, c], Pb) * rb) * bot.amplitude_scale
                    eb = eb * sgn_b.to(eb.real.dtype)[None, :, None, None]
                    yield et, torch.flip(eb, dims=[flip_dim])

            return self._channel_pixels(channel_fields(), pixels, top.energy, Mc, phi, basis)

        def state(self):
            s = super().state()
            s['raw'] = {k: v for k, v in s['raw'].items() if not k.startswith('polarization.')}
            if self.polarization is not None:
                s['polarization'] = self.polarization.state()
            return s
