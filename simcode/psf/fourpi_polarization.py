"""Polarisation model of the 4Pi detection as a private extension of torch_psf's FourPiPSF (no torch-psf changes).

PolarizedFourPiPSF is a FourPiPSF with an optional FourPiPolarization: both arms' camera-frame fields pass a retarder
J_k = R(axis_k) diag(1, exp(i retardance_k)) R(-axis_k) (k = top, bottom), then channel c detects the component along
its analyser at pol_c * 90 deg + delta:  E_c = (cos a_c, sin a_c) . J_k (E_x, E_y).  Parameters (rad): delta,
axis [2], retardance [2] (top, bottom). Without a polarisation model (the default) it renders exactly as FourPiPSF.

The state is FourPiPSF.state() plus a 'polarization' {delta, axis, retardance} entry; PolarizedFourPiPSF.from_state
reads it back. SIMCODE's fourpi_psf uses this class when a state has that entry (see the dispatch in
simcode/psf/__init__.py).

Caveats (by design: the public format has no polarisation model):
- A psf.zip written from this class carries the 'polarization' entry, but public torch-psf loads it as a plain
  FourPiPSF and ignores it. Store polarised PSFs as SIMCODE state JSON, not psf.zip.
- A FourPiSplinePSF tabulated from this model (to_spline) holds the polarised images. Re-tabulating it from its
  source_state through public torch-psf would drop the polarisation.
- _forward_ref / _forward_channels mirror FourPiPSF's (torch-psf master b4cb41f); the tests compare against an
  explicit Jones calculation and against FourPiPSF with the zero model, so a torch-psf change there shows up as a
  test failure.
"""
import math

import torch
from torch_psf.fourpi import FourPiPSF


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


class PolarizedFourPiPSF(FourPiPSF):
    """FourPiPSF with an optional detection polarisation model (module doc). set_polarization(...) switches it on;
    self.polarization = None switches it off."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.polarization = None

    def set_polarization(self, delta=0.0, axis=(0.0, 0.0), retardance=(0.0, 0.0), trainable=True):
        """Switch on the polarisation model (angles in rad); returns self."""
        self.polarization = FourPiPolarization(delta, axis, retardance, device=self.dev)
        for q in self.polarization.parameters():
            q.requires_grad_(trainable)
        return self

    # ------------------------------------------------------------------ rendering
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
        if getattr(self, 'polarization', None) is None:     # (also while FourPiPSF.__init__ runs)
            return super()._forward_channels(pos_c, dipM, phi, basis)
        B, C, dev = pos_c.shape[0], pos_c.shape[1], pos_c.device
        pos = pos_c[:, 0]
        pu = self.pixel_um
        sh = (pos_c[:, :, :2] - pos[:, None, :2]) * (pos.new_tensor(pu) if isinstance(pu, tuple) else pu)
        pixels = self._integrator()
        top = self._pupil_at_depth(self.top, pos, pixels)
        pb = pos + self.d_bot[None]
        if self.mirror == 'y':      # bottom frame: (x, -y, -z); image flipped in y, E_y negated
            pb = torch.stack([pb[:, 0], -pb[:, 1], -pb[:, 2]], 1)
            sgn_b, sb, flip_dim, neg_pol = torch.tensor([1.0, -1.0, -1.0], device=dev), (1.0, -1.0), -2, 1
        else:                       # (-x, y, -z); flipped in x, E_x negated
            pb = torch.stack([-pb[:, 0], pb[:, 1], -pb[:, 2]], 1)
            sgn_b, sb, flip_dim, neg_pol = torch.tensor([-1.0, 1.0, -1.0], device=dev), (-1.0, 1.0), -1, 0
        bot = self._pupil_at_depth(self.bot, pb, pixels)
        Pt, Pb = (arm.fields.unflatten(1, (3, 2)) for arm in (top, bot))
        Mc = None if basis else self._dipole(dipM, B, dev, Pt.real.dtype)
        w = self.polarization.weights(self.pol).clone()
        w[1, :, neg_pol] = -w[1, :, neg_pol]       # bottom weights in its own frame: camera-frame E_neg_pol = -flip(E)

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

    # ------------------------------------------------------------------ state
    def state(self):
        s = super().state()
        s['raw'] = {k: v for k, v in s['raw'].items() if not k.startswith('polarization.')}
        if self.polarization is not None:
            s['polarization'] = self.polarization.state()
        return s

    @classmethod
    def from_state(cls, s, device=None, roisize=None, z_range=(-0.6, 0.6)):
        p = super().from_state(s, device=device, roisize=roisize, z_range=z_range)
        if s.get('polarization') is not None:
            p.set_polarization(**s['polarization'])
        return p

    def __repr__(self):
        return super().__repr__().replace('FourPiPSF(', 'PolarizedFourPiPSF(', 1) + (
            '' if self.polarization is None else f' + polarization {self.polarization.state()}')
