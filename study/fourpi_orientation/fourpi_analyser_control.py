"""Is the 'anisotropic bead' of fourpi_bead_control.py a polarisation-detection mismatch? The FourPiPSF channels detect
pure Ex (pol 0) or Ey (pol 1) of the recombined field. Here channel c detects cos(a_c) Ex + sin(a_c) Ey (an analyser
rotated with respect to the camera axes, the same for both arms after recombination), a_c = (pi / 2 if pol 1 else 0)
+ delta (one global rotation) or + delta_c (per channel). Each variant is fitted to the NPC bead stack together with
the PSF parameters of the calibration (as fourpi_bead_control.py --refit-psf), starting from NPC_f_dxy15, and compared
with the isotropic bead and the free bead tensor (g, mu).

python study/fourpi_orientation/fourpi_analyser_control.py [--iters 1500]
"""
import argparse
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from torch_psf import PSF
from torch_psf.orientation import angles, dipole_M, from_angles

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--work', type=Path, default=Path.home() / 'simcode2/out/4pi')
ap.add_argument('--psf', default=str(Path.home() / 'simcode2/models/fourpi/NPC_f_dxy15.psf.zip'))
ap.add_argument('--iters', type=int, default=1500)
ap.add_argument('--variants', default='delta,per_channel,delta+M')
A = ap.parse_args()
dev = 'cpu'
torch.manual_seed(0)
psf = PSF.load(A.psf, device=dev)
st = json.loads((A.work / 'psf4pi/NPC_f_dxy15.json').read_text())
zc = json.loads((A.work / 'smlm/zcal/zcal_NPC.json').read_text())
D = torch.tensor(np.load(A.work / 'smlm/zcal/zstack_rois_NPC.npy'), device=dev, dtype=torch.float32)
VAR = float(st['args']['var'])
z = torch.tensor(st['z0'] + st['s'] * st['zscale'] * np.asarray(zc['zstage']), device=dev, dtype=torch.float32)
POL = psf.pol.float()
ANG = {'a': None}                                   # analyser angles [C] (rad) used by the patched model, or None


def _forward_ref(self, pos, dipM=None, phi=None, basis=False):
    pixels = self._integrator()
    Et, Eb, energy = self.fields(pos, pixels)
    Mc = None if basis else self._dipole(dipM, len(pos), pos.device, Et.real.dtype)
    if ANG['a'] is None:
        pairs = ((Et[:, :, int(p)], Eb[:, :, int(p)]) for p in self.pol)
    else:
        ca, sa = torch.cos(ANG['a']), torch.sin(ANG['a'])
        pairs = ((ca[c] * Et[:, :, 0] + sa[c] * Et[:, :, 1], ca[c] * Eb[:, :, 0] + sa[c] * Eb[:, :, 1])
                 for c in range(len(self.pol)))
    return self._channel_pixels(pairs, pixels, energy, Mc, phi, basis)


psf._forward_ref = types.MethodType(_forward_ref, psf)
PSF0 = {k: v.detach().clone() for k, v in psf.state_dict().items()}
PSF_PARAMS = [q for q in psf.parameters() if q.requires_grad]


def nll(mu):
    mu = mu.clamp(min=1e-3)
    return ((mu + VAR) - (D + VAR).clamp(min=0) * torch.log(mu + VAR)).sum()


def deviance_half(mu):
    mu = mu.clamp(min=1e-3)
    d = (D + VAR).clamp(min=1e-6)
    return float((d * torch.log(d / (mu + VAR)) - (d - (mu + VAR))).sum())


def fit(M_fn, ang_fn, params, iters):
    psf.load_state_dict(PSF0)
    x = torch.tensor(st['x'], device=dev).requires_grad_(True)
    y = torch.tensor(st['y'], device=dev).requires_grad_(True)
    lN = torch.log(torch.tensor(st['N'], device=dev)).requires_grad_(True)
    lbg = torch.log(torch.tensor(st['bg'], device=dev).clamp(min=1e-3)).requires_grad_(True)
    groups = [dict(params=[x, y], lr=2e-3), dict(params=[lN, lbg], lr=5e-3), dict(params=PSF_PARAMS, lr=3e-3)]
    if params:
        groups.append(dict(params=params, lr=1e-2))
    opt = torch.optim.Adam(groups)

    def model():
        ANG['a'] = None if ang_fn is None else ang_fn()
        return psf(torch.stack([x, y, z], 1), intensity=torch.exp(lN), bg=torch.exp(lbg), dipM=M_fn())

    for it in range(iters):
        opt.zero_grad()
        L = nll(model())
        L.backward()
        opt.step()
    with torch.no_grad():
        mu = model()
    ANG['a'] = None
    return float(nll(mu)), deviance_half(mu)


iso = lambda: torch.eye(3) / 3
L_iso, d_iso = fit(iso, None, [], A.iters)
print(f'isotropic + PSF refit: deviance/2 per px {d_iso / D.numel():.4f}', flush=True)
out = dict(isotropic=dict(nll=L_iso, dev_px=d_iso / D.numel()))
for var in A.variants.split(','):
    delta = torch.zeros((), requires_grad=True)
    dc = torch.zeros(len(POL), requires_grad=True)
    v = from_angles(torch.tensor([90.0]), torch.tensor([0.0]))[0].clone().requires_grad_(True)
    graw = torch.tensor(math.log(0.1 / 0.9), requires_grad=True)
    if var == 'delta':
        r = fit(iso, lambda: POL * math.pi / 2 + delta, [delta], A.iters)
        extra = dict(delta_deg=math.degrees(float(delta)))
    elif var == 'per_channel':
        r = fit(iso, lambda: POL * math.pi / 2 + dc, [dc], A.iters)
        extra = dict(delta_c_deg=[math.degrees(float(t)) for t in dc])
    elif var == 'delta+M':
        r = fit(lambda: dipole_M(v, torch.sigmoid(graw)), lambda: POL * math.pi / 2 + delta, [delta, v, graw], A.iters)
        th, ph = angles(v.detach()[None])
        extra = dict(delta_deg=math.degrees(float(delta)), g=float(torch.sigmoid(graw)), theta=float(th), phi=float(ph))
    else:
        raise ValueError(var)
    L, dv = r
    out[var] = dict(nll=L, dev_px=dv / D.numel(), nll_gain=L_iso - L, **extra)
    print(var, json.dumps(out[var]), flush=True)
(Path(__file__).resolve().parent / 'results').mkdir(exist_ok=True)
(Path(__file__).resolve().parent / 'results/fourpi_analyser_control.json').write_text(json.dumps(out, indent=1))
