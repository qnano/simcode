"""Polarisation model of the 4Pi detection as Jones matrices (study model; FourPiPSF detects pure Ex / Ey per channel).

Both arms' fields reach the analysers in the camera frame (FourPiPSF.fields). Here arm k first passes a retarder
J_k = R(theta_k) diag(1, exp(i rho_k)) R(-theta_k) (retardance rho_k, fast axis theta_k; theta = rho = 0: identity),
then channel c detects the field component along its analyser at angle a_c = pol_c 90 deg + delta (+ delta_c):
    E_c,k = (cos a_c, sin a_c) . J_k (E_x, E_y)_k,
and the two arms interfere as in FourPiPSF._channel_pixels (channel phases, arm ratio, coherence). A retarder aligned
with the analysers only shifts the channel phases (already free); a misaligned one mixes Ex and Ey.

Fit on the bead z-stack with the calibration's PSF parameters, per-plane x, y, N, bg; held-out check: fit on the even
planes, score the odd planes with all global terms fixed (only per-plane x, y, N, bg refitted).

python study/fourpi_orientation/fourpi_jones.py --cell NPC [--iters 1500] [--variants ...]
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
from torch_psf.fourpi import FourPiPSF
from torch_psf.orientation import angles, dipole_M, from_angles

VARIANTS = {   # name: (fit delta, fit per-channel delta_c, retarder arms, bead tensor)
    'base': (False, False, (), False),
    'delta': (True, False, (), False),
    'jones_top': (True, False, ('top',), False),
    'jones_both': (True, False, ('top', 'bot'), False),
    'jones_both_dc': (True, True, ('top', 'bot'), False),
    'jones_both+M': (True, False, ('top', 'bot'), True),
    'M': (False, False, (), True),
}


class Pol(torch.nn.Module):
    """Polarisation terms: delta, delta_c [C], (theta, rho) per arm."""

    def __init__(self, C):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros(()))
        self.delta_c = torch.nn.Parameter(torch.zeros(C))
        self.ret = torch.nn.Parameter(torch.zeros(2, 2))            # [arm (top, bot), (theta, rho)]
        self.use = dict(delta=False, delta_c=False, arms=())

    def analyser(self, pol):
        a = pol.float() * math.pi / 2
        if self.use['delta']:
            a = a + self.delta
        if self.use['delta_c']:
            a = a + self.delta_c
        return a

    def jones(self, k):
        th, rho = self.ret[k, 0], self.ret[k, 1]
        c, s = torch.cos(th), torch.sin(th)
        R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(torch.complex64)
        Dg = torch.diag(torch.stack([torch.ones((), dtype=torch.complex64), torch.exp(1j * rho.to(torch.complex64))]))
        return R @ Dg @ R.T


def install(psf, pol):
    """Patch psf._forward_ref (single position, no channel offsets) to use the polarisation model `pol`."""
    def _forward_ref(self, pos, dipM=None, phi=None, basis=False):
        pixels = self._integrator()
        Et, Eb, energy = self.fields(pos, pixels)
        Mc = None if basis else self._dipole(dipM, len(pos), pos.device, Et.real.dtype)
        for k, name in enumerate(('top', 'bot')):
            if name in pol.use['arms']:
                J = pol.jones(k)
                E = Et if k == 0 else Eb
                E = torch.einsum('ij,bdjuv->bdiuv', J, E)
                if k == 0:
                    Et = E
                else:
                    Eb = E
        a = pol.analyser(self.pol)
        ca, sa = torch.cos(a), torch.sin(a)
        pairs = ((ca[c] * Et[:, :, 0] + sa[c] * Et[:, :, 1], ca[c] * Eb[:, :, 0] + sa[c] * Eb[:, :, 1])
                 for c in range(len(self.pol)))
        return self._channel_pixels(pairs, pixels, energy, Mc, phi, basis)
    psf._forward_ref = types.MethodType(_forward_ref, psf)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cell', default='NPC')
    ap.add_argument('--work', type=Path, default=Path.home() / 'simcode2/out/4pi')
    ap.add_argument('--iters', type=int, default=1500)
    ap.add_argument('--heldout-iters', type=int, default=400)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--tag', default='')
    A = ap.parse_args()
    torch.set_num_threads(A.threads)
    dev = A.device
    torch.set_default_device(dev)
    torch.manual_seed(0)
    st = json.loads((A.work / f'psf4pi/{A.cell}_f_dxy15.json').read_text())
    zc = json.loads((A.work / f'smlm/zcal/zcal_{A.cell}.json').read_text())
    D_all = torch.tensor(np.load(A.work / f'smlm/zcal/zstack_rois_{A.cell}.npy'), dtype=torch.float32, device=dev)
    K = D_all.shape[0]
    psf = FourPiPSF.from_state(st['psf'], device=dev, roisize=D_all.shape[-1])
    VAR = float(st['args']['var'])
    z_all = torch.tensor(st['z0'] + st['s'] * st['zscale'] * np.asarray(zc['zstage']), dtype=torch.float32)
    pol = Pol(psf.n_channels)
    install(psf, pol)
    PSF0 = {k: v.detach().clone() for k, v in psf.state_dict().items()}
    PSF_PARAMS = [q for q in psf.parameters() if q.requires_grad]
    train = torch.arange(K) % 2 == 0

    def nll(mu, D):
        mu = mu.clamp(min=1e-3)
        return ((mu + VAR) - (D + VAR).clamp(min=0) * torch.log(mu + VAR)).sum()

    def dev_half(mu, D):
        mu = mu.clamp(min=1e-3)
        d = (D + VAR).clamp(min=1e-6)
        return float((d * torch.log(d / (mu + VAR)) - (d - (mu + VAR))).sum())

    def per_plane(sel):
        x = torch.tensor(st['x'])[sel].clone().requires_grad_(True)
        y = torch.tensor(st['y'])[sel].clone().requires_grad_(True)
        lN = torch.log(torch.tensor(st['N'])[sel]).clone().requires_grad_(True)
        lbg = torch.log(torch.tensor(st['bg'])[sel].clamp(min=1e-3)).clone().requires_grad_(True)
        return x, y, lN, lbg

    def run(sel, globals_, M_fn, iters):
        x, y, lN, lbg = per_plane(sel)
        D, z = D_all[sel], z_all[sel]
        groups = [dict(params=[x, y], lr=2e-3), dict(params=[lN, lbg], lr=5e-3)] + globals_
        opt = torch.optim.Adam(groups)

        def model():
            return psf(torch.stack([x, y, z], 1), intensity=torch.exp(lN), bg=torch.exp(lbg), dipM=M_fn())
        for it in range(iters):
            opt.zero_grad()
            L = nll(model(), D)
            L.backward()
            opt.step()
        with torch.no_grad():
            mu = model()
        return float(nll(mu, D)), dev_half(mu, D) / D.numel()

    out = {}
    for name in A.variants.split(','):
        fd, fdc, arms, fM = VARIANTS[name]
        psf.load_state_dict(PSF0)
        with torch.no_grad():
            pol.delta.zero_(); pol.delta_c.zero_(); pol.ret.zero_()
            pol.ret[:, 0] = 0.3                                     # a start off the axis (the axis is free)
            pol.ret[:, 1] = 0.3                                     # and off zero retardance (a saddle in the axis)
        for q in pol.parameters():                                  # (the held-out step of the last variant froze them)
            q.requires_grad_(True)
        pol.use = dict(delta=fd, delta_c=fdc, arms=arms)
        v = from_angles(torch.tensor([90.0]), torch.tensor([0.0]))[0].clone().requires_grad_(True)
        graw = torch.tensor(math.log(0.1 / 0.9), requires_grad=True)
        M_fn = (lambda: dipole_M(v, torch.sigmoid(graw))) if fM else (lambda: torch.eye(3, device=dev) / 3)
        pp = ([pol.delta] if fd else []) + ([pol.delta_c] if fdc else []) + ([pol.ret] if arms else [])
        for q in PSF_PARAMS:
            q.requires_grad_(True)
        g = [dict(params=PSF_PARAMS, lr=3e-3)] + ([dict(params=pp, lr=1e-2)] if pp else []) + \
            ([dict(params=[v, graw], lr=1e-2)] if fM else [])
        L_tr, d_tr = run(train, g, M_fn, A.iters)
        for q in PSF_PARAMS + pp + [v, graw]:
            q.requires_grad_(False)
        L_ho, d_ho = run(~train, [], M_fn, A.heldout_iters)            # held out: global terms fixed
        r = dict(train_nll=L_tr, train_dev_px=d_tr, heldout_nll=L_ho, heldout_dev_px=d_ho,
                 delta_deg=math.degrees(float(pol.delta)) if fd else None,
                 delta_c_deg=[math.degrees(float(t)) for t in pol.delta_c] if fdc else None,
                 retarders={a: dict(axis_deg=math.degrees(float(pol.ret[k, 0])), retardance_deg=math.degrees(float(pol.ret[k, 1])))
                            for k, a in enumerate(('top', 'bot')) if a in arms},
                 gamma=float(psf.gamma), phi_deg=[math.degrees(float(t)) % 360 for t in psf.phi])
        if fM:
            th, ph = angles(v.detach()[None])
            r.update(g=float(torch.sigmoid(graw)), theta=float(th), phi=float(ph))
        out[name] = r
        print(name, json.dumps(r), flush=True)
    base = out.get('base')
    if base:
        print('\nheld-out NLL gain over base (odd planes, global terms from the even planes):')
        for k, r in out.items():
            print(f'  {k:16s} {base["heldout_nll"] - r["heldout_nll"]:10.1f}   held-out deviance/2 per px {r["heldout_dev_px"]:.4f}')
    res = Path(__file__).resolve().parent / 'results'
    res.mkdir(exist_ok=True)
    (res / f'fourpi_jones_{A.cell}{A.tag}.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
