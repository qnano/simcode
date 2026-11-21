"""Refit the 4Pi bead calibration (NPC_f_dxy15) with the detection polarisation model (PolarizedFourPiPSF.set_polarization,
simcode/psf/fourpi_polarization.py:
analyser rotation delta, a retarder per arm) on the full bead z-stack. The bead stays isotropic (the production state
is for single molecules). Start: the calibration, and the polarisation of the even-plane fit of fourpi_jones.py.
Writes <out>/<cell>_pol.json (SIMCODE's psf4pi layout: psf = PolarizedFourPiPSF.state() with its 'polarization' entry,
per-plane x, y, N, bg, deviance). No psf.zip: public torch-psf would load it without the polarisation model.

python study/fourpi_orientation/fourpi_pol_refit.py --cell NPC --device cuda [--iters 3000] [--out ...]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simcode.psf.fourpi_polarization import PolarizedFourPiPSF

START = dict(NPC=dict(delta=56.35, axis=(88.10, -7.44), retardance=(31.03, 42.74)),     # deg, fourpi_jones NPC
             MT=dict(delta=53.72, axis=(79.87, 13.24), retardance=(59.69, 30.27)))

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--cell', default='NPC')
ap.add_argument('--work', type=Path, default=Path.home() / 'simcode2/out/4pi')
ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--device', default='cpu')
ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results/pol_refit')
A = ap.parse_args()
dev = A.device
torch.manual_seed(0)
st = json.loads((A.work / f'psf4pi/{A.cell}_f_dxy15.json').read_text())
zc = json.loads((A.work / f'smlm/zcal/zcal_{A.cell}.json').read_text())
D = torch.tensor(np.load(A.work / f'smlm/zcal/zstack_rois_{A.cell}.npy'), dtype=torch.float32, device=dev)
psf = PolarizedFourPiPSF.from_state(st['psf'], device=dev, roisize=D.shape[-1])
s0 = {k: math.radians(v) if k == 'delta' else tuple(math.radians(t) for t in v) for k, v in START[A.cell].items()}
psf.set_polarization(**s0)
VAR = float(st['args']['var'])
z = torch.tensor(st['z0'] + st['s'] * st['zscale'] * np.asarray(zc['zstage']), dtype=torch.float32, device=dev)
x = torch.tensor(st['x'], device=dev).requires_grad_(True)
y = torch.tensor(st['y'], device=dev).requires_grad_(True)
lN = torch.log(torch.tensor(st['N'], device=dev)).requires_grad_(True)
lbg = torch.log(torch.tensor(st['bg'], device=dev).clamp(min=1e-3)).requires_grad_(True)
pp = list(psf.polarization.parameters())
ps = [q for n, q in psf.named_parameters() if q.requires_grad and not n.startswith('polarization.')]
opt = torch.optim.Adam([dict(params=[x, y], lr=2e-3), dict(params=[lN, lbg], lr=5e-3), dict(params=ps, lr=3e-3),
                        dict(params=pp, lr=5e-3)])


def model():
    return psf(torch.stack([x, y, z], 1), intensity=torch.exp(lN), bg=torch.exp(lbg))


def nll(mu):
    mu = mu.clamp(min=1e-3)
    return ((mu + VAR) - (D + VAR).clamp(min=0) * torch.log(mu + VAR)).sum()


def deviance(mu):
    mu = mu.clamp(min=1e-3)
    d = (D + VAR).clamp(min=1e-6)
    return d * torch.log(d / (mu + VAR)) - (d - (mu + VAR))


for it in range(A.iters):
    opt.zero_grad()
    L = nll(model())
    L.backward()
    opt.step()
    if it % 500 == 0 or it == A.iters - 1:
        print(it, f'NLL {float(L):.1f}', flush=True)
with torch.no_grad():
    mu = model()
    dv = deviance(mu)
pol = psf.polarization.state()
res = dict(args=dict(vars(A), work=str(A.work), out=str(A.out), source=f'{A.cell}_f_dxy15', var=VAR),
           loss=float(nll(mu)), deviance_half=float(dv.sum()), npix=D.numel(),
           dev_slice=dv.sum((1, 2, 3)).tolist(), dev_channel=dv.sum((0, 2, 3)).tolist(),
           deviance_half_production=st['deviance_half'], dev_channel_production=st['dev_channel'],
           zscale=st['zscale'], z0=st['z0'], s=st['s'], drift=[], x=x.tolist(), y=y.tolist(), N=torch.exp(lN).tolist(),
           bg=torch.exp(lbg).tolist(), psf=psf.state(),
           polarization_deg=dict(delta=math.degrees(pol['delta']), axis=[math.degrees(v) for v in pol['axis']],
                                 retardance=[math.degrees(v) for v in pol['retardance']]))
A.out.mkdir(parents=True, exist_ok=True)
(A.out / f'{A.cell}_pol.json').write_text(json.dumps(res, indent=1))
print(f'deviance/2 per px {res["deviance_half"] / D.numel():.4f} (production {st["deviance_half"] / D.numel():.4f}); '
      f'per channel {[round(v / (D.numel() / 4), 3) for v in res["dev_channel"]]} (production '
      f'{[round(v / (D.numel() / 4), 3) for v in st["dev_channel"]]}); gamma {res["psf"]["gamma"]:.3f} '
      f'(production {st["psf"]["gamma"]:.3f}); polarization {json.dumps(res["polarization_deg"])}')
