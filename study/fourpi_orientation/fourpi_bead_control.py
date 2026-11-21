"""Systematics control for 4Pi orientation fits: the NPC bead z-stack (61 planes x 4 channels, a bead = isotropic
emitter, g = 0) refitted with a free emission tensor M = (1 - g) I / 3 + g mu mu^T shared by all planes, with the
bead-calibrated FourPiPSF (NPC_f_dxy15) held fixed. Per plane x, y, photons, background per channel are refitted; z
from the calibration (z0 + s zscale z_stage). Any g > 0 found here is PSF-model mismatch that an orientation fit
would report as order: the floor for the single-molecule g.

Data (SIMCODE work folder, read only): smlm/zcal/zstack_rois_NPC.npy [61, 4, 21, 21] e, psf4pi/NPC_f_dxy15.json.
python study/fourpi_orientation/fourpi_bead_control.py [--work ~/simcode2/out/4pi] [--iters 400]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from torch_psf import PSF
from torch_psf.orientation import angles, dipole_M, from_angles

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--work', type=Path, default=Path.home() / 'simcode2/out/4pi')
ap.add_argument('--psf', default=str(Path.home() / 'simcode2/models/fourpi/NPC_f_dxy15.psf.zip'))
ap.add_argument('--iters', type=int, default=400)
ap.add_argument('--device', default='cpu')
ap.add_argument('--refit-psf', action='store_true', help='also refit the PSF parameters of the calibration '
                '(Zernikes, channel phases / transmissions, arm ratio, coherence, bottom-arm offset, blur)')
ap.add_argument('--starts', default='0,0;90,0;90,90;45,45')
A = ap.parse_args()
dev = A.device
torch.manual_seed(0)
psf = PSF.load(A.psf, device=dev)
st = json.loads((A.work / 'psf4pi/NPC_f_dxy15.json').read_text())
zc = json.loads((A.work / 'smlm/zcal/zcal_NPC.json').read_text())
D = torch.tensor(np.load(A.work / 'smlm/zcal/zstack_rois_NPC.npy'), device=dev, dtype=torch.float32)   # [K, 4, R, R]
K = D.shape[0]
VAR = float(st['args']['var'])
z = torch.tensor(st['z0'] + st['s'] * st['zscale'] * np.asarray(zc['zstage']), device=dev, dtype=torch.float32)


def nll(mu):
    mu = mu.clamp(min=1e-3)
    return ((mu + VAR) - (D + VAR).clamp(min=0) * torch.log(mu + VAR)).sum()


def deviance_half(mu):
    mu = mu.clamp(min=1e-3)
    d = (D + VAR).clamp(min=1e-6)
    return float((d * torch.log(d / (mu + VAR)) - (d - (mu + VAR))).sum())


PSF0 = {k: v.detach().clone() for k, v in psf.state_dict().items()}
PSF_PARAMS = [q for q in psf.parameters() if q.requires_grad]


def fit(M_fn, params, iters, lr=1e-2):
    psf.load_state_dict(PSF0)                      # every fit starts from the calibration
    for q in PSF_PARAMS:
        q.requires_grad_(A.refit_psf)
    x = torch.tensor(st['x'], device=dev).requires_grad_(True)
    y = torch.tensor(st['y'], device=dev).requires_grad_(True)
    lN = torch.log(torch.tensor(st['N'], device=dev)).requires_grad_(True)
    lbg = torch.log(torch.tensor(st['bg'], device=dev).clamp(min=1e-3)).requires_grad_(True)
    groups = [dict(params=[x, y], lr=2e-3), dict(params=[lN, lbg], lr=5e-3)]
    if params:
        groups.append(dict(params=params, lr=lr))
    if A.refit_psf:
        groups.append(dict(params=PSF_PARAMS, lr=3e-3))
    opt = torch.optim.Adam(groups)

    def model():
        pos = torch.stack([x, y, z], 1)
        return psf(pos, intensity=torch.exp(lN), bg=torch.exp(lbg), dipM=M_fn())

    for it in range(iters):
        opt.zero_grad()
        L = nll(model())
        L.backward()
        opt.step()
    with torch.no_grad():
        mu = model()
    return float(nll(mu)), deviance_half(mu)


iso = lambda: torch.eye(3, device=dev) / 3
with torch.no_grad():
    pos = torch.stack([torch.tensor(st['x'], device=dev), torch.tensor(st['y'], device=dev), z], 1)
    mu0 = psf(pos, intensity=torch.tensor(st['N'], device=dev), bg=torch.tensor(st['bg'], device=dev))
print(f'stored state: deviance/2 {deviance_half(mu0):.0f} (file {st["deviance_half"]:.0f}), per px '
      f'{deviance_half(mu0) / D.numel():.3f}', flush=True)
L_iso, dev_iso = fit(iso, [], A.iters)
print(f'isotropic refit: NLL {L_iso:.1f}, deviance/2 per px {dev_iso / D.numel():.4f}', flush=True)
out = dict(isotropic=dict(nll=L_iso, deviance_half=dev_iso), starts=[])
best = None
for th0, ph0 in (tuple(float(v) for v in s.split(',')) for s in A.starts.split(';')):
    v = from_angles(torch.tensor([float(th0)]), torch.tensor([float(ph0)]))[0].to(dev).clone().requires_grad_(True)
    graw = torch.tensor(math.log(0.1 / 0.9), device=dev, requires_grad=True)       # g = sigmoid(graw), start 0.1
    L, dv = fit(lambda: dipole_M(v, torch.sigmoid(graw)), [v, graw], A.iters)
    th, ph = angles(v.detach()[None])
    r = dict(start=[th0, ph0], nll=L, deviance_half=dv, g=float(torch.sigmoid(graw)), theta=float(th), phi=float(ph),
             dnll=L_iso - L)
    out['starts'].append(r)
    print(f'start theta {th0} phi {ph0}: g {r["g"]:.4f} theta {r["theta"]:.1f} phi {r["phi"]:.1f}  NLL gain '
          f'{r["dnll"]:.1f}  deviance/2 per px {dv / D.numel():.4f}', flush=True)
    if best is None or L < best['nll']:
        best = r
print(f'best: g {best["g"]:.4f} (theta {best["theta"]:.1f}, phi {best["phi"]:.1f}), NLL gain over isotropic '
      f'{best["dnll"]:.1f} for 3 extra parameters')
out['best'] = best
(Path(__file__).resolve().parent / 'results').mkdir(exist_ok=True)
name = 'fourpi_bead_control' + ('_refit' if A.refit_psf else '') + '.json'
(Path(__file__).resolve().parent / 'results' / name).write_text(json.dumps(out, indent=1))
