"""Dipole-resolved 4Pi spline (6 dipole responses per phase component and channel) of a 4Pi PSF state, on SIMCODE's
solve grid (15 px, 4 knots / px, catmull, z -0.6..0.6 in 10 nm, zpad 3), built like simcode.psf.fourpi_knots
(fourpi_psf(state, zmode='emitter').to_spline) with components='dipole'. Check: the isotropic contraction equals
SIMCODE's own table (fourpi_spline) of the same state.
python build_spline.py <state.json> <out.pt>"""
import json, os, sys, time
from pathlib import Path
import torch
ROOT = os.environ.get('SIMCODE_ROOT', str(Path(__file__).resolve().parents[3]))   # the simcode-dev checkout
sys.path.insert(0, ROOT)
from simcode.psf import fourpi_psf, fourpi_spline, fourpi_component, FOURPI_KIND, FOURPI_TABLE_KEYS
st = json.load(open(sys.argv[1]))['psf']
assert not any(st.get(k) for k in FOURPI_TABLE_KEYS), 'state with reg / beta / spline: not handled'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
t0 = time.time()
p = fourpi_psf(st, device=dev, zmode='emitter').eval()
with torch.no_grad():
    T = p.to_spline(15, (-0.6, 0.6), **FOURPI_KIND, oversample=4, dz_um=0.01, zpad=3, chunk=32, components='dipole')
print('dipole spline', tuple(T.knots.shape), f'{time.time() - t0:.0f}s', flush=True)
ref = fourpi_spline(st, 15, z_range=(-0.6, 0.6), device=dev)
g = torch.Generator().manual_seed(0)
pos = torch.cat([torch.rand(64, 2, generator=g) * 4 - 2, torch.rand(64, 1, generator=g) * 1.0 - 0.5], 1).to(dev)
worst = 0.0
with torch.no_grad():
    B = T.spline.evaluate_splines(pos[:, None, None, None, :].expand(-1, 4, 3, 6, -1), T.spline.spline_index.transpose(0, 1), False)  # [n,C,3,6,P,P]
    iso = B[:, :, :, :3].sum(3) / 3                                                  # M = I/3: xx + yy + zz over 3
    for c in range(4):
        for k in range(3):
            r = fourpi_component(ref, k, c, pos)
            worst = max(worst, float((iso[:, c, k] - r).abs().max() / ref_max) if (ref_max := float(fourpi_component(ref, 0, c, pos).max())) else 0)
print(f'isotropic contraction vs SIMCODE table: max |diff| / peak {worst:.2e}', flush=True)
torch.save(dict(knots=T.knots.cpu(), tau=T.tau.cpu(), state=st, source=sys.argv[1], check=worst), sys.argv[2])
