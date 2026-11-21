"""In-plane dipole angle of the fitted events relative to the local NPC ring (radial 0 deg, tangential 90 deg).
Pores: simcode2's recipe (analysis/fourpi/select_curve_npc.find_pores on the classical table of all files, drift-corrected
nm); event positions: the pol table rows (file, window) minus the production DME drift of that window, minus the median
network - classical offset. Event -> nearest pore centre within --rmax nm; angle = |phi - radial direction| folded to [0, 90].
python rings.py --fit fit_pol_800.npz --events events_010_pol.npz --table .../locs_010.npz --file 10 --out rings_pol.json"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
R0 = os.environ.get('SIMCODE_ROOT', str(Path(__file__).resolve().parents[3]))   # the simcode-dev checkout
for p in (R0, f'{R0}/analysis/fourpi', f'{R0}/analysis/paper', f'{R0}/analysis/fourpi_classical', f'{R0}/analysis/fourpi_sim'):
    sys.path.insert(0, p)
import select_curve_npc as SC
from showcase_real_mt import FC, PX, FPF
import showcase_real_mt as SR
ap = argparse.ArgumentParser()
ap.add_argument('--fit', required=True); ap.add_argument('--events', required=True); ap.add_argument('--table', required=True)
ap.add_argument('--file', type=int, default=10); ap.add_argument('--cell', default='NPC')
ap.add_argument('--rmax', type=float, default=90.0); ap.add_argument('--out', required=True)
a = ap.parse_args()
W4 = f'{R0}/out/4pi'; first = 2
Np_ = np.load(f'{W4}/net/net_{a.cell}_v10_all.npz')
mf = Np_['fidx'] == a.file
key = Np_['w'][mf]; uk, inv = np.unique(key, return_inverse=True); cnt = np.bincount(inv)
DR = np.stack([np.bincount(inv, d) / cnt for d in (Np_['x'][mf] - Np_['xd'][mf], Np_['y'][mf] - Np_['yd'][mf])], 1)
def drift(w):
    j = np.clip(np.searchsorted(uk, w), 0, len(uk) - 1); jm = np.clip(j - 1, 0, len(uk) - 1)
    j = np.where(np.abs(uk[jm] - w) < np.abs(uk[j] - w), jm, j); return DR[j]
Z = np.load(f'{W4}/classical/real/cl_{a.cell}_wv_all.npz')
mk = Z['keep'] & np.isfinite(Z['z']) & np.isfinite(Z['xd'])
cl = dict(x=Z['xd'][mk] * PX, y=Z['yd'][mk] * PX, ux=Z['x'][mk] * PX, uy=Z['y'][mk] * PX, f=Z['file_index'][mk], frame=Z['frame'][mk], z=Z['z'][mk] * 1000)
fb = (np.percentile(cl['x'], 0.5), np.percentile(cl['x'], 99.5), np.percentile(cl['y'], 0.5), np.percentile(cl['y'], 99.5))
cl = SC.sub(cl, np.nonzero(SR.inrect(cl['x'], cl['y'], fb))[0])
P = SC.find_pores(cl)
print(f'{len(P)} pores, ring radius median {np.median(P[:, 2]):.1f} nm', flush=True)
# network - classical offset on matched emitters of this file (all good rows of the table)
L = np.load(a.table); s = L['good'] & (L['N'] >= 1000)
dr = drift(L['w'][s]); tx = (L['x'][s] - dr[:, 0]) * PX; ty = (L['y'][s] - dr[:, 1]) * PX
cf = cl['f'] == a.file
K = 1e7; tr = cKDTree(np.c_[cl['ux'][cf], cl['uy'][cf], (cl['frame'][cf] // 6) * K])
d, k = tr.query(np.c_[L['x'][s] * PX, L['y'][s] * PX, ((a.file - first) * FPF + 6 * L['w'][s]) // 6 * K], distance_upper_bound=64.0)
okm = np.isfinite(d)
off = [float(np.median(tx[okm] - cl['x'][cf][k[okm]])), float(np.median(ty[okm] - cl['y'][cf][k[okm]]))]
print(f'offset to classical {np.round(off, 1)} nm from {int(okm.sum())} matches', flush=True)
F = np.load(a.fit); E = np.load(a.events)
# event position: mean over its interior windows of the drift-corrected table position
ev = E['ev']; sel = np.isin(ev, F['ev'])
drw = drift(E['w'][sel]); ex = (E['x'][sel] - drw[:, 0]) * PX - off[0]; ey = (E['y'][sel] - drw[:, 1]) * PX - off[1]
ix = np.searchsorted(F['ev'], ev[sel]); n = len(F['ev'])
X = np.bincount(ix, ex, minlength=n) / np.bincount(ix, minlength=n); Y = np.bincount(ix, ey, minlength=n) / np.bincount(ix, minlength=n)
dd, pid = cKDTree(P[:, :2]).query(np.c_[X, Y], distance_upper_bound=a.rmax)
has = np.isfinite(dd); pid = np.where(has, pid, 0)
rad = np.degrees(np.arctan2(Y - P[pid, 1], X - P[pid, 0]))
res = dict(n_events=n, n_on_pore=int(has.sum()), pores=len(P), offset_nm=off, rmax=a.rmax)
out = dict(ev=F['ev'], has=has, r_nm=np.where(has, dd, np.nan), radial_deg=rad)
for tag in ('', '_sim'):
    if 'phi' + tag not in F.files: continue
    rel = np.abs(((F['phi' + tag] - rad) + 90) % 180 - 90)          # axis angle vs radial, [0, 90]
    out['rel' + tag] = rel
    th = F['theta' + tag]; g = F['g' + tag]
    for nm, m in (('all', has), ('inplane_g', has & (th > 50) & (g > 0.15))):
        h = np.histogram(rel[m], bins=[0, 15, 30, 45, 60, 75, 90])[0]
        res[f'rel_hist{tag}_{nm}'] = h.tolist(); res[f'rel_mean{tag}_{nm}'] = float(rel[m].mean()) if m.any() else None
        res[f'n{tag}_{nm}'] = int(m.sum())
    # camera-frame axis distribution (a systematic would show a preferred camera direction)
    ph = F['phi' + tag] % 180; m = has & (th > 50)
    res[f'phi_cam_hist{tag}'] = np.histogram(ph[m], bins=np.arange(0, 181, 15))[0].tolist()
    res[f'phi_cam_R{tag}'] = float(np.abs(np.mean(np.exp(2j * np.radians(ph[m])))))
json.dump(res, open(a.out, 'w'), indent=1); np.savez(a.out.replace('.json', '.npz'), **out)
print(json.dumps(res, indent=1))
