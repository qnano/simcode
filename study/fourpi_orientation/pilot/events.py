"""Binding events of a 4Pi-SIMCODE table (one file) and their re-cut raw patches.
Linking: rows of consecutive windows within --r px (solved x, y; mutual nearest) form an event. Kept: events of
>= --min-win windows; their interior windows (not the first / last: the molecule is on before and after, so a window
without blinking is assumed) with good == True. Patches: ChannelFront.patches of the production front-end (camera map,
gain, the whole-series registration map) -> img [n, 6, 4, 15, 15] e (float16, as SIMCODE keeps them), doff [n, 4, 2].
python events.py --table .../locs_010.npz --file 10 --out events_010.npz"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
ROOT = os.environ.get('SIMCODE_ROOT', str(Path(__file__).resolve().parents[3]))   # the simcode-dev checkout
sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser()
ap.add_argument('--table', required=True); ap.add_argument('--file', type=int, default=10)
ap.add_argument('--cell', default='NPC'); ap.add_argument('--r', type=float, default=0.6)
ap.add_argument('--min-win', type=int, default=5); ap.add_argument('--out', required=True)
ap.add_argument('--max-windows', type=int, default=60000)
a = ap.parse_args()
L = np.load(a.table)
n = len(L['w']); w = L['w']; X = np.c_[L['x'], L['y']]
nxt = np.full(n, -1); prv = np.full(n, -1)
order = np.argsort(w, kind='stable'); ws = w[order]
starts = np.searchsorted(ws, np.arange(w.max() + 2))
for t in range(w.max()):
    i = order[starts[t]:starts[t + 1]]; j = order[starts[t + 1]:starts[t + 2]]
    if len(i) == 0 or len(j) == 0: continue
    d1, k1 = cKDTree(X[j]).query(X[i], distance_upper_bound=a.r)
    d2, k2 = cKDTree(X[i]).query(X[j], distance_upper_bound=a.r)
    for ii, (d, k) in enumerate(zip(d1, k1)):
        if np.isfinite(d) and k2[k] == ii:
            nxt[i[ii]] = j[k]; prv[j[k]] = i[ii]
ev = np.full(n, -1); pos = np.full(n, -1); length = []
for s in np.nonzero(prv < 0)[0]:
    chain = [s]
    while nxt[chain[-1]] >= 0: chain.append(nxt[chain[-1]])
    e = len(length); length.append(len(chain))
    ev[chain] = e; pos[chain] = np.arange(len(chain))
length = np.array(length); elen = length[ev]
interior = (pos > 0) & (pos < elen - 1)
sel = np.nonzero((elen >= a.min_win) & interior & L['good'])[0]
print(f'{n} rows, {len(length)} events; >= {a.min_win} windows: {int((length >= a.min_win).sum())} events, '
      f'{int(((elen >= a.min_win)).sum())} rows ({(elen >= a.min_win).mean():.3f}); interior good windows {len(sel)}, '
      f'of them kin-flagged {L["kin"][sel].mean():.3f}', flush=True)
if len(sel) > a.max_windows:          # keep the brightest events whole
    eN = np.bincount(ev[sel], L['N'][sel], minlength=len(length))
    keep_ev = np.argsort(-eN)[:1]; tot = 0; ks = []
    cnt = np.bincount(ev[sel], minlength=len(length))
    for e in np.argsort(-eN):
        if tot + cnt[e] > a.max_windows: break
        ks.append(e); tot += cnt[e]
    sel = sel[np.isin(ev[sel], ks)]
    print(f'kept the {len(ks)} brightest events: {len(sel)} windows', flush=True)
sel = sel[np.argsort(w[sel], kind='stable')]
# ---- re-cut the patches
from simcode.setups.fourpi import acquisition
from simcode.setups import get
W4 = os.path.expanduser('~/simcode2/out/4pi')
c = acquisition(a.cell, W4, '/mnt/data/4pi-sf')
c['registration']['mode'] = 'file'; c['registration']['map'] = f'{W4}/smlm/reg/reg_insitu_{a.cell}.json'
S = get(c['setup']); rd = S.reader(c, S.movie_file(c, a.file)); fr = S.front(c, a.file, 'cpu')
T = c['fourpi']['window']; CH = 100                                   # windows per read
img = np.zeros((len(sel), T, 4, fr.P, fr.P), np.float16); doff = np.zeros((len(sel), 4, 2), np.float32)
okall = np.zeros(len(sel), bool); t0 = time.time()
wsel = w[sel]
for w0 in range(0, int(wsel.max()) + 1, CH):
    m = np.nonzero((wsel >= w0) & (wsel < w0 + CH))[0]
    if len(m) == 0: continue
    w1 = min(w0 + CH, int(wsel.max()) + 1)
    with torch.no_grad():
        E = fr.to_e(rd.read(w0 * T, w1 * T))
        im, do, ok = fr.patches(E, torch.tensor(wsel[m] - w0), torch.tensor(L['cy'][sel[m]]), torch.tensor(L['cx'][sel[m]]), window=T)
    img[m] = im.numpy().astype(np.float16); doff[m] = do.numpy(); okall[m] = ok.numpy()
    if (w0 // CH) % 5 == 0: print(f'windows {w1}/{int(wsel.max()) + 1}, {time.time() - t0:.0f}s', flush=True)
keys = ('x', 'y', 'z', 'N', 'bg', 'Phi0', 'cx', 'cy', 'w', 'kin', 'chi2', 'dof', 'sx', 'sy', 'sz', 'Tsum', 'chi2c', 'nn')
np.savez(a.out, row=sel, ev=ev[sel], evpos=pos[sel], evlen=elen[sel], img=img, doff=doff, ok=okall,
         **{k: L[k][sel] for k in keys}, cam=json.dumps(c['camera']), fourpi=json.dumps(c['fourpi']))
print(f'saved {a.out}: {len(sel)} windows of {len(np.unique(ev[sel]))} events, ok {okall.mean():.3f}, {time.time() - t0:.0f}s', flush=True)
