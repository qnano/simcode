import sys, json
sys.path.insert(0, '/mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261'); sys.path.insert(0, '/home/jc/decode2')
from pathlib import Path
import numpy as np
from examples.baselines import decode_replay as R
S = R.SimLive(Path(sys.argv[1]), 20261122, 16, size=40, halo=0)
q = [1, 5, 25, 50, 75, 95, 99]
px, fm, ph, fr = [], [], [], []
for it in S.packets(12, seed=20261122):
    b = it['bg'][:, 1]                       # centre 6-sum bg map (photoelectrons / px / 6-sum)
    px.append(b.ravel()[::5]); fm.append(b.mean((1, 2)))
    p = it['gt_phot'][:, 1][it['gt_label']]; ph.append(p)
    fr.append(it['frames'][:, 1].ravel()[::5])
f = lambda v: dict(zip(q, np.percentile(np.concatenate(v), q).round(2)))
print('RECIPE (SimLive 40x40, 12 batches x 16 scenes) bg per 6-sum: per-pixel', f(px)); print('per-scene mean', f(fm))
print('frame px (centre sum) quantiles', f(fr))
P = np.concatenate(ph); print('label photons quantiles (1,5,25,50,75,95,99,99.9,max)', np.percentile(P, [1,5,25,50,75,95,99,99.9,100]).round(0), 'mean', P.mean().round(0), 'sd', P.std().round(0), 'n', len(P), 'labels per scene', len(P)/(12*16))
