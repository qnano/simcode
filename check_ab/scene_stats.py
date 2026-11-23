"""Statistics of the live scenes that matter for DECODE's scaling (frames, bg map, labelled photons, z)."""
import sys, json, numpy as np
sys.path.insert(0, '.')
from examples.baselines import decode_replay as R
aj, seed, n = sys.argv[1], 20261122, int(sys.argv[2]) if len(sys.argv) > 2 else 64
kind = R.SimLive if 'config' not in json.loads(open(aj).read()) else R.Live
L = kind(aj, seed)
pk = [R.packet(v, 100.0 if kind is R.Live else L.label_min) for v in L.packets(n, seed=seed)]
def q(a, ps=(0, 1, 5, 50, 95, 99, 99.9, 100)): return {f'p{p}': round(float(np.percentile(a, p)), 2) for p in ps}
fr = np.concatenate([p.frames.reshape(-1) for p in pk]); bg = np.concatenate([p.bg.reshape(-1) for p in pk])
ph = np.concatenate([p.photons for p in pk]); z = np.concatenate([np.abs(p.targets[:, 3]) for p in pk])
fb = np.concatenate([p.bg.reshape(len(p.bg), -1).mean(1) for p in pk])
print('packets', n, 'frames shape', pk[0].frames.shape)
print('frames', q(fr)); print('bg map', q(bg)); print('per-frame mean bg', q(fb))
print('photons labelled', 'mean', ph.mean(), 'std', ph.std(), q(ph)); print('|z|', q(z))
