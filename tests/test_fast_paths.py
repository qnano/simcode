"""
Regression tests of the fast helpers of the processing path. Run:  CUDA_VISIBLE_DEVICES=<gpu> python tests/test_fast_paths.py   (or: pytest tests)
  prefetch reader (io/movie.Prefetch): the frames of the background read = the reader's, in plan order and on a miss
  spatial hash (util/spatial_hash.nearest) vs scipy cKDTree
The pattern solve (solve_fast vs solve.solve_emitters) is covered by tests/test_fast_paths_exact.py::test_solve_prefetch and the solve tests.
"""
import pytest
import os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simcode import config
CALIB = config.model('insitu/calib_1809_2_psf3d.json')
_C = {}


def sim_movie():
    """deterministic 2.5 nM-like 120 x 120 chunk (AcquisitionSim windows laid end to end, 240 frames) in ADU"""
    if 'mov' in _C: return _C['mov']
    from simcode.processing.common import load_calib
    from simcode.psf import ArrayMovie            # in-memory ADU stack with the reader interface
    from simcode.simulate.acquisition import AcquisitionSim
    cal = load_calib(CALIB)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1234)
        rs = AcquisitionSim('2.5nM', H=120, W=120, T=6, seed=1234, calib=CALIB)
        o = rs.scene(40)
    fr = o['frames'].reshape(-1, 120, 120).cpu().numpy()
    adu = fr / cal['gain'] + cal['offset'][:120, :120][None]
    _C['mov'] = (ArrayMovie(adu.astype(np.float32)), cal)
    return _C['mov']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_prefetch_reader():
    """Prefetch (background read of the next chunk) returns the same frames as the reader, in plan order and on a miss"""
    from simcode.processing.common import chunk_read_plan
    from simcode.io.movie import Prefetch
    mov, _ = sim_movie()
    plan = chunk_read_plan(mov, [0, 60, 120, 180], 60, mov.n, (5, 5, 110), 5)
    pm = Prefetch(mov, plan)
    for k in plan + [plan[0]]:                      # 4 hits, then 1 miss
        assert np.array_equal(pm.read(*k), mov.read(*k))
    assert pm.stats['hits'] == 4 and pm.stats['misses'] == 1, pm.stats
    print(f'  ok prefetch reader {pm.stats}')


def test_spatial_hash():
    """simcode/util/spatial_hash vs scipy cKDTree (key * 1e4 embedding) on a deterministic point set with duplicates, points
    on cell borders (0.5 px grid, radius 1.0 / 2.0 / 5.0 -> many distances exactly equal to the radius), empty keys and
    keys absent from the points; CPU and (if available) CUDA. Distances / found sets must be identical; nearest
    indices may differ only between equidistant points."""
    from scipy.spatial import cKDTree
    from simcode.util import spatial_hash as SH
    rng = np.random.default_rng(7)
    n = 6000
    k = rng.integers(0, 40, n) * 3; k[k == 30] = 33                     # key 30 empty
    x = rng.integers(0, 60, n) * 0.5; y = rng.integers(0, 60, n) * 0.5
    x[:300] = x[300:600]; y[:300] = y[300:600]; k[:300] = k[300:600]    # exact duplicates
    P = np.c_[x, y, k * 1e4]; t = cKDTree(P)
    qx = np.r_[x, 3.0, 100.0]; qy = np.r_[y, 3.0, -50.0]; qk = np.r_[k, 30, 0]   # + a query in an empty key, one far outside
    devs = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devs:
        kw = dict(device=dev, block_points=1000, cand_cap=2000)        # small blocks / pieces: exercise the chunking
        for r in (1.0, 2.0, 5.0):
            for dt in (0, 6):
                dk, jk = t.query(np.c_[qx, qy, (qk + dt) * 1e4], distance_upper_bound=r)
                dh, jh = SH.nearest(x, y, k, qx, qy, qk + dt, r, **kw)
                assert np.array_equal(dk, dh), f'{dev} r {r} dt {dt}: distances differ'
                mis = np.isfinite(dk) & (jk != jh)
                d2 = lambda j: (qx[mis] - x[j[mis]]) ** 2 + (qy[mis] - y[j[mis]]) ** 2
                assert np.array_equal(d2(jk), d2(jh)), f'{dev} r {r} dt {dt}: index differs at unequal distance'
                assert np.array_equal(jk[~np.isfinite(dk)], jh[~np.isfinite(dh)])
            dd, _ = t.query(P, k=2)
            nh, _ = SH.nearest(x, y, k, x, y, k, r, qself=np.arange(n), **kw)
            assert np.array_equal(np.where(dd[:, 1] < r, dd[:, 1], np.inf), nh), f'{dev} r {r}: nearest-other differs'
    print(f'  ok spatial hash vs cKDTree ({", ".join(devs)}; r 1 / 2 / 5, shifted keys, duplicates, empty keys)')


if __name__ == '__main__':
    for f in (test_prefetch_reader, test_spatial_hash):
        print(f.__name__, flush=True); f()
    print('ALL OK')
