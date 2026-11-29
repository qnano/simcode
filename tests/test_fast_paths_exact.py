"""Bitwise checks on small chunks; no checkpoints or Triton needed (2026-11-21)."""
import pytest
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simcode.detector.select import select_subpixel


def same(a, b):
    if torch.is_tensor(a): a = a.detach().cpu().numpy()
    if torch.is_tensor(b): b = b.detach().cpu().numpy()
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_nms_bits():
    """Tied scores, threshold failures and chains of suppressing neighbours across rows and image borders."""
    torch.manual_seed(71)
    lg = torch.randint(-2, 5, (3, 17, 23), device='cuda').float()
    dxy = torch.randn(3, 2, 17, 23, device='cuda').clamp(-1.5, 1.5)
    for iters in (0, 1, 2, 4):
        ref = select_subpixel(lg, dxy, 110, p_min=0.2, iters=iters)
        got = select_subpixel(lg, dxy, 110, p_min=0.2, iters=iters, fixed_iterations=True)
        for k in ref: same(ref[k], got[k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_column_copies():
    """Chunk-wide host copies preserve strided views, special float values, flags and integer links."""
    x = torch.tensor([float('nan'), -0., -float('inf'), 2.], device='cuda').repeat(3, 1).T
    src = dict(x=x, b=x > 0, j=torch.arange(12, device='cuda')[::2], h=x.half())
    from simcode.processing.pattern_solve import _np
    host = _np(src)
    for k, v in src.items():
        same(host[k], (v.float() if v.is_floating_point() else v).cpu().numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_link_distances():
    from simcode.util.spatial_hash import nearest
    p = np.array([2., 2., 4., 4.])
    q = np.array([2., 3., 9.])
    for dev in ('cpu', 'cuda'):
        stats = {}
        d, j = nearest(p, p*0, p*0, q, q*0, q*0, 1.5, device=dev, stats=stats, cand_cap=2)
        same(d, np.array([0., 1., np.inf]))
        same(j, np.array([0, 0, len(p)], np.int64))
        assert stats['ties'] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_solve_prefetch():
    from simcode.processing.run_uncalibrated import _solve_chunks
    from simcode.processing.pattern_solve import run_chunk_pattern_solve
    from simcode.io.work import Units
    pat = torch.load(os.path.join(os.path.dirname(__file__), 'data', 'pattern_est_1809_2.pt'), weights_only=False)
    cal = dict(prior_off=[0.02, -0.01], box=1.5, mix_T=1., cmult=0.)
    p = np.array([0.5, 0.7], np.float32)
    r = dict(X0=2, Y0=3, out=p>0.6, wstart=np.array([3, 6]), frame=p+5, p=p, phot=p*100,
             I=np.tile(p[:, None]*30, (1, 6)), L=np.tile(np.eye(6, dtype=np.float32), (2, 1, 1)),
             C=np.zeros((2, 6, 2), np.float32), x=p+5, y=p+8, x_det=p+5, y_det=p+8, sx=p, sy=p, z=p, sz=p,
             bzx=p, bzy=-p, bg=p, phot_t=p)
    info = dict(X0=2, Y0=3)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as path:
        for f0 in (0, 12):
            np.savez(os.path.join(path, f'pass1_{f0}.npz'), **dict(r, out=r['out'] & (f0 == 0)))
        for claim in (False, True):
            units = Units(path, 'solve', claim=claim, title=False)
            seen = []
            for f0, subset in _solve_chunks(units, [0, 12]):
                with np.load(os.path.join(path, f'pass1_{f0}.npz')) as saved:
                    full = dict(saved)
                a = run_chunk_pattern_solve(full, info, pat, cal, compile='off')
                b = run_chunk_pattern_solve(subset, info, pat, cal, compile='off')
                assert a.keys() == b.keys()
                for k in a: same(a[k], b[k])
                seen.append(f0)
            assert seen == [0, 12]


if __name__ == '__main__':
    for test in (test_nms_bits, test_column_copies, test_link_distances, test_solve_prefetch):
        test()
        print(test.__name__, 'ok', flush=True)
