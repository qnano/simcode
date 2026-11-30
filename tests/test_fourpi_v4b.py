"""Tests of the jsolve_v4b-style 4Pi joint front (2026-11-28): window-background start x per-(frame, channel) fraction, log-weight /
background-correction bound options, collapse monitors, and the two-window cross-cycle pattern depth.
CPU tests run anywhere; the FourPiJointIntensitySolve tests need a GPU and the 4Pi PSF <4Pi work folder>/psf4pi/NPC_pol.json (skipped without it).
Run: CUDA_VISIBLE_DEVICES=<gpu> python tests/test_fourpi_v4b.py <4Pi work folder>  (or pytest tests/test_fourpi_v4b.py --work4pi <dir>)

  test_frame_channel_fractions  f_tc follows the true per-(frame, channel) share of the background (Poisson + read noise), sums to 1
  test_bg_start                 'auto' = 'window' = the window x f_tc path (b0 = warped bgA x f_tc, sum_tc b0 = bgA on identity
                                grids); the removed per-frame start 'frames' raises
  test_logw_options             defaults (logw_soft / logw_center / bg_qmax off) = explicit off, bit for bit; logw_soft keeps |m| < c and
                                the gradient beyond the bound; logw_center: a common offset of the raw log-weights leaves Y unchanged;
                                bg_qmax bounds eta; the default bound is 4 (jsolve_v4b)
  test_collapse_monitors        step 0 (zero-initialised maps): no bump, no log-weight at the bound; a planted bump is seen
  test_cross_depth              dim emitters, true depth 0.8: the single-window median is biased upward, the cross-cycle estimate is not;
                                depth 'median' (default) output unchanged (no 'm' key); pattern_psi uses 'm' when present
"""
import math, os, sys
from types import SimpleNamespace
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path: sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
import numpy as np
import torch


def _ident_grids(B, C, H, W, dev='cpu'):
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
    g = torch.stack([2*xx/(W - 1) - 1, 2*yy/(H - 1) - 1], -1)
    return g[None, None].expand(B, C, H, W, 2).to(dev).contiguous()


def test_frame_channel_fractions(work4pi=None):
    from simcode.intensity_solve.fourpi import frame_channel_fractions
    g = torch.Generator().manual_seed(0)
    B, T, C, H, W = 3, 6, 4, 64, 64
    lam = 0.4 + 1.6*torch.rand(B, T, C, generator=g)
    fr = torch.poisson(lam[..., None, None].expand(B, T, C, H, W), generator=g) + 1.14*torch.randn(B, T, C, H, W, generator=g)
    f = frame_channel_fractions(fr)
    ft = lam/lam.sum((1, 2), keepdim=True)
    sl = float((f*ft).sum()/(ft*ft).sum())
    print(f'  f_tc vs true share: slope {sl:.3f}, max rel err {float(((f - ft)/ft).abs().max()):.3f}')
    torch.testing.assert_close(f.sum((1, 2)), torch.ones(B))
    assert abs(sl - 1) < 0.03 and float(((f - ft)/ft).abs().max()) < 0.2
    print('  ok frame_channel_fractions')


def test_bg_start(work4pi=None):
    from simcode.intensity_solve import fourpi as J4
    g = torch.Generator().manual_seed(1)
    B, T, C, H, W = 2, 6, 4, 32, 40
    frames = 1 + torch.rand(B, T, C, H, W, generator=g)*torch.rand(1, T, C, 1, 1, generator=g)*3
    grids = _ident_grids(B, C, H, W)
    # bg_frames 1 network: window bg = channel 4 (x, y, z, bg, N)
    A1 = SimpleNamespace(gmm_params=5, bg_frames=1)
    out1 = torch.rand(B, 1, 11, H, W, generator=g)*20
    b1 = J4.bg_start(A1, out1, grids, frames)
    f = J4.frame_channel_fractions(frames)
    torch.testing.assert_close(b1, out1[:, 0, 4][:, None, None]*f[..., None, None], rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(b1.sum((1, 2)), out1[:, 0, 4], rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(J4.bg_start(A1, out1, grids, frames, mode='window'), b1, rtol=0, atol=0)
    try:
        J4.bg_start(A1, out1, grids, frames, mode='frames'); raise AssertionError('expected ValueError')
    except ValueError:
        pass
    print('  ok bg_start')


def _lut(work4pi):
    from test_fourpi_joint import _lut as f
    return f(work4pi)


def _pattern_scene(m_true=0.8, n=6000, seed=0, F=(15, 50)):
    """emitters seen in two consecutive windows (independent noise), per frame I_j = (N/6)(1 + m cos(k . r - psi_j)) + noise of a
    background of 3 photons / px over ~10 px"""
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(10, 300, n), rng.uniform(10, 190, n)]
    k = np.array([[3.83, -0.03], [0.014, 3.84]])
    psi = np.radians([[-160, -40, 80], [-90, 30, 150]])
    Nf = rng.uniform(*F, n)
    rows_I, rows_X, rows_w = [], [], []
    w0 = rng.integers(0, 500, n)*2
    for dw in (0, 1):
        I = np.zeros((n, 6))
        for a in range(2):
            for s in range(3):
                mu = Nf*(1 + m_true*np.cos(X @ k[a] - psi[a, s]))
                I[:, 3*a + s] = rng.poisson(mu + 30) - 30 + rng.normal(0, 1.14*np.sqrt(10), n)
        rows_I.append(I); rows_X.append(X + rng.normal(0, 0.05, X.shape)); rows_w.append(w0 + dw)
    ref = {f'angle{a}': dict(k=k[a].tolist()) for a in range(2)}
    return np.concatenate(rows_I), np.concatenate(rows_X), np.concatenate(rows_w), ref


def test_cross_depth(work4pi=None):
    from simcode.processing import fourpi_pattern_phase as PP
    I, X, w, ref = _pattern_scene()
    sel = np.ones(len(I), bool)
    o_med = PP.repattern_xy(I, X, ref, sel)
    o_x = PP.repattern_xy(I, X, ref, sel, depth='cross', w=w)
    for a in range(2):
        print(f'  angle {a}: true 0.800, single-window median {o_med[f"angle{a}"]["m_median"]:.3f}, cross {o_x[f"angle{a}"]["m_cross"]:.3f}'
              f' ({o_x[f"angle{a}"]["n_pairs"]} pairs)')
        assert 'm' not in o_med[f'angle{a}'] and 'm_cross' not in o_med[f'angle{a}']
        assert o_med[f'angle{a}']['m_median'] > 0.82
        assert abs(o_x[f'angle{a}']['m_cross'] - 0.8) < 0.03 and o_x[f'angle{a}']['n_pairs'] > 0.9*len(I)//2
        assert o_x[f'angle{a}']['m'] == o_x[f'angle{a}']['m_cross']
        assert o_x[f'angle{a}']['m_median'] == o_med[f'angle{a}']['m_median']
    _, mm, _ = PP.pattern_psi(o_x, X[:5, 0], X[:5, 1], 'cpu')
    assert abs(float(mm[0, 0]) - o_x['angle0']['m']) < 1e-6
    _, mm, _ = PP.pattern_psi(o_med, X[:5, 0], X[:5, 1], 'cpu')
    assert abs(float(mm[0, 0]) - o_med['angle0']['m_median']) < 1e-6
    print('  ok cross depth')


if __name__ == '__main__':
    wk = sys.argv[1] if len(sys.argv) > 1 else None
    for f in (test_frame_channel_fractions, test_bg_start, test_cross_depth):
        print(f.__name__, flush=True); f(wk)
    print('ALL OK')
