"""Tests of the jsolve_v4b-style 4Pi joint front (2026-11-28): window-background start x per-(frame, channel) fraction, log-weight /
background-correction bound options, collapse monitors, and the two-window cross-cycle pattern depth.
CPU tests run anywhere; the JointFourPi tests need a GPU and the 4Pi PSF <4Pi work folder>/psf4pi/NPC_pol.json (skipped without it).
Run: CUDA_VISIBLE_DEVICES=<gpu> python tests/test_fourpi_v4b.py <4Pi work folder>  (or pytest tests/test_fourpi_v4b.py --work4pi <dir>)

  test_frame_channel_fractions  f_tc follows the true per-(frame, channel) share of the background (Poisson + read noise), sums to 1
  test_bg_start                 'auto' = the per-frame path (bit for bit) for a bg_frames 6 network, the window x f_tc path for a
                                bg_frames 1 network (b0 = warped bgA x f_tc, sum_tc b0 = bgA on identity grids); 'window' on a bg_frames 6
                                network uses the sum of its maps; 'frames' on a bg_frames 1 network raises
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
    from simcode.v1net.joint_fourpi import frame_channel_fractions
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
    from simcode.v1net import joint_fourpi as J4
    g = torch.Generator().manual_seed(1)
    B, T, C, H, W = 2, 6, 4, 32, 40
    frames = 1 + torch.rand(B, T, C, H, W, generator=g)*torch.rand(1, T, C, 1, 1, generator=g)*3
    grids = _ident_grids(B, C, H, W)
    # bg_frames 6 network: per-frame maps follow p, mu (5), sigma (5)
    A6 = SimpleNamespace(gmm_params=5, bg_frames=6)
    out6 = torch.rand(B, 1, 11 + 6, H, W, generator=g)*5
    b_auto = J4.bg_start(A6, out6, grids, frames)
    b_ref = J4.native_bg_start(out6[:, 0, 11:17], grids, frames)
    assert torch.equal(b_auto, b_ref) and torch.equal(J4.bg_start(A6, out6, grids, frames, mode='frames'), b_ref)
    bw6 = J4.bg_start(A6, out6, grids, frames, mode='window')
    torch.testing.assert_close(bw6.sum((1, 2)), out6[:, 0, 11:17].sum(1), rtol=1e-3, atol=1e-4)
    # bg_frames 1 network: window bg = channel 4 (x, y, z, bg, N)
    A1 = SimpleNamespace(gmm_params=5, bg_frames=1)
    out1 = torch.rand(B, 1, 11, H, W, generator=g)*20
    b1 = J4.bg_start(A1, out1, grids, frames)
    f = J4.frame_channel_fractions(frames)
    torch.testing.assert_close(b1, out1[:, 0, 4][:, None, None]*f[..., None, None], rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(b1.sum((1, 2)), out1[:, 0, 4], rtol=1e-3, atol=1e-4)
    try:
        J4.bg_start(A1, out1, grids, frames, mode='frames'); raise AssertionError('expected ValueError')
    except ValueError:
        pass
    print('  ok bg_start')


def _lut(work4pi):
    from test_fourpi_joint import _lut as f
    return f(work4pi)


def _randomise(J, s=0.5, seed=3):
    g = torch.Generator(device='cuda').manual_seed(seed)
    with torch.no_grad():
        J.wout.weight.copy_(s*torch.randn(J.wout.weight.shape, device='cuda', generator=g))
        J.wout.bias.copy_(s*torch.randn(J.wout.bias.shape, device='cuda', generator=g))


def test_logw_options(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from test_fourpi_joint import _scene
    from simcode.v1net.joint_fourpi import JointFourPi
    frames, mu, b0, det, own, gt = _scene(lut, nw=4, sep=2.0, noise=True, seed=5)

    def mk(**kw):
        J = JointFourPi(solve='field', **kw).cuda(); J.lut = lut; return J
    J0 = mk(); assert J0.logw_clamp == 4.0 and not J0.logw_soft and not J0.logw_center and J0.bg_qmax == 0
    J1 = mk(logw_soft=False, logw_center=False, bg_qmax=0.0)
    J1.load_state_dict(J0.state_dict())
    _randomise(J0, 3.0); _randomise(J1, 3.0)
    with torch.no_grad():
        o0, o1 = J0(frames, b0, det), J1(frames, b0, det)
    assert torch.equal(o0['Y'], o1['Y']) and torch.equal(o0['m'], o1['m'])
    assert float(o0['m'].abs().max()) == 4.0                     # hard clamp reached with large random weights
    Js = mk(learn_bg=False, logw_clamp=1.5, logw_soft=True)
    with torch.no_grad():
        Js.wout.weight.zero_(); Js.wout.bias.fill_(-5.0)
    o = Js(frames, b0, det)
    assert float(o['m'].detach().max()) < 1.5 and float(o['m'].detach().min()) > -1.5
    o['Y'][..., 0].sum().backward()
    gsoft = float(Js.wout.weight.grad.abs().sum())
    Jh = mk(learn_bg=False, logw_clamp=1.5)
    with torch.no_grad():
        Jh.wout.weight.zero_(); Jh.wout.bias.fill_(-5.0)
    Jh(frames, b0, det)['Y'][..., 0].sum().backward()
    print(f'  |grad| wout beyond the bound: soft {gsoft:.3e}, hard {float(Jh.wout.weight.grad.abs().sum()):.3e}')
    assert gsoft > 0 and float(Jh.wout.weight.grad.abs().sum()) == 0
    Jc = mk(learn_bg=False, logw_soft=True, logw_center=True); _randomise(Jc, 0.5)
    with torch.no_grad():
        oa = Jc(frames, b0, det)
        Jc.wout.bias += 2.0
        ob = Jc(frames, b0, det)
    torch.testing.assert_close(oa['m'], ob['m'], rtol=0, atol=1e-5)
    torch.testing.assert_close(oa['Y'], ob['Y'], rtol=1e-3, atol=0.05)      # float32 field solves: round-off of the centred maps
    Jq = mk(bg_qmax=0.3); _randomise(Jq, 3.0)
    with torch.no_grad():
        oq = Jq(frames, b0, det)
    assert float(oq['eta'].abs().max()) <= 0.3 + 1e-6
    print('  ok logw options')


def test_collapse_monitors(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from test_fourpi_joint import _scene
    from simcode.v1net.joint_fourpi import JointFourPi, collapse_monitors
    frames, mu, b0, det, own, gt = _scene(lut, nw=6, sep=3.0, noise=True, seed=9)
    J = JointFourPi(solve='field').cuda(); J.lut = lut
    with torch.no_grad():
        o = J(frames, b0, det)
    ie = torch.arange(len(det['z']), device='cuda')
    m0 = collapse_monitors(o, det, ie, b0, J.logw_clamp)
    print(f'  step 0: {m0}')
    assert m0['q_core'] == 0 and m0['q_ring'] == 0 and m0['q_bump_share'] == 0 and m0['logw_at_bound'] == 0
    o2 = dict(o, bgmap=o['bgmap'].clone())
    for j in range(len(ie)):                     # plant a +3 photon / px bump at every detection's patch centre
        b = int(det['b'][j])
        for c in range(4):
            x, y = int(det['ctr'][j, c, 0]), int(det['ctr'][j, c, 1])
            o2['bgmap'][b, :, c, y - 1:y + 2, x - 1:x + 2] += 3.0
    m1 = collapse_monitors(o2, det, ie, b0, J.logw_clamp)
    print(f'  planted bump: {m1}')
    assert m1['q_core'] > 2.5 and m1['q_bump_share'] > 0.9
    print('  ok collapse monitors')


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
    for f in (test_frame_channel_fractions, test_bg_start, test_cross_depth, test_logw_options, test_collapse_monitors):
        print(f.__name__, flush=True); f(wk)
    print('ALL OK')
