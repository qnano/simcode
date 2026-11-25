"""Input-uncertainty calibration of the SIMCODE pattern solve (2026-11-25): the crowding-dependent sigma factors of a V1NetI model
(simcode.v1net.sigma_scale, 2-D keys) and the covariance scale a of the network intensity covariance (solve 'cov_scale',
brightness_noise_fit.estimate_scale). a = 1 / unit factors reproduce the previous results bit for bit; the joint fit recovers a known a."""
import math
import numpy as np
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def _rows(n=600, seed=0):
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, 8, (n,), generator=g)
    return dict(b=b, x=torch.rand(n, generator=g) * 40, y=torch.rand(n, generator=g) * 40, p=torch.rand(n, generator=g),
                N=200 + 3000 * torch.rand(n, generator=g), sx=0.1 + torch.rand(n, generator=g) * 0.3, sy=0.1 + torch.rand(n, generator=g) * 0.3,
                sz=torch.rand(n, generator=g) + 0.1)


def test_crowd_sum_reference():
    from simcode.v1net import sigma_scale as SS
    d = _rows()
    c = SS.crowd_sum(d, 3.0, chunk=97)
    x, y, p, b = (d[k].numpy().astype(np.float64) for k in ('x', 'y', 'p', 'b'))
    D2 = (x[:, None] - x[None]) ** 2 + (y[:, None] - y[None]) ** 2
    M = (D2 <= 9.0) & (b[:, None] == b[None]); np.fill_diagonal(M, False)
    assert np.allclose(c.numpy(), M @ p, atol=1e-5)


def test_sigma_scale_2d_unit_and_compat():
    """a json with only 1-D keys: as before (no crowding computed); unit 2-D factors: bit-identical sigmas; 2-D cells applied"""
    from simcode.v1net import sigma_scale as SS
    d = _rows()
    S1 = dict(bin='N', edges=[0, 1000, 1e9], sz=[2.0, 1.5])
    o1 = SS.apply(S1, d)
    assert 'crowd' not in o1 and torch.equal(o1['sx'], d['sx'])
    S2 = dict(S1, sx=[[1.0] * 3] * 2, sy=[[1.0] * 3] * 2, crowd=dict(var='p_sum', radius_px=3.0, edges=[0, 0.5, 2, 1e9]))
    o2 = SS.apply(S2, d)
    for k in ('sx', 'sy', 'sz'): assert torch.equal(o2[k], o1[k])
    S3 = dict(S2, sx=[[0.5, 0.6, 0.7], [0.8, 0.9, 1.1]])
    o3 = SS.apply(S3, d)
    cr = SS.crowd_sum(d, 3.0)
    i = (d['N'] >= 1000).long(); j = torch.bucketize(cr, torch.tensor([0.5, 2.0]), right=True)
    F = torch.tensor(S3['sx'])
    assert torch.allclose(o3['sx'], d['sx'] * F[i, j]) and torch.equal(o3['sy'], d['sy'])


def _case(n, seed=0, pitch=2.1):
    g = torch.Generator().manual_seed(seed)
    T = 6
    k = 2 * math.pi / pitch
    ang = torch.tensor([0, 0, 0, 1, 1, 1]); ph = torch.tensor([0, 2.09, 4.19, 0, 2.09, 4.19])
    pt1 = torch.stack([torch.where(ang == 0, k, 0.0), torch.where(ang == 1, k, 0.0), ph, torch.full((T,), 0.9), torch.ones(T)], 1)
    return g, pt1


@cuda
def test_cov_scale_one_bit_identical():
    """cal without the key == cal with cov_scale 1 == solve_cal(.., a=None); a pattern without cov_scale gives no key"""
    from simcode.solve import solve as SV, solve_fast as MF
    from simcode.solve import pattern as C
    dev = 'cuda'
    n = 2000
    g, pt1 = _case(n)
    xy = torch.rand(n, 2, generator=g) * 3; B = 300 + 3000 * torch.rand(n, generator=g)
    PW = pt1[None].expand(n, 6, 5).contiguous()
    il, _, _ = C.illum_at(PW, xy[:, 0], xy[:, 1])
    mu = B[:, None] * il
    I = mu + torch.randn(n, 6, generator=g) * (mu + 20).sqrt() * 1.5
    L = torch.diag_embed((mu + 20).sqrt() * 1.5)
    sp = 0.1 + 0.2 * torch.rand(n, 2, generator=g)
    r0 = xy + sp * torch.randn(n, 2, generator=g)
    o = {k: v.to(dev) for k, v in dict(I=I, L=L, C=torch.zeros(n, 6, 2), x=r0[:, 0], y=r0[:, 1], lsxy=sp.log(), x_det=r0[:, 0], y_det=r0[:, 1]).items()}
    PW = PW.to(dev); b = torch.arange(n, device=dev)
    base = dict(prior_off=[0.0, 0.0], box=1.5, mix_T=1.0)
    c0 = SV.solve_cal(base, 0.03); c1 = dict(c0, cov_scale=1.0); c2 = SV.solve_cal(base, 0.03, None)
    assert c0 == c2 and 'cov_scale' not in c0 and SV.pattern_cal(base, dict(cmult=0.03)) == c0
    assert SV.pattern_cal(base, dict(cmult=0.03, cov_scale=0.7))['cov_scale'] == 0.7
    s0 = MF.solve_emitters_fast(o, PW, b, c0); s1 = MF.solve_emitters_fast(o, PW, b, c1)
    for k in ('r', 's_cal', 'q', 'kin'):
        assert torch.equal(s0[k], s1[k]), k
    # a != 1: the same as a network covariance a L (up to the 1e-3 ridge, scaled too)
    a = 0.7
    sa = MF.solve_emitters_fast(o, PW, b, dict(c0, cov_scale=a))
    ob = dict(o, L=o['L'] * a)
    sb = MF.solve_emitters_fast(ob, PW, b, c0)
    assert float((sa['r'] - sb['r']).abs().max()) < 1e-3 and float((sa['s_cal'] / sb['s_cal'] - 1).abs().median()) < 1e-4
    assert float(sa['s_cal'].median()) < float(s0['s_cal'].median())


@cuda
@pytest.mark.parametrize('a_true,c_true', [(0.7, 0.03), (1.3, 0.0)])
def test_estimate_scale_recovers_a(a_true, c_true):
    """synthetic emitter-windows with intensity noise N(0, a^2 Sigma_net + c^2 diag(mu^2)): estimate_scale recovers (a, c);
    the c-only fit (estimate) cannot (it is the previous estimator, unchanged)"""
    from simcode.solve import brightness_noise_fit as BN
    from simcode.solve import pattern as C
    dev = 'cuda'
    n = 40000
    g, pt1 = _case(n, seed=1)
    xy = torch.rand(n, 2, generator=g) * 3
    B = torch.exp(math.log(300) + (math.log(8000) - math.log(300)) * torch.rand(n, generator=g))
    PW = pt1[None].expand(n, 6, 5).contiguous()
    il, _, _ = C.illum_at(PW, xy[:, 0], xy[:, 1])
    mu = B[:, None] * il
    A = torch.randn(n, 6, 6, generator=g) * 0.15
    Sn = torch.diag_embed(mu + 40.0) * 2.0 + (A @ A.transpose(1, 2)) * (mu.mean(1) + 40)[:, None, None]
    Sn = Sn + 1e-3 * torch.eye(6)           # = L L^T + 1e-3 I of the solve
    L = torch.linalg.cholesky(Sn - 1e-3 * torch.eye(6))
    Strue = a_true ** 2 * Sn + torch.diag_embed((c_true * mu) ** 2)
    e = (torch.linalg.cholesky(Strue) @ torch.randn(n, 6, 1, generator=g))[..., 0]
    I = mu + e
    sp = 0.08 + 0.1 * torch.rand(n, 2, generator=g)
    r0 = xy + sp * torch.randn(n, 2, generator=g)
    tt = lambda v: v.to(dev, torch.float32)
    o = dict(I=tt(I), L=tt(L), C=torch.zeros(n, 6, 2, device=dev), x=tt(r0[:, 0]), y=tt(r0[:, 1]), lsxy=tt(sp.log()), x_det=tt(r0[:, 0]), y_det=tt(r0[:, 1]))
    rows = [(o, tt(PW), torch.arange(n, device=dev), I.sum(1).numpy(), np.ones(n, bool))]
    cal0 = dict(prior_off=[0.0, 0.0], box=1.5, mix_T=1.0)
    c, a, hist, _ = BN.estimate_scale(rows, cal0, n_iter=3, log=lambda *x: None)
    assert abs(a / a_true - 1) < 0.05, (a, c)
    assert abs(c - c_true) < 0.012, (a, c)
    if a_true < 1:
        c_only, _, _ = BN.estimate(rows, cal0, n_iter=2, log=lambda *x: None)
        assert c_only < c_true        # c >= 0 cannot shrink a too-large covariance: the c-only fit stays below the true c


def test_run_option_default_off():
    from simcode.processing import run_uncalibrated as RU
    from simcode import run as R
    a = RU.build_parser().parse_args(['--movie', 'x', '--calib', 'x', '--out', 'x'])
    assert a.cov_scale_fit == 0
    assert R.build_parser().parse_args(['--movie', 'x', '--calib', 'x', '--out', 'x']).cov_scale_fit == 'model'


if __name__ == '__main__':
    test_crowd_sum_reference(); test_sigma_scale_2d_unit_and_compat(); test_run_option_default_off()
    test_cov_scale_one_bit_identical(); test_estimate_scale_recovers_a(0.7, 0.03); test_estimate_scale_recovers_a(1.3, 0.0); print('ok')
