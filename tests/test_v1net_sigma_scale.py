"""simcode.v1net.sigma_scale (per-photon-bin sigma factors of a V1NetI model) and the photon scale of the pattern estimation (2026-11-25)."""
import numpy as np
import torch


def test_apply_bins():
    from simcode.v1net import sigma_scale as SS
    S = dict(bin='N', edges=[0, 200, 1000, 1e9], sz=[2.0, 1.5, 1.2])
    d = dict(N=torch.tensor([50., 200., 999., 5000.]), sz=torch.ones(4), sx=torch.ones(4), sNi=torch.ones(4, 6))
    o = SS.apply(S, d)
    assert torch.allclose(o['sz'], torch.tensor([2.0, 1.5, 1.5, 1.2]))
    assert torch.equal(o['sx'], d['sx']) and torch.equal(o['sNi'], d['sNi'])        # keys not in S unchanged
    S['sNi'] = [1., 3., 1.]
    assert torch.allclose(SS.apply(S, d)['sNi'][1], torch.full((6,), 3.))


def test_run_uncalibrated_phot_scale_default():
    from simcode.processing import run_uncalibrated as RU
    from simcode.processing.v1net_front import V1_PHOT_RATIO
    a = RU.build_parser().parse_args(['--movie', 'x', '--calib', 'x', '--out', 'x'])
    assert a.min_phot == 300.0 and a.phot_scale == 0.0           # 0 = auto: 1 for the detector / emitter models, V1_PHOT_RATIO for --v1net
    assert 0.5 < V1_PHOT_RATIO < 1.0


def test_fit_steps_weight_cap():
    """phot_scale 1 = the previous constants; the cap only changes the row weights"""
    from simcode.processing import pattern_estimation as PE
    rng = np.random.default_rng(0)
    n = 3000
    D = dict(w=(rng.integers(0, 1000, n) * 6).astype(np.int64), x=rng.uniform(0, 50, n), y=rng.uniform(0, 50, n),
             phot=rng.uniform(100, 9000, n))
    K = np.array([[2.8, 0.0], [0.0, 2.8]]); eps = np.zeros((2, 50))
    st, ang, th = PE._design(D, np.ones(n, bool), K, eps, 150)
    psi0 = np.array([0, 2.1, 4.2, 0, 2.1, 4.2])
    D['I'] = D['phot'][:, None] / 6 * (1 + 0.9 * np.cos(th + psi0[st])) + rng.normal(0, 1, (n, 6))
    a = PE.fit_steps(D, np.ones(n, bool), K, eps, 150)
    b = PE.fit_steps(D, np.ones(n, bool), K, eps, 150, wcap=4000.0)
    assert all(np.allclose(u, v) for u, v in zip(a, b))
