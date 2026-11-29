import math
import numpy as np
import torch
from simcode.processing import common as C
from simcode.processing import pattern_estimation as PE


def test_pattern_frames_dphi_2_and_6():
    K = np.array([[1.86, 0.0], [0.0, 1.86]], dtype=np.float32)
    phi = np.array([0.0, 2.1, 4.2, 0.5, 2.6, 4.7], dtype=np.float32)
    m = np.full(6, 0.9, dtype=np.float32)
    logrel = np.zeros(6, dtype=np.float32)
    dphi2 = np.array([[0.0, 0.2, 0.4], [0.0, -0.1, -0.2]], dtype=np.float32)
    dphi6_same = np.repeat(dphi2, 3, axis=0)
    P2 = dict(k=K, phi=phi, m=m, logrel=logrel, dphi=dphi2, knot_frames=100)
    P6 = dict(k=K, phi=phi, m=m, logrel=logrel, dphi=dphi6_same, knot_frames=100)
    f = np.arange(0, 180)
    out2 = C.pattern_frames(P2, f, 0.0, 0.0, dev='cpu')
    out6 = C.pattern_frames(P6, f, 0.0, 0.0, dev='cpu')
    assert torch.allclose(out2, out6, atol=1e-6)

    # Distinct per-step drift must shift each step s independently
    delta = np.array([0.0, 0.1, -0.1, 0.05, -0.05, 0.0], dtype=np.float32)[:, None] * np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    P6d = dict(P6, dphi=dphi6_same + delta)
    f_sub = np.array([96, 97, 98, 99, 100, 101])  # steps 0..5 near knot 1 (f=100)
    out6d = C.pattern_frames(P6d, f_sub, 0.0, 0.0, dev='cpu')
    diff = (out6d[:, 2] - out6[96:102, 2]).numpy()
    assert abs(diff[1] - 0.0485) < 0.005 and abs(diff[2] + 0.049) < 0.005
    assert abs(diff[3] - 0.02475) < 0.005 and abs(diff[4] + 0.025) < 0.005


def _synth_data(seed, diff_amp):
    rng = np.random.default_rng(seed)
    n = 30000
    w = rng.integers(0, 24000, size=n)
    x = rng.uniform(0, 100, size=n)
    y = rng.uniform(0, 100, size=n)
    K = np.array([[1.86, 0.0], [0.0, 1.86]])
    psi0 = np.array([0.2, 2.3, 4.4, 0.5, 2.6, 4.7])
    rel = np.ones(6); m = np.array([0.9, 0.9])
    f = w[:, None] + np.arange(6)[None]; st = f % 6; ang = st // 3
    t_norm = (f - 12000.0) / 12000.0  # -1..+1
    cm = np.where(ang == 0, 0.08 * np.sin(2.5 * t_norm), -0.06 * t_norm)
    # Linear piezo stroke drift: step 0 drifts -diff_amp, step 1 stays 0, step 2 drifts +diff_amp
    step_slope = np.array([-1.0, 0.0, 1.0, 1.0, 0.0, -1.0]) * diff_amp
    dpsi = step_slope[st] * t_norm
    th = K[ang, 0] * x[:, None] + K[ang, 1] * y[:, None] - psi0[st] - cm - dpsi
    phot = rng.uniform(1000, 3000, size=n)
    I = (phot[:, None] / 6.0) * (1.0 + m[ang] * np.cos(th)) + rng.normal(0, 15.0, size=(n, 6))
    I = np.clip(I, 1.0, None)
    D = dict(w=w, x=x, y=y, I=I, phot=phot)
    sel = np.ones(n, dtype=bool)
    nk = int((w.max() + 6) // 150) + 2
    knots = np.arange(nk) * 150.0
    tk = (knots - 12000.0) / 12000.0
    eps_cm = np.stack([0.08 * np.sin(2.5 * tk), -0.06 * tk])
    true_dpsi = step_slope[:, None] * tk[None, :]
    return D, sel, K, psi0, rel, eps_cm, true_dpsi


def test_fit_step_drift_piezo_and_dmd():
    # Piezo case: strong linear stroke drift (0.15 rad = ~5 nm)
    D, sel, K, psi0, rel, eps_cm, true_dpsi = _synth_data(0, diff_amp=0.15)
    eps6, info = PE.fit_step_drift(D, sel, K, psi0, rel, eps_cm, kf=150, blk_frames=2000, shrink=True, verbose=lambda *a: None)
    assert eps6.shape == (6, eps_cm.shape[1])
    assert info['alpha'][0] > 0.7 and info['alpha'][2] > 0.7
    est_dpsi = eps6 - np.repeat(eps_cm, 3, axis=0)
    # Interior knots (avoid boundary extrapolation)
    sl = slice(10, -10)
    err = np.sqrt(np.mean((est_dpsi[:, sl] - true_dpsi[:, sl]) ** 2))
    assert err < 0.025, f'piezo step drift recovery err too large: {err}'

    # DMD control: zero differential drift -> empirical-Bayes shrinks cleanly near 0
    D0, sel0, K0, psi0, rel, eps_cm0, _ = _synth_data(1, diff_amp=0.0)
    eps6_0, info0 = PE.fit_step_drift(D0, sel0, K0, psi0, rel, eps_cm0, kf=150, blk_frames=2000, shrink=True, verbose=lambda *a: None)
    est0 = eps6_0 - np.repeat(eps_cm0, 3, axis=0)
    assert float(np.std(est0)) < 0.01, f'DMD control differential drift not shrunk: {np.std(est0)}'


def test_denoise_eps_with_drift():
    rng = np.random.default_rng(42)
    nk = 120; kf = 150; F = nk * kf
    t = np.linspace(0, 1, F)
    dx = 0.3 * np.sin(6 * t) + 0.1 * np.cos(25 * t)
    dy = -0.4 * t + 0.08 * np.sin(19 * t)
    drift = np.c_[dx, dy]
    dk = drift[np.arange(nk) * kf]
    true_eps = np.stack([0.8 * dk[:, 0] - 0.3 * dk[:, 1] + 0.04 * np.sin(3 * np.linspace(0, 1, nk)),
                         -0.5 * dk[:, 0] + 0.9 * dk[:, 1] + 0.03 * np.cos(2 * np.linspace(0, 1, nk))])
    true_eps -= true_eps.mean(1, keepdims=True)
    noisy = true_eps + rng.normal(0, 0.03, size=true_eps.shape)
    se = np.full((2, nk - 1), 0.03)
    out, info = PE.denoise_eps_with_drift(noisy, se, drift, kf=kf, smooth=5, verbose=lambda *a: None)
    assert all(info['used']) and min(info['r2_cv']) > 0.5
    assert np.std(out - true_eps) < np.std(noisy - true_eps)

    # Uncorrelated drift -> must NOT activate (used=False, output unchanged)
    uncorr = rng.normal(0, 0.05, size=true_eps.shape); uncorr -= uncorr.mean(1, keepdims=True)
    out_u, info_u = PE.denoise_eps_with_drift(uncorr, se, drift, kf=kf, smooth=5, verbose=lambda *a: None)
    assert not any(info_u['used'])
    assert np.allclose(out_u, uncorr)
