"""Tests verifying arbitrary excitation pattern layouts (2x3 blocked, 2x3 interleaved, 3x3 9-frame, 2x4 8-frame)
across detector, intensity_solve, pattern_estimation, and position_solve."""
import math
import numpy as np
import pytest
import torch

from simcode.detector.model import DetectorNet
from simcode.intensity_solve.widefield import JointIntensitySolve, residual_excess_variance
from simcode.processing import pattern_estimation as PE
from simcode.processing.common import pattern_frames
from simcode.position_solve import widefield as PS, pattern as PP


@pytest.mark.parametrize('pf,expected_T,expected_A', [
    ([[0, 1, 2], [3, 4, 5]], 6, 2),
    ([[0, 2, 4], [1, 3, 5]], 6, 2),
    ('0,2,4;1,3,5', 6, 2),
    ([[0, 1, 2], [3, 4, 5], [6, 7, 8]], 9, 3),
    ('0,3,6;1,4,7;2,5,8', 9, 3),
    ([[0, 1, 2, 3], [4, 5, 6, 7]], 8, 2),
])
def test_parse_pattern_frames_arbitrary(pf, expected_T, expected_A):
    rows, aos = PE.parse_pattern_frames(pf)
    assert len(rows) == expected_A
    assert len(aos) == expected_T
    for a, r in enumerate(rows):
        for s in r:
            assert aos[s] == a


@pytest.mark.parametrize('T', [4, 6, 8, 9])
def test_detector_and_intensity_net_arbitrary_T(T):
    det = DetectorNet(window=T, unet_shared_features=(8, 16), unet_combiner_features=(8, 16),
                      unet_combiner_output_features=16, output_head_features=4)
    x = torch.randn(2, T, 16, 16)
    y = det(x)
    assert y.shape == (2, 1, 11, 16, 16)
    C = JointIntensitySolve(T=T, S=9)
    assert sum(p.numel() for p in C.parameters()) == 0
    fr = torch.full((2, T, 16, 16), 5.0)
    mu = fr.clone()
    mu[0, :, 7:10, 7:10] = 20.0
    Wt, ve, lam = residual_excess_variance(fr, mu, mu + 1.0)
    assert Wt.shape == (2, T, 16, 16) and ve.shape == (2, 1, 16, 16) and lam.shape == (2, 1, 16, 16)
    assert float(lam[0, 0, 8, 8]) > 0.0 and float(lam[1].max()) == 0.0


@pytest.mark.parametrize('pf', [
    [[0, 2, 4], [1, 3, 5]],
    [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
    [[0, 1, 2, 3], [4, 5, 6, 7]],
])
def test_pattern_frames_and_position_solve_arbitrary_T(pf):
    rows, aos = PE.parse_pattern_frames(pf)
    T = len(aos); A = len(rows)
    k_mag = 2 * math.pi / 2.1
    K = np.array([[k_mag * math.cos(a * math.pi / A), k_mag * math.sin(a * math.pi / A)] for a in range(A)], dtype=np.float32)
    phi = np.zeros(T, dtype=np.float32)
    for a, r in enumerate(rows):
        for j, s in enumerate(r):
            phi[s] = 2 * math.pi * j / len(r)
    P = dict(k=torch.tensor(K), phi=torch.tensor(phi), m=torch.full((T,), 0.85),
             logrel=torch.zeros(T), dphi=torch.zeros(A, 10), knot_frames=100, angle_of_step=aos.tolist())
    pt = pattern_frames(P, np.arange(T), 0.0, 0.0, dev='cpu')[None]  # [1, T, 5]
    assert pt.shape == (1, T, 5)
    # Synthesize noiseless intensities at a known position and verify position_solve recovers it
    x_true = torch.tensor([10.25, 14.70])
    y_true = torch.tensor([12.40, 8.15])
    B_true = torch.tensor([500.0, 800.0])
    il, _, _ = PP.illum_at(pt.expand(2, -1, -1), x_true, y_true)
    I = B_true[:, None] * il
    L = torch.diag_embed(torch.sqrt(I.clamp(min=10.0)))
    o = dict(I=I, L=L, C=torch.zeros(2, T, 2),
             x=x_true + torch.tensor([0.12, -0.09]), y=y_true + torch.tensor([-0.08, 0.11]),
             lsxy=torch.log(torch.full((2, 2), 0.35)))
    cal = PS.solve_cal(dict(prior_off=[0.0, 0.0], box=1.5, mix_T=1.0), 0.0)
    so = PS.solve_emitters(o, pt, torch.zeros(2, dtype=torch.long), cal, kin='none', compile='off')
    err = torch.hypot(so['r'][:, 0] - x_true, so['r'][:, 1] - y_true)
    assert float(err.max()) < 0.02, f'Position solve error too large for pf={pf}: {err}'
