import math
import torch
from simcode.intensity_solve.refine_fourpi_real_12f import diff_fourpi_xyz, cross_cycle_loss_4pi


class _MockFourPiSolve:
    """Analytic differentiable mock of FourPiSolve.model(mode='on') for exact unit & IFT gradient testing."""

    def __init__(self, T=6, C=4, K=7):
        self.T, self.C, self.K = T, C, K
        self.zr = (-0.6, 0.6)
        self.ang = (0, 0, 0, 1, 1, 1)
        self.k2 = ((3.8, 0.0), (0.0, 3.8))
        self._ctx = None

    def model(self, th, mode, Phi0, doff, m, psi, fit_phi=False):
        assert mode == 'on'
        n, P = th.shape
        dev = th.device
        x, y, z, F = th[:, 0], th[:, 1], th[:, 2], th[:, 3]
        b = th[:, 4:8]
        # Simple smooth 4Pi-like readout model with lateral SIM modulation + 4Pi axial interference
        T, C, K = self.T, self.C, self.K
        Pt, dPx, dPy = [], [], []
        for t in range(T):
            a = self.ang[t]
            kx, ky = self.k2[a]
            arg = kx * x + ky * y - psi[:, t]
            Pt.append(1.0 + m[:, t] * torch.cos(arg))
            dPx.append(-m[:, t] * kx * torch.sin(arg))
            dPy.append(-m[:, t] * ky * torch.sin(arg))
        Pt = torch.stack(Pt, 1)
        dPx = torch.stack(dPx, 1)
        dPy = torch.stack(dPy, 1)

        # Axial 4Pi interference across 4 quadrature channels (0, pi/2, pi, 3pi/2)
        kz = 2.0 * math.pi / 0.257
        ch_ph = torch.tensor([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], device=dev)
        # Basis weights for K=7 readouts
        kv = torch.tensor([1.0, 0.4, 0.4, 0.2, 0.2, 0.2, 0.0], device=dev)
        ph = kz * z[:, None] + Phi0[:, None] + ch_ph[None]                 # [n, C]
        cph, sph = torch.cos(ph), torch.sin(ph)
        # A [n, C, K] and its z-derivative dA_dz [n, C, K]
        A0 = torch.zeros(n, C, K, device=dev)
        A0[:, :, 0] = 0.25 * (1.0 + 0.6 * cph)
        A0[:, :, 1] = 0.15 * cph
        A0[:, :, 2] = -0.15 * sph
        A0[:, :, 3] = 0.10 * x[:, None]
        A0[:, :, 4] = 0.10 * y[:, None]
        A0[:, :, 5] = 0.10 * z[:, None]

        dAx = torch.zeros_like(A0); dAx[:, :, 3] = 0.10
        dAy = torch.zeros_like(A0); dAy[:, :, 4] = 0.10
        dAz = torch.zeros_like(A0)
        dAz[:, :, 0] = -0.25 * 0.6 * kz * sph
        dAz[:, :, 1] = -0.15 * kz * sph
        dAz[:, :, 2] = -0.15 * kz * cph
        dAz[:, :, 5] = 0.10

        Nt = F[:, None] * Pt                                               # [n, T]
        pred = Nt[:, :, None, None] * A0[:, None]
        Wsum = self._ctx['Wsum']                                           # [n, C, K]
        pred = pred + b[:, None, :, None] * Wsum[:, None]

        J = torch.zeros(n, T, C, K, P, device=dev)
        J[..., 0] = Nt[:, :, None, None] * dAx[:, None] + (F[:, None] * dPx)[:, :, None, None] * A0[:, None]
        J[..., 1] = Nt[:, :, None, None] * dAy[:, None] + (F[:, None] * dPy)[:, :, None, None] * A0[:, None]
        J[..., 2] = Nt[:, :, None, None] * dAz[:, None]
        J[..., 3] = Pt[:, :, None, None] * A0[:, None]
        for c in range(4):
            J[:, :, c, :, 4 + c] = Wsum[:, c, :][:, None, :]
        return pred, J


def test_diff_fourpi_xyz_recovery_ift_gradients_and_nll_guard():
    torch.manual_seed(7)
    sv = _MockFourPiSolve()
    n, T, C, K = 6, 6, 4, 7
    Wsum = torch.zeros(n, C, K)
    Wsum[:, :, -1] = 1.0
    x_true = torch.tensor([-0.12, 0.08, 0.21, -0.05, 0.15, -0.18])
    y_true = torch.tensor([0.14, -0.11, 0.06, -0.19, 0.03, 0.17])
    z_true = torch.tensor([-0.10, 0.05, 0.18, -0.22, 0.02, 0.11])
    F_true = torch.full((n,), 400.0)
    b_true = torch.zeros(n, 4)
    th_true = torch.cat([x_true[:, None], y_true[:, None], z_true[:, None], F_true[:, None], b_true], 1)

    Phi0 = torch.linspace(-0.5, 0.5, n)
    doff = torch.zeros(n, C, 2)
    m = torch.full((n, T), 0.72)
    psi = torch.tensor([0.0, 2.0944, 4.1888, 0.3, 2.3944, 4.4888])[None].expand(n, T)
    sv._ctx = dict(Wsum=Wsum)
    Y_clean, _ = sv.model(th_true, 'on', Phi0, doff, m, psi)

    # Diagonal Lb with realistic mixed scales (flat much smaller than inc)
    scales = torch.tensor([12.0, 8.0, 8.0, 4.0, 4.0, 4.0, 0.2])
    Lb_base = torch.diag_embed(scales).expand(n, T, C, K, K).clone()

    dxy_p = torch.stack([x_true + 0.06, y_true - 0.05], 1)
    z_p = z_true + 0.02
    ls_p = torch.log(torch.tensor([[0.25, 0.25, 0.08]]).expand(n, 3))
    sb = torch.full((n, 4), 0.2)

    # 1. Exact 3D recovery on noiseless data (weak prior -> very close to truth)
    Y_in = Y_clean.clone().requires_grad_(True)
    Lb_in = Lb_base.clone().requires_grad_(True)
    xyz, cov, chi2, _ = diff_fourpi_xyz(
        sv, Y_in, Lb_in, None, Wsum, dxy_p, z_p, ls_p, sb, Phi0, doff, m, psi, n_iters=10,
    )
    assert (xyz[:, 0] - x_true).abs().max() < 0.005
    assert (xyz[:, 1] - y_true).abs().max() < 0.005
    assert (xyz[:, 2] - z_true).abs().max() < 0.002

    # 2. Finite-difference verification of 1-step IFT gradient w.r.t. Y
    loss_fd = (xyz[:, 0] + xyz[:, 2]).sum()
    loss_fd.backward()
    gY_auto = Y_in.grad.detach().clone()
    assert gY_auto.abs().sum() > 0

    eps = 1e-2
    with torch.no_grad():
        Y_p = Y_clean.clone(); Y_p[0, 0, 0, 0] += eps
        Y_m = Y_clean.clone(); Y_m[0, 0, 0, 0] -= eps
        xyz_p, _, _, _ = diff_fourpi_xyz(sv, Y_p, Lb_base, None, Wsum, dxy_p, z_p, ls_p, sb, Phi0, doff, m, psi, n_iters=10)
        xyz_m, _, _, _ = diff_fourpi_xyz(sv, Y_m, Lb_base, None, Wsum, dxy_p, z_p, ls_p, sb, Phi0, doff, m, psi, n_iters=10)
        g_num = float(((xyz_p[0, 0] + xyz_p[0, 2]) - (xyz_m[0, 0] + xyz_m[0, 2])) / (2.0 * eps))
    g_ana = float(gY_auto[0, 0, 0, 0])
    assert abs(g_ana - g_num) / max(abs(g_num), 1e-5) < 0.02, f'IFT grad mismatch: auto={g_ana} vs num={g_num}'

    # 3. Collapse-proof check on cross_cycle_loss_4pi (100x covariance inflation strictly penalized)
    sig_true = torch.tensor([0.025, 0.025, 0.004])
    rA = torch.stack([x_true, y_true, z_true], 1) + torch.randn(n, 3) * sig_true
    rB = torch.stack([x_true, y_true, z_true], 1) + torch.randn(n, 3) * sig_true
    cov_ok = torch.diag_embed(sig_true ** 2).expand(n, 3, 3)
    cx = torch.full((n,), 100, dtype=torch.long)
    cy = torch.full((n,), 100, dtype=torch.long)
    r0 = torch.stack([x_true, y_true, z_true], 1)
    l_ok, _ = cross_cycle_loss_4pi(rA, cov_ok, rB, cov_ok, r0, r0, cx, cy, cx, cy, psiA=psi, k2=sv.k2)
    l_inf, _ = cross_cycle_loss_4pi(rA, cov_ok * 100.0, rB, cov_ok * 100.0, r0, r0, cx, cy, cx, cy, psiA=psi, k2=sv.k2)
    assert float(l_inf) > float(l_ok) + 1.0, f'variance inflation not penalized: ok={float(l_ok)}, inf={float(l_inf)}'
