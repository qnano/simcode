"""Unit tests for differentiable 12-frame SIMFLUX solver and collapse-proof cross-cycle marginal NLL."""
import math
import torch
from simcode.intensity_solve.refine_real_12f import diff_simflux_xy, cross_cycle_loss
from simcode.position_solve import pattern as PAT


def test_diff_simflux_xy_recovers_exact_position_and_gradients():
    torch.manual_seed(0)
    n, T = 16, 6
    # Standard 2-axis 3-step SIM pattern
    k = torch.tensor([[3.0, 0.0]] * 3 + [[0.0, 3.0]] * 3, dtype=torch.float32)
    ph = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3, 0.0, 2 * math.pi / 3, 4 * math.pi / 3])
    m = torch.full((T,), 0.85)
    rel = torch.ones(T)
    pt = torch.cat([k, ph[:, None], m[:, None], rel[:, None]], dim=-1)[None].expand(n, T, 5).clone()

    x_true = torch.linspace(10.0, 20.0, n)
    y_true = torch.linspace(15.0, 25.0, n)
    B_true = torch.full((n,), 600.0)
    il, _, _ = PAT.illum_at(pt, x_true, y_true)
    I = (B_true[:, None] * il).detach().requires_grad_(True)
    L = (torch.eye(T)[None].expand(n, T, T) * 15.0).detach().clone().requires_grad_(True)

    # Perturbed initial guess (within +-0.2 px)
    x0 = x_true + torch.randn(n) * 0.12
    y0 = y_true + torch.randn(n) * 0.12

    xy, cov, chi2 = diff_simflux_xy(I, L, x0, y0, pt, prior_sig=0.5, n_iters=5)
    err = torch.sqrt((xy[:, 0] - x_true) ** 2 + (xy[:, 1] - y_true) ** 2)
    assert err.max().item() < 0.015, f'Expected exact SIMFLUX recovery, max err={err.max().item():.4f} px'
    assert (cov[:, 0, 0] > 0).all() and (cov[:, 1, 1] > 0).all()

    # Cross-cycle marginal NLL gradients flow cleanly to both I and L, and penalize variance inflation!
    sig_true = cov.diagonal(dim1=1, dim2=2).sqrt().detach()
    xyB = xy.detach() + torch.randn_like(xy) * (sig_true * math.sqrt(2.0))
    covB = cov.detach()
    x0_2d = torch.stack([x0, y0], 1)
    loss1, st1 = cross_cycle_loss(xy, cov, xyB, covB, x0_2d, x0_2d, pt)
    loss1.backward()
    assert I.grad is not None and I.grad.abs().sum() > 0
    assert L.grad is not None and L.grad.abs().sum() > 0

    # Variance-inflation collapse check: inflating covariance 100x MUST strictly increase cross_cycle_loss (unlike KL!)
    loss_inflated, _ = cross_cycle_loss(xy.detach(), cov.detach() * 100.0, xyB, covB * 100.0, x0_2d, x0_2d, pt)
    assert loss_inflated.item() > loss1.item() + 2.0, f'Marginal NLL must strictly penalize variance inflation ({loss_inflated.item():.2f} vs {loss1.item():.2f})'
