"""simcode.solve.diff_solve: forward = the pipeline's fast solve (value 'solve'), implicit gradient = finite differences of the re-solved
optimum (value 'refined', float64). Synthetic SIM rows (CPU)."""
import math
import torch
import pytest

from simcode.solve import diff_solve as DS
from simcode.solve import solve_fast as SF


def rows(n=40, seed=0, coupling=False):
    g = torch.Generator().manual_seed(seed)
    k = 2 * math.pi / 2.07
    pt = torch.zeros(n, 6, 5)
    for t in range(6):
        ang = (t // 3) * math.pi / 2 + 0.3
        pt[:, t, 0], pt[:, t, 1] = k * math.cos(ang), k * math.sin(ang)
        pt[:, t, 2] = (t % 3) * 2 * math.pi / 3 + 0.1 * torch.randn(n, generator=g)
        pt[:, t, 3] = 0.9; pt[:, t, 4] = 1.0
    r = 5 + 10 * torch.rand(n, 2, generator=g)
    il = DS.PT.illum_at(pt, r[:, 0], r[:, 1])[0]
    B = 100 + 900 * torch.rand(n, 1, generator=g)
    mu = B * il
    sd = (mu + 30).sqrt()
    I = mu + sd * torch.randn(n, 6, generator=g)
    L = torch.diag_embed(sd) + torch.tril(0.1 * sd.mean(1)[:, None, None] * torch.randn(n, 6, 6, generator=g), -1)
    sp = 0.08 + 0.1 * torch.rand(n, 2, generator=g)
    r0 = r + sp * torch.randn(n, 2, generator=g)
    Cj = 0.3 * torch.randn(n, 6, 2, generator=g) if coupling else torch.zeros(n, 6, 2)
    return I, L, r0, sp, Cj, pt


@pytest.mark.parametrize('c,a', [(0.0, 1.0), (0.05, 0.85)])
def test_forward_equals_fast_solve(c, a):
    I, L, r0, sp, Cj, pt = rows(coupling=True)
    Ii, Sig, r0i, spi, Cji = DS.make_inputs(I, L, r0, sp, Cj, a)
    md = DS.find_modes(Ii, Sig, r0i, spi, pt, Cji, box=1.5, cmult=c)
    o = DS.solve_layer(I, L, r0, sp, pt, Cj, md, c=c, a=a, value='solve')
    ref = md['ref']
    # positions: all rows; sigmas: the solve's pseudo-inverse threshold (6 eps_float32 x s_max) is at the noise level of the float32
    # eigenvalues for some kinetic modes, so a few rows may differ (the 95 % quantile must agree)
    assert torch.allclose(o['r'].detach(), ref['r_pm'], atol=2e-4)
    e = (o['s_cal'].detach() / ref['s_cal'] - 1).abs().amax(1)
    assert float(torch.quantile(e, 0.95)) < 1e-3 and float(e.max()) < 0.2


def test_implicit_gradient_fd():
    torch.manual_seed(0)
    I, L, r0, sp, Cj, pt = rows(n=12, seed=1, coupling=True)
    c, a = 0.04, 0.9
    Ii, Sig, r0i, spi, Cji = DS.make_inputs(I, L, r0, sp, Cj, a)
    md = DS.find_modes(Ii, Sig, r0i, spi, pt, Cji, box=1.5, cmult=c)
    base = [v.double() for v in (I, L, r0, sp, Cj, pt)]
    rt = base[2] + 0.05

    def f(p):
        o = DS.solve_layer(p[0], torch.tril(p[1]), p[2], p[3], p[5], p[4], md, c=c, a=a, newton=40, value='refined')
        return DS.position_nll(o['r'], o['s_cal'], rt)[0].sum()

    P = [v.clone().requires_grad_(True) for v in base]
    G = torch.autograd.grad(f(P), P)
    gen = torch.Generator().manual_seed(5)
    scale = [10.0, 1.0, 0.02, 0.01, 0.1, 0.01]
    for j in range(6):
        d = torch.randn(base[j].shape, generator=gen, dtype=torch.float64) * scale[j]
        ad = float((G[j] * d).sum())
        eps = 1e-5
        with torch.no_grad():
            pp = [v + (eps * d if i == j else 0) for i, v in enumerate(base)]
            pm = [v - (eps * d if i == j else 0) for i, v in enumerate(base)]
        with torch.enable_grad():
            fd = (float(f(pp)) - float(f(pm))) / (2 * eps)
        assert abs(fd - ad) <= 1e-4 * max(abs(ad), 1e-3), (j, ad, fd)
