import math
import numpy as np
import torch
import pytest

from simcode.v1net import joint_learned as JL, patch_int as PI, joint_intensity as JI
from simcode.solve.image_sim_map import ImageSimMAP
from simcode.solve import pattern as PAT
from simcode.processing import pattern_estimation as PE

CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'


def test_scheme_a_symmetry_unconstrained_and_grad():
    torch.manual_seed(0)
    C = JL.JointLearnedNet(
        S=21, nn_rho=0.0, nn_iter=0, learn_bg=False, w_frames='shared',
        weight_mode='var_extra', head_mode='scalar', pos_gn_iters=1, huber_tau=3.5,
        bf16=False,
    )
    nparams = sum(p.numel() for p in C.parameters())
    assert nparams < 200_000, f'Expected lightweight Scheme A, got {nparams} params'

    jf = C.make_fitter(CALIB, S=21, bg_poly=3, n_irls0=2, device='cpu')
    B, T, H, W = 2, 6, 32, 32
    head = torch.randn(B, 11, H, W)
    feat = torch.randn(B, 256, H, W)
    C.set_input_stats(head, feat)
    bgA = torch.full((B, H, W), 12.0)

    # Synthetic scene with a known emitter shifted by (+0.2, -0.15, -0.12) from prior, plus a zero-intensity trough frame
    true_x = torch.tensor([16.2, 14.8])
    true_y = torch.tensor([15.85, 17.2])
    true_z = torch.tensor([0.14, 0.20])
    true_I = torch.tensor([[120., 80., 0., 110., 70., 5.], [90., 10., 100., 5., 95., 85.]])
    g_true, cx, cy = JI.stamps(jf.tmpl, true_x, true_y, true_z, None, (H, W))
    b = torch.tensor([0, 1])
    G, slot, _ = JI.design(g_true, b, cx, cy, B, H, W)
    mu = 2.0 + torch.einsum('bt,bq->btq', true_I, G[:, 0, 0]).reshape(B, T, H, W)
    # Add zero-mean noise so frame 2 of emitter 0 fluctuates negative
    noise = torch.randn_like(mu) * 1.5
    noise[0, 2, 16, 16] = -6.0
    frames = mu + noise

    det = dict(
        b=b,
        x=true_x - torch.tensor([0.20, -0.15]),
        y=true_y - torch.tensor([-0.15, 0.12]),
        z=true_z + torch.tensor([0.12, 0.10]),
        p=torch.tensor([0.95, 0.90]),
        N=true_I.sum(1),
        sx=torch.tensor([0.3, 0.3]),
        sy=torch.tensor([0.3, 0.3]),
        sz=torch.tensor([0.15, 0.15]),
    )
    o = C(frames, head, feat, bgA, det, jf, rn2=0.81, extra=True)
    # 1. Negative intensity is preserved (unconstrained)
    assert float(o['I_solve'][0, 2]) < 0.0, 'Unconstrained WLS must allow negative intensities'
    # 2. 1-step GN refined z moves toward true_z (away from biased prior)
    assert abs(float(o['xyz'][0, 2]) - float(true_z[0])) < abs(float(det['z'][0]) - float(true_z[0]))
    # 3. Frame-permutation symmetry of var_extra!
    perm = torch.tensor([3, 5, 1, 0, 4, 2])
    o_perm = C(frames[:, perm], head, feat, bgA, det, jf, rn2=0.81, extra=True)
    assert torch.allclose(o['var_extra'], o_perm['var_extra'], atol=1e-4, rtol=1e-4)
    # 4. Backward gradient flow into var_extra CNN and scalar head
    loss, _ = JL.jsolve_loss(o, true_I, w_bg=0.0, w_slope=0.0)
    loss.backward()
    assert C.wout.weight.grad is not None and C.wout.weight.grad.abs().sum() > 0
    assert C.head.out.weight.grad is not None and C.head.out.weight.grad.abs().sum() > 0


def test_scheme_b_crowded_pair_and_huber_robustness():
    torch.manual_seed(42)
    B, T, H, W = 1, 6, 32, 32
    solver = ImageSimMAP(CALIB, P=15, psf_template='per_angle', z_range=(0., 0.7), device='cpu', huber_tau=3.5, bg_poly=0)
    # SIM pattern: 2 angles x 3 phases
    k = torch.tensor([[-3.03, -0.06], [0.07, -3.03]])
    ang_f = torch.tensor([0, 0, 0, 1, 1, 1])
    phi_f = torch.tensor([0.2, 0.2 + 2*math.pi/3, 0.2 + 4*math.pi/3, -0.5, -0.5 + 2*math.pi/3, -0.5 + 4*math.pi/3])
    pt1 = torch.stack([k[ang_f, 0], k[ang_f, 1], phi_f, torch.full((6,), 0.92), torch.ones(6)], -1)  # [6, 5]

    # Crowded overlapping pair separated by 1.35 px at different z heights
    xt = torch.tensor([15.20, 16.45]); yt = torch.tensor([15.30, 15.80]); zt = torch.tensor([0.14, 0.26])
    Bt = torch.tensor([180.0, 150.0])
    ton = torch.tensor([-1.0, -1.0]); toff = torch.tensor([7.0, 7.0])
    pt = pt1[None].expand(2, 6, 5)
    il, _, _ = PAT.illum_at(pt, xt, yt)
    It = Bt[:, None] * il
    cx, cy, off = PI.patch_centres(xt, yt, H, W)
    g = solver.tmpl(off, zt, ang_f[None].expand(2, 6))
    b = torch.zeros(2, dtype=torch.long)
    b0 = torch.full((1, 6, H, W), 2.0)
    from simcode.solve.image_sim_map import _scatter_model
    mu_true = _scatter_model(b0, b, cx, cy, It, g, H, W)

    # Perturb initial guess by ~0.18 px laterally and +0.12 um in z
    det = dict(
        b=b,
        x=xt + torch.tensor([0.16, -0.18]),
        y=yt + torch.tensor([-0.15, 0.14]),
        z=zt + torch.tensor([0.12, 0.10]),
        sx=torch.tensor([0.35, 0.35]),
        sy=torch.tensor([0.35, 0.35]),
        sz=torch.tensor([0.20, 0.20]),
        N=It.sum(1),
    )
    out = solver.solve(mu_true, b0, 0.81, det, pt, iters=10, update_bg=False)
    err_xy = torch.hypot(out['x'] - xt, out['y'] - yt).max().item()
    err_z = (out['z'] - zt).abs().max().item()
    assert err_xy < 0.015, f'Crowded pair lateral recovery too large: {err_xy} px'
    assert err_z < 0.025, f'Crowded pair axial recovery too large: {err_z} um'
    assert (out['sx'] > 0).all() and (out['sx'] < 0.15).all()

    # Now add a bright unmodeled blinking background emitter 2.2 px away on frame 0 and compare Huber vs non-Huber!
    mu_outlier = mu_true.clone()
    mu_outlier[0, 0, 13, 14] += 180.0
    solver_plain = ImageSimMAP(CALIB, P=15, psf_template='per_angle', z_range=(0., 0.7), device='cpu', huber_tau=0.0, bg_poly=0)
    out_plain = solver_plain.solve(mu_outlier, b0, 0.81, det, pt, iters=10, update_bg=False)
    out_huber = solver.solve(mu_outlier, b0, 0.81, det, pt, iters=10, update_bg=False)
    e_plain = torch.hypot(out_plain['x'] - xt, out_plain['y'] - yt).max().item()
    e_huber = torch.hypot(out_huber['x'] - xt, out_huber['y'] - yt).max().item()
    assert e_huber < e_plain, f'Huber should beat plain WLS under outlier ({e_huber:.4f} vs {e_plain:.4f})'


def test_pattern_depth_unbiased_with_allow_neg_trough():
    rng = np.random.default_rng(0)
    n_sites = 4000
    m_true = 0.95
    # Dim emitters: A = 40 photons/frame, sigma = 15 photons/frame -> troughs fluctuate negative ~40% of the time!
    theta = rng.uniform(0, 2 * math.pi, n_sites)
    psi = np.array([0.0, 2*math.pi/3, 4*math.pi/3, 0.0, 2*math.pi/3, 4*math.pi/3])
    # 3 consecutive cycles w = 0, 6, 12 at each site
    ws = np.repeat(np.array([0, 6, 12, 18]), n_sites)
    xs = np.tile(rng.uniform(5, 100, n_sites), 4)
    ys = np.tile(rng.uniform(5, 100, n_sites), 4)
    th3 = np.tile(theta, 4)
    I_true = 40.0 * (1.0 + m_true * np.cos(th3[:, None] - psi[None, :]))
    I_obs = I_true + rng.normal(0.0, 15.0, I_true.shape)
    R = dict(
        wstart=ws, x=xs, y=ys, out=np.ones(len(ws), dtype=bool),
        I=I_obs, phot=I_obs.sum(1),
        sx=np.full(len(ws), 0.1), sy=np.full(len(ws), 0.1),
    )
    K = np.array([[3.0, 0.0], [0.0, 3.0]])
    eps = np.zeros((2, 4))
    D_strict = PE.select(R, nn_min=0.0, min_phot=100.0, allow_neg_trough=False)
    D_unb = PE.select(R, nn_min=0.0, min_phot=100.0, allow_neg_trough=True)
    m_strict, _ = PE.fit_depth(D_strict, D_strict['clean'], K, psi, np.ones(6), eps, 150, verbose=lambda *a: None)
    m_unb, _ = PE.fit_depth(D_unb, D_unb['clean'], K, psi, np.ones(6), eps, 150, verbose=lambda *a: None)
    assert abs(m_unb[0] - m_true) < 0.03, f'Expected unbiased m ~ {m_true}, got {m_unb[0]:.3f}'
    assert abs(m_strict[0] - m_true) > abs(m_unb[0] - m_true), 'Strict I>0 filter should bias dim m'


def test_sparse_gram_exact_equivalence():
    from simcode.v1net import joint_intensity as JI, sparse_gram as SG
    torch.manual_seed(7)
    Bn, Tf, H, W, S, K = 3, 6, 64, 64, 15, 3
    n = 48
    b = torch.randint(0, Bn, (n,))
    cx = torch.randint(0, W, (n,))
    cy = torch.randint(0, H, (n,))
    g = torch.rand(n, 1, S, S, dtype=torch.float64)
    w = torch.rand(Bn, Tf, H * W, dtype=torch.float64) + 0.1
    resid = torch.randn(Bn, Tf, H * W, dtype=torch.float64)
    Pk = JI.poly_basis(H, W, K, 'cpu', dtype=torch.float64)
    bg = torch.randn(Bn, Tf, H * W, dtype=torch.float64)
    u_e = torch.rand(n, Tf, dtype=torch.float64) * 50.0

    G, slot, _ = JI.design(g, b, cx, cy, Bn, H, W)
    N = G.shape[2]
    Gf = torch.cat([G, Pk[None, None].expand(Bn, 1, K, H * W)], 2).expand(Bn, Tf, N + K, H * W)
    u_full = torch.zeros(Bn, Tf, N + K, dtype=torch.float64); u_full[b, :, slot] = u_e
    mu_d = bg + torch.einsum('btj,btjq->btq', u_full, Gf)
    Gw = Gf * w[:, :, None]
    A_d = torch.einsum('btiq,btjq->btij', Gw, Gf)
    r_d = torch.einsum('btiq,btq->bti', Gw, resid)

    slot2, N2 = JI.pack(b, Bn)
    mu_s = SG.scatter_add_stamps(bg, g, b, cx, cy, u_e, H, W)
    A_s, r_s = SG.sparse_gram(g, b, slot2, cx, cy, Bn, max(N2, 1), w, resid, Pk, H, W)
    assert (mu_s - mu_d).abs().max() < 1e-11
    assert (A_s - A_d).abs().max() < 1e-11
    assert (r_s - r_d).abs().max() < 1e-11


def test_slim_p_head_and_custom_n_feat():
    """Decoupled P_head < S and custom n_feat (e.g. slimmed V1Net with 48-ch combiner output) work with exact frame symmetry."""
    from simcode.v1net.joint_learned import JointLearnedNet
    from simcode.v1net import joint_intensity as JI
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, T, H, W = 1, 6, 32, 32
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(13)
    J = JointLearnedNet(
        T=T, S=21, P_head=13, wch=32, wblk=3, ch=32, nblk=2, hidden=128, n_feat=48,
        nn_rho=0.0, nn_iter=0, w_frames='shared', bg_frames='shared', learn_bg=False,
        weight_mode='var_extra', head_mode='patch', huber_tau=3.5, bf16=False,
    ).to(dev)
    with torch.no_grad():
        J.wout.weight.normal_(0, 0.3); J.wout.bias.normal_(0, 0.3)

    jf = JI.JointIntensityFit.__new__(JI.JointIntensityFit)
    jf.S, jf.K, jf.n_irls, jf.eps, jf.ridge, jf.device = 21, 3, 3, 1e-3, 1e-6, dev
    class _StubTmpl:
        def __call__(self, dxy, z, angle=None):
            u = torch.arange(21, device=z.device, dtype=torch.float32) - 10.0
            yy, xx = torch.meshgrid(u, u, indexing='ij')
            g = torch.exp(-0.5 * ((xx[None] - dxy[:, 0, None, None])**2 + (yy[None] - dxy[:, 1, None, None])**2) / 2.0)
            return g / g.sum((-1, -2), keepdim=True)
    jf.tmpl = _StubTmpl()
    frames = torch.poisson(torch.full((B, T, H, W), 5.0, device=dev))
    head = torch.randn(B, 11, H, W, device=dev)
    feat = torch.randn(B, 48, H, W, device=dev)
    bgA = torch.full((B, H, W), 30.0, device=dev)
    det = dict(b=torch.tensor([0, 0], device=dev), x=torch.tensor([14.2, 18.7], device=dev),
               y=torch.tensor([15.3, 16.1], device=dev), z=torch.tensor([0.1, 0.2], device=dev),
               p=torch.tensor([0.95, 0.9], device=dev), N=torch.tensor([1000., 800.], device=dev),
               sx=torch.tensor([0.1, 0.1], device=dev), sy=torch.tensor([0.1, 0.1], device=dev),
               sz=torch.tensor([0.05, 0.05], device=dev))
    perm = torch.tensor([3, 5, 0, 2, 4, 1], device=dev)
    o1 = J(frames, head, feat, bgA, det, jf, rn2=2.0)
    o2 = J(frames[:, perm], head, feat, bgA, det, jf, rn2=2.0)
    assert torch.allclose(o1['var_extra'], o2['var_extra'], atol=1e-5, rtol=1e-5)
    assert torch.allclose(o1['I_solve'][:, perm], o2['I_solve'], atol=1e-4, rtol=1e-4)
    loss = (o1['I']**2).mean() + o1['ve_ratio'].mean()
    loss.backward()
    assert J.head.cin.weight.grad is not None and torch.isfinite(J.head.cin.weight.grad).all()


def test_train_jlearn_forwards_w_ve():
    """Regression test for docs/notes/BUG_w_ve_train_jlearn.md: widefield trainer must forward ve_ratio and w_ve."""
    from types import SimpleNamespace
    from simcode.v1net import train_jlearn as TJ
    torch.manual_seed(0)
    N_all, N_m, T = 5, 3, 6
    I = torch.randn(N_all, T, requires_grad=True)
    L = torch.eye(T).unsqueeze(0).expand(N_all, -1, -1).clone()
    ve_ratio = torch.full((2, 1, 8, 8), 2.0, requires_grad=True)
    o = dict(I=I, L=L, bgmap=torch.zeros(2, T, 8, 8), I_solve=I.detach(), var_solve=torch.ones(N_all, T), ve_ratio=ve_ratio)
    v = dict(ie=torch.tensor([0, 2, 4]), Ni=torch.zeros(N_m, T), bg_true=torch.zeros(2, T, 8, 8))
    cfg = dict(w_bg=0.0, w_frac=0.0, w_slope=0.0, slope_bins=None, w_solve=0.0, w_ve=0.02)
    C = SimpleNamespace(learn_bg=False)
    loss_on, parts_on = TJ.compute_train_loss(o, v, cfg, C)
    loss_off, parts_off = TJ.compute_train_loss(o, v, dict(cfg, w_ve=0.0), C)
    assert 've' in parts_on and 've' not in parts_off
    expected_ve = float(torch.log1p(torch.tensor(2.0)))
    assert abs(parts_on['ve'] - expected_ve) < 1e-5
    assert abs(float(loss_on - loss_off) - 0.02 * expected_ve) < 1e-5
    loss_on.backward()
    assert ve_ratio.grad is not None and float(ve_ratio.grad.abs().mean()) > 0


def test_sanitize_bgA():
    from simcode.v1net.joint_learned import sanitize_bgA
    bg = torch.full((2, 32, 32), 10.0)
    bg[0, 5, 5] = -100.0
    bg[0, 10, 10] = 85.0
    bg[1, 0, 0] = -40.0
    out = sanitize_bgA(bg)
    assert float(out.min()) >= 0.0
    assert float(out[0, 5, 5]) >= 4.0 and float(out[0, 10, 10]) <= 16.0
    assert float(out[0, 15, 15]) == 10.0
