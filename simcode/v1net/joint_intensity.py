"""Joint pure-intensity fit per 6-frame window (alternative to the learned per-frame intensities of V1NetI / PatchIntNet).

Positions are FIXED at network A's detections (the frozen V1Net base: x, y, z, sx, sy, sz, window N, window bg map; the pipeline's
detection rule, decode_rules 'merge'); only the per-frame intensities I_{j,t} (>= 0) and a smooth per-frame background correction are
fitted, per window b and frame t independently:

    mu_t(q) = sum_j I_{j,t} g_j(q) + b0_t(q) + sum_k c_{t,k} P_k(q)

  * g_j: the PSF template of detection j (patch_int.PSFTemplate: the calibration spline at A's sub-pixel offset and height, divided by
    its sum on the simulator's 41 x 41 render support = the 'detected' photon labels, psf_sum convention), pasted into the window at
    round(x_A), round(y_A) and CLIPPED to the FOV (an emitter at the FOV edge keeps its on-support units: I = its full on-support
    photons; only the information decreases). Stamp size S (default 41 = the label support; smaller S only saves time and cuts tails
    that the labels count -> a fixed known bias, so 41 is the default). 'per_angle' templates give one g per frame.
  * b0_t = A's window-sum background map (A's bg channel at every pixel) x f_t, f_t = the frame's share of the window's FOV median
    levels (patch_int.frame_fractions; the same per-frame background start as network B), a FIXED map.
  * P_k: a per-window, per-frame smooth correction (bg_poly = 0: none; 1: constant; 3: 1, x, y (default); 6: + x^2, xy, y^2), coordinates
    scaled to [-1, 1] over the window; free sign (no constraint). On a large FOV the same basis per tile (tile the image with a halo
    of S // 2 px: the dense per-window design below is the 64 x 64 evaluation scenes' / tiles' formulation).
Solve: Poisson-weighted least squares by IRLS, weights 1 / (max(mu, eps) + rn^2) (Poisson + Gaussian read noise; rn^2 map or scalar),
mu from the previous iterate (start: A's window N split by f_t), n_irls iterations (default 4); each weighted NNLS (I >= 0, c free) by
a batched active-set projected Newton (Cholesky of the normal equations restricted to the free set; drop negatives, release the
fixed variable with the largest positive gradient, until KKT holds). The normal matrix is small (one unknown per emitter per frame
+ the K background coefficients) and couples only emitters whose stamps overlap. A weak ridge lam * diag(A) (ridge = 1e-6, relative)
only for numerical safety; it changes no estimate measurably (stated in RESULT.md).
Covariance: the Fisher information F = G W G^T at the final mu (W = 1 / (mu + rn^2)), inverted with the background coefficients
(marginalised): var(I_{j,t}) = (F^-1)_jj. Frames are independent given the positions, so the 6 x 6 block per emitter is diagonal.
Conditioning: per emitter the variance inflation factor vif = (F^-1)_jj F_jj (>= 1; 1 = isolated, large = an ill-conditioned close
pair whose split is poorly determined), and the condition number of the Jacobi-scaled F per window-frame.
Position uncertainty (posunc): a fixed-position intensity fit under a position error is biased low (template mismatch). Per emitter
(isolated approximation, weights W of the fit), the expected ratio kappa = E_delta[<g(x_A), g(x_A + delta)>_W / <g(x_A), g(x_A)>_W]
over delta ~ N(0, diag(s^2)), s = A's sx, sy, sz x pos_scale, by the unscented transform (6 sigma points +- sqrt(3) s per axis);
the corrected estimate I / kappa, and var_pos = I^2 Var_delta[ratio] / kappa^2 added to the Fisher variance.
"""
import math
import warnings
import torch

from .patch_int import PSFTemplate, frame_fractions, patch_centres, RENDER
from . import sparse_gram as SG

T = 6


# ------------------------------------------------------------------------------------------------ design
def stamps(tmpl, x, y, z, angle=None, shape=None):
    """templates g [n, 1 or T, S, S] (S = tmpl.P) at A's positions, centre pixels cx, cy (round of x, y)."""
    if shape is None:
        cx, cy = x.float().round().long(), y.float().round().long()
        off = torch.stack([x.float() - cx, y.float() - cy], 1)
    else:
        cx, cy, off = patch_centres(x.float(), y.float(), *shape)
    g = tmpl(off, z, angle)
    g = torch.where(g > 1e-12, g, torch.zeros_like(g))       # far tails: no float32 denormals (very slow CPU LAPACK / matmul)
    return (g[:, None] if g.dim() == 3 else g), cx, cy


def pack(b, nb):
    """flat detections with window index b -> slot index s within the window, the max count per window."""
    b = b.long()
    order = torch.argsort(b, stable=True)
    cnt = torch.bincount(b, minlength=nb)
    start = torch.cumsum(cnt, 0) - cnt
    slot = torch.empty_like(b)
    slot[order] = torch.arange(len(b), device=b.device) - start[b[order]]
    return slot, int(cnt.max()) if len(b) else 0


def design(g, b, cx, cy, nb, H, W):
    """dense per-window design G [nb, Tg, N, H*W] (stamps pasted at (cx, cy), clipped to the FOV), slot index of every detection,
    mask [nb, N] (1 = a detection in that slot)."""
    n, Tg, S, _ = g.shape
    slot, N = pack(b, nb)
    G = torch.zeros(nb, Tg, max(N, 1), H*W, device=g.device, dtype=g.dtype)
    mask = torch.zeros(nb, max(N, 1), device=g.device, dtype=g.dtype)
    if n == 0:
        return G, slot, mask
    o = torch.arange(S, device=g.device) - S//2
    py = cy[:, None] + o[None]; px = cx[:, None] + o[None]                    # [n, S]
    vy = (py >= 0) & (py < H); vx = (px >= 0) & (px < W)
    v = vy[:, :, None] & vx[:, None, :]                                       # [n, S, S]
    pix = (py.clamp(0, H - 1)[:, :, None]*W + px.clamp(0, W - 1)[:, None, :])  # [n, S, S]
    jj, sy, sx = torch.nonzero(v, as_tuple=True)
    q = pix[jj, sy, sx]
    for t in range(Tg):
        G[b[jj].long(), t, slot[jj], q] = g[jj, t, sy, sx]
    mask[b.long(), slot] = 1.
    return G, slot, mask


def poly_basis(H, W, K, device, dtype=torch.float32):
    """[K, H*W] smooth background basis (K = 0, 1, 3, 6), coordinates in [-1, 1]."""
    if K == 0:
        return torch.zeros(0, H*W, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=device, dtype=dtype), torch.linspace(-1, 1, W, device=device, dtype=dtype),
                            indexing='ij')
    terms = [torch.ones_like(xx), xx, yy, xx*xx, xx*yy, yy*yy]
    if K not in (1, 3, 6):
        raise ValueError(f'bg_poly {K}: 0, 1, 3 or 6')
    return torch.stack(terms[:K]).reshape(K, H*W)


def bg_start(bgA_map, frames):
    """b0 [B, T, H, W] = A's window-sum background map x the per-frame share f_t (frame_fractions)."""
    return bgA_map[:, None]*frame_fractions(frames)[:, :, None, None]


# ------------------------------------------------------------------------------------------------ solver
def _chol_solve(A, r):
    L, info = torch.linalg.cholesky_ex(A)
    bad = info > 0
    if bad.any():        # numerically singular despite the ridge: add more diagonal on those systems only
        d = A.diagonal(dim1=-2, dim2=-1).abs().mean(-1).clamp(min=1e-12)
        A2 = A + (bad.float()*d*1e-3)[..., None, None]*torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
        L, info = torch.linalg.cholesky_ex(A2)
    return torch.cholesky_solve(r[..., None], L)[..., 0]


def nnls(A, r, cons, ridge=1e-6, iters=50, tol=1e-9):
    """batched min 0.5 u^T A u - r^T u s.t. u_i >= 0 where cons_i (bool [M, n] or [n]); unconstrained elsewhere. A [M, n, n] SPD,
    padded unknowns must have A_ii = 1, r_i = 0. Active set: free = all at start; per iteration solve on the free set, drop free
    constrained variables that went negative (all at once), else release the fixed one with the largest positive gradient (per system)
    until KKT holds. Returns the iterate, its free mask and a per-system convergence flag."""
    M, n, _ = A.shape
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    d = A.diagonal(dim1=-2, dim2=-1).clamp(min=1e-30)
    A = A + ridge*torch.diag_embed(d)
    cons = cons.expand(M, n) if cons.dim() == 1 else cons
    free = torch.ones(M, n, dtype=torch.bool, device=A.device)
    u = torch.zeros(M, n, device=A.device, dtype=A.dtype)
    converged = torch.zeros(M, dtype=torch.bool, device=A.device)
    for _ in range(iters):
        fm = free.to(A.dtype)
        Af = A*fm[:, :, None]*fm[:, None, :] + eye*(1 - fm)[:, :, None]
        uf = _chol_solve(Af, r*fm)
        neg = (uf < 0) & cons & free
        u = torch.where(neg, 0., uf)
        grad = r - (A*u[:, None, :]).sum(-1)                 # -dL/du: > 0 means increasing u would lower the objective
        gfix = torch.where(~free, grad/d.sqrt(), torch.full_like(grad, -1.))
        best, k = gfix.max(1)
        rel = best > tol*(r.abs()/d.sqrt()).amax(1).clamp(min=1e-30)
        dropped = neg.any(1)
        rel = rel & ~dropped
        converged = ~(dropped | rel)
        if converged.all():
            break
        free = free & ~neg
        free[rel.nonzero()[:, 0], k[rel]] = True
    if not converged.all():
        # A drop on the last iteration can already be optimal (e.g. disjoint stamps).
        # Check the KKT residual of the returned iterate, including free-sign terms.
        free = torch.where(converged[:, None], free, ~cons | (u > 0))
        grad = r - (A @ u[..., None]).squeeze(-1)
        residual = torch.where(free, grad.abs(), grad.clamp(min=0))
        scale = (r.abs() / d.sqrt()).amax(1, keepdim=True)
        roundoff = 8 * torch.finfo(A.dtype).eps * (r.abs() + (A.abs() @ u.abs()[..., None]).squeeze(-1))
        converged |= (residual <= tol * scale * d.sqrt() + roundoff).all(1)
    if not converged.all():
        warnings.warn(f'NNLS iteration cap: {int((~converged).sum())} of {M} systems did not converge',
                      RuntimeWarning, stacklevel=2)
    return u, free, converged


class JointIntensityFit:
    """Joint pure-intensity fit (module doc). fit(frames, bgA_map, b, x, y, z, ...) -> dict per detection."""

    def __init__(self, calib, S=RENDER, bg_poly=3, n_irls=4, ridge=1e-6, eps=1e-3, device='cuda', psf_template='mean',
                 z_range=(0., 0.7)):
        self.tmpl = PSFTemplate(calib, P=S, R=RENDER, z_range=z_range, device=device, mode=psf_template)
        self.S, self.K, self.n_irls, self.ridge, self.eps, self.device = S, int(bg_poly), int(n_irls), float(ridge), float(eps), device

    @torch.no_grad()
    def fit(self, frames, bgA_map, b, x, y, z, rn2=0., N_init=None, angle=None, sxyz=None, pos_scale=1.0, cov=True, cond=True,
            neighbour_fixed=None, b0=None):
        """frames [B, T, H, W] (photons), bgA_map [B, H, W] (A's window-sum bg channel), detections b, x, y, z [n] (window index, px, um),
        rn2: read-noise variance map [B, H, W] / scalar, N_init [n] (A's window N: the IRLS start, split by f_t; None: 0), angle [n, T]
        pattern angle per frame ('per_angle' templates), sxyz [n, 3] A's position sigmas (-> the position-uncertainty variant).
        b0: optional [B, T, H, W] fixed background maps replacing A's split map (diagnostics: the true background).
        neighbour_fixed: optional [n, T] intensities of the detections used as a fixed neighbour model (hybrid: only the own
        intensity is fitted, the others subtracted at these values; None = the joint fit).
        -> dict I [n, T], sig [n, T] (Fisher), bg_coef [B, T, K], vif [n, T], cond [B, T], free [n, T], and with sxyz: kappa [n, T],
        I_pc = I / kappa, sig_pc (Fisher + position variance)."""
        dev, dt = frames.device, torch.float32
        B, Tf, H, W = frames.shape
        y_ = frames.to(dt).reshape(B, Tf, H*W)
        b = b.long()
        g, cx, cy = stamps(self.tmpl, x, y, z, angle, (H, W))
        g_dt = g.to(dt)
        Pk = poly_basis(H, W, self.K, dev, dt)
        use_sparse = (H * W >= 4096 and H * W > 2 * self.S * self.S)
        if use_sparse:
            slot, N_raw = pack(b, B)
            N = max(N_raw, 1)
            mask = torch.zeros(B, N, device=dev, dtype=dt)
            if len(b):
                mask[b, slot] = 1.
            pairs = SG._overlap_pairs_s(b, cx, cy, self.S)
            Gf = None
        else:
            G, slot, mask = design(g_dt, b, cx, cy, B, H, W)              # [B, Tg, N, HW]
            N = G.shape[2]
            Gf = torch.cat([G, Pk[None, None].expand(B, G.shape[1], self.K, H*W)], 2).expand(B, Tf, N + self.K, H*W)
            pairs = None
        b0 = (bg_start(bgA_map.to(dt), frames.to(dt)) if b0 is None else b0.to(dt)).reshape(B, Tf, H*W)
        rn2m = (rn2 if torch.is_tensor(rn2) else torch.tensor(float(rn2), device=dev)).to(dt)
        rn2m = rn2m.reshape(B, 1, H*W) if rn2m.dim() >= 2 else rn2m
        f = frame_fractions(frames)                                         # [B, T]
        u = torch.zeros(B, Tf, N + self.K, device=dev, dtype=dt)
        if N_init is not None and len(b):
            u[b, :, slot] = (N_init.to(dt)[:, None]*f[b]).clamp(min=0)
        cons = torch.cat([torch.ones(N, dtype=torch.bool, device=dev), torch.zeros(self.K, dtype=torch.bool, device=dev)])
        pad = torch.cat([1 - mask, torch.zeros(B, self.K, device=dev)], 1)[:, None].expand(B, Tf, N + self.K)   # padded slots
        resid = y_ - b0
        fixed_model = None
        if neighbour_fixed is not None:          # hybrid: the model of all OTHER detections at fixed intensities
            fixed_model = torch.zeros(B, Tf, N, device=dev, dtype=dt)
            fixed_model[b, :, slot] = neighbour_fixed.to(dt)
        if fixed_model is not None:              # weights from the fixed neighbour model (+ the bg coefficients)
            u[..., :N] = fixed_model
        n_unconverged = 0
        converged = torch.ones(B * Tf, dtype=torch.bool, device=dev)

        def _eval_mu(uu):
            if not use_sparse:
                return b0 + torch.einsum('btj,btjq->btq', uu, Gf)
            bg_p = b0 + (torch.einsum('btk,kq->btq', uu[..., N:], Pk) if self.K else 0.)
            return SG.scatter_add_stamps(bg_p, g_dt, b, cx, cy, uu[b, :, slot], H, W) if len(b) else bg_p

        for it in range(self.n_irls):
            mu = _eval_mu(u)
            w = 1./(mu.clamp(min=self.eps) + rn2m)                          # [B, T, HW]
            if use_sparse:
                A, r = SG.sparse_gram(g_dt, b, slot, cx, cy, B, N, w, resid, Pk, H, W, pairs=pairs)
            else:
                Gw = Gf*w[:, :, None]
                A = torch.einsum('btiq,btjq->btij', Gw, Gf)
                r = torch.einsum('btiq,btq->bti', Gw, resid)
            if fixed_model is not None:
                # hybrid / independent: (1) the bg coefficients with ALL detections at the fixed model m, (2) each detection's own
                # intensity alone: I_j = max(0, (r_j - sum_{k != j} A_jk m_k - A_jc c) / A_jj)
                Aee, Aec, Acc = A[..., :N, :N], A[..., :N, N:], A[..., N:, N:]
                m = fixed_model
                if self.K:
                    rc = r[..., N:] - torch.einsum('btjc,btj->btc', Aec, m)
                    c = torch.linalg.solve(Acc + 1e-9*torch.eye(self.K, device=dev), rc[..., None])[..., 0]
                else:
                    c = torch.zeros(B, Tf, 0, device=dev, dtype=dt)
                dE = Aee.diagonal(dim1=-2, dim2=-1)
                rj = r[..., :N] - torch.einsum('btjk,btk->btj', Aee, m) + dE*m - torch.einsum('btjc,btc->btj', Aec, c)
                Ij = (rj/dE.clamp(min=1e-30)).clamp(min=0)*(1 - pad[..., :N])
                own = torch.cat([Ij, c], -1)
                free = torch.cat([Ij > 0, torch.ones_like(c, dtype=torch.bool)], -1).reshape(B*Tf, -1)
                u = torch.cat([m, c], -1)
                continue
            A = A*(1 - pad)[..., :, None]*(1 - pad)[..., None, :] + torch.diag_embed(pad)
            r = r*(1 - pad)
            sol, free, converged = nnls(A.reshape(B*Tf, N + self.K, N + self.K), r.reshape(B*Tf, -1), cons, ridge=self.ridge)
            n_unconverged += int((~converged).sum())
            u = sol.reshape(B, Tf, N + self.K)
        if fixed_model is not None:
            u_model, u = u, own
        out = dict(converged=converged.view(B, Tf), n_unconverged=n_unconverged, I=u[b, :, slot], bg_coef=u[..., N:], free=free.reshape(B, Tf, -1)[b, :, slot])
        mu = _eval_mu(u if fixed_model is None else u_model)
        out['mu'] = mu.reshape(B, Tf, H, W)
        if cov:
            w = 1./(mu.clamp(min=self.eps) + rn2m)
            if use_sparse:
                A, _ = SG.sparse_gram(g_dt, b, slot, cx, cy, B, N, w, None, Pk, H, W, pairs=pairs)
            else:
                A = torch.einsum('btiq,btjq->btij', Gf*w[:, :, None], Gf)
            if fixed_model is not None:     # own intensity given the neighbours and the bg: 1 / A_jj
                out['sig'] = A[..., :N, :N].diagonal(dim1=-2, dim2=-1).clamp(min=1e-30).rsqrt()[b, :, slot]
                out['vif'] = torch.ones_like(out['sig'])
                cov = False
        if cov:
            A = A*(1 - pad)[..., :, None]*(1 - pad)[..., None, :] + torch.diag_embed(pad)
            dA = A.diagonal(dim1=-2, dim2=-1)
            A = A + self.ridge*torch.diag_embed(dA)
            L, info = torch.linalg.cholesky_ex(A)
            Ai = torch.cholesky_inverse(L) if not bool((info > 0).any()) else torch.linalg.pinv(A, hermitian=True)
            var = Ai.diagonal(dim1=-2, dim2=-1)
            out['sig'] = var[b, :, slot].clamp(min=0).sqrt()
            out['vif'] = (var*dA)[b, :, slot]
            if cond:
                sc = dA.clamp(min=1e-30).rsqrt()
                As = A*sc[..., :, None]*sc[..., None, :]
                ev = torch.linalg.eigvalsh(As)
                out['cond'] = ev[..., -1]/ev[..., 0].clamp(min=1e-30)
            out['w'] = w
        if sxyz is not None and len(b):
            k, vr = self.position_kappa(x, y, z, sxyz*pos_scale, angle, out['w'].reshape(B, Tf, H, W), b, cx, cy, g)
            out['kappa'] = k
            out['I_pc'] = out['I']/k.clamp(min=0.2)
            if cov:
                out['sig_pc'] = (out['sig']**2/k.clamp(min=0.2)**2 + out['I_pc']**2*vr).sqrt()
        out.pop('w', None)
        return out

    @torch.no_grad()
    def position_kappa(self, x, y, z, s, angle, w, b, cx, cy, g0):
        """expected ratio kappa [n, T] = E[<g_A, g(x_A + delta)>_W] / <g_A, g_A>_W and Var of the ratio, delta ~ N(0, diag s^2)
        (unscented transform, 6 sigma points); weights W of the fit at the stamp pixels (clipped stamps: outside-FOV pixels weight 0)."""
        n, Tg, S, _ = g0.shape
        B, Tf, H, W = w.shape
        o = torch.arange(S, device=w.device) - S//2
        py = cy[:, None] + o[None]; px = cx[:, None] + o[None]
        v = (((py >= 0) & (py < H))[:, :, None] & ((px >= 0) & (px < W))[:, None, :]).float()
        ws = w[b.long()[:, None, None, None], torch.arange(Tf, device=w.device)[None, :, None, None],
               py.clamp(0, H - 1)[:, None, :, None], px.clamp(0, W - 1)[:, None, None, :]]*v[:, None]      # [n, T, S, S]
        gA = g0.expand(n, Tf, S, S)
        den = (gA*gA*ws).sum((2, 3)).clamp(min=1e-30)
        rs = []
        h = math.sqrt(3.)
        for ax in range(3):
            for sgn in (-1., 1.):
                d = torch.zeros(n, 3, device=w.device); d[:, ax] = sgn*h*s[:, ax].float()
                cx2 = cx.float(); cy2 = cy.float()
                off = torch.stack([x.float() + d[:, 0] - cx2, y.float() + d[:, 1] - cy2], 1)
                gt = self.tmpl(off, z.float() + d[:, 2], angle)
                gt = (gt[:, None] if gt.dim() == 3 else gt).expand(n, Tf, S, S)
                rs.append((gA*gt*ws).sum((2, 3))/den)
        R = torch.stack(rs)                       # [6, n, T]
        kappa = R.mean(0)
        return kappa, R.var(0, unbiased=False)/kappa.clamp(min=0.2)**2
