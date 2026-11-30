"""Physics-only joint multi-emitter per-frame intensity solve (widefield SIMFLUX, 0 learned parameters).

Given candidate emitter positions from DetectorNet (x, y, z, p, N) and its window-sum background map b_hat:
  1. Pass 0 (JointIntensityFit, 3 IRLS iterations, Poisson + read noise, NNLS, scalar per-frame offset beta_{t,0}):
     fits initial counts I_0, model mu_0, and scalar background offset beta_{t,0} (no affine plane).
  2. Empirical-Bayes excess variance (0 parameters, strictly frame-symmetric):
     computes standardized pass-0 residuals e_{0,t}(k) = clip((Y_t - mu_{0,t}) / sqrt(mu_{0,t} + rn^2), -8, 8),
     averages e_{0,t}^2 over the T frames of the window, smooths spatially with a 2D Gaussian (sigma = 1.5 px,
     matching the PSF core), and sets
       lambda(k) = clip(smooth(mean_t e_{0,t}^2)(k) - 1, 0, lam_max),
       var_extra(k) = mean_t(mu_{0,t} + rn^2) * lambda(k),
     with a frame-symmetric Huber guard w_H(k) = min(1, huber_tau / |mean_t((Y_t - mu_{0,t}) / sqrt(V_{0,t}))|)
     for single-pixel outliers (e.g. hot pixels).
  3. Unconstrained sparse weighted least squares:
       (H^T W_t H) I_{.,t} = H^T W_t (Y_t - b_t)
     (allowing negative trough frames so modulation stays unbiased) and exact sandwich variance
       v_{j,t} = [G_t^{-1} (H^T W_t^2 V_t H) G_t^{-1}]_{jj}.
  4. Returns I_{j,t} and diagonal Cholesky factor L_j = diag(sqrt(v_{j,t})); real-data excess brightness scatter c
     is calibrated per movie in Stage 3 (pattern_estimation.estimate_brightness_noise).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import templates as PI
from . import irls as JI
from . import sparse_gram as SG


def sanitize_bgA(bgA, mad_k=6.0):
    """Per-FOV clamp of DetectorNet's window background map to [max(0, med - k*MAD), med + k*MAD]."""
    B = bgA.shape[0]
    flat = bgA.reshape(B, -1)
    med = flat.median(dim=1, keepdim=True).values
    mad = (flat - med).abs().median(dim=1, keepdim=True).values * 1.4826
    hi = med + mad_k * mad.clamp(min=1.0)
    lo = (med - mad_k * mad.clamp(min=1.0)).clamp(min=0.0)
    return flat.clamp(min=lo, max=hi).reshape_as(bgA)


def spd_solve(A, r, ridge=1e-6):
    """Symmetric positive definite solve A u = r with relative diagonal jitter; returns u and Cholesky factor L."""
    d = A.diagonal(dim1=-2, dim2=-1)
    Ar = A + ridge * torch.diag_embed(d.clamp(min=1e-30))
    L, info = torch.linalg.cholesky_ex(Ar)
    if bool((info > 0).any()):
        for mul in (1e-4, 1e-2, 1.):
            L2, i2 = torch.linalg.cholesky_ex(A + mul * torch.diag_embed(d.clamp(min=1e-12)))
            bad = info > 0
            L = torch.where(bad[..., None, None], L2, L)
            info = torch.where(bad, i2, info)
            if not bool((info > 0).any()):
                break
    return torch.cholesky_solve(r[..., None], L)[..., 0], L


def _gauss_kernel2d(sigma, device, dtype):
    radius = max(1, int(math.ceil(3.0 * sigma)))
    ax = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g1 = torch.exp(-0.5 * (ax / sigma) ** 2)
    g2 = g1[:, None] * g1[None, :]
    g2 = g2 / g2.sum()
    return g2[None, None], radius


def residual_excess_variance(frames, mu0, v_base, sigma_s=1.5, lam_max=20.0, huber_tau=3.5, e_clip=8.0):
    """0-parameter frame-symmetric empirical-Bayes pixel weights from pass-0 standardized residuals.

    Works for both widefield [B, T, H, W] and 4Pi [B, T, C, H, W] (frame axis is always dim 1).
    Returns (W, var_extra, ve_ratio):
      W         : pixel weights [same shape as frames] = w_H / (v_base + var_extra)
      var_extra : frame-shared excess variance [B, 1, ..., H, W]
      ve_ratio  : dimensionless excess-variance ratio lambda [B, 1, ..., H, W] in [0, lam_max]
    """
    is_4pi = (frames.dim() == 5)
    if is_4pi:
        B, T, C, H, W = frames.shape
        y = frames.permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
        m = mu0.permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
        vb = v_base.permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
    else:
        B, T, H, W = frames.shape
        y, m, vb = frames, mu0, v_base

    v_scale = vb.mean(dim=1, keepdim=True)
    if sigma_s > 0.0 and lam_max > 0.0:
        e0 = ((y - m) / vb.sqrt()).clamp(-e_clip, e_clip)
        e2_bar = e0.square().mean(dim=1, keepdim=True)                # [N, 1, H, W]
        kern, rad = _gauss_kernel2d(sigma_s, y.device, y.dtype)
        s = F.conv2d(F.pad(e2_bar, (rad, rad, rad, rad), mode='reflect'), kern)
        ve_ratio = (s - 1.0).clamp(0.0, float(lam_max))
    else:
        ve_ratio = torch.zeros_like(v_scale)

    var_extra = v_scale * ve_ratio                                    # [N, 1, H, W]
    V0 = vb + var_extra                                               # [N, T, H, W]
    if huber_tau > 0.0:
        rmean = ((y - m) / V0.sqrt()).mean(dim=1, keepdim=True).abs()
        whub = torch.where(rmean > huber_tau, huber_tau / rmean.clamp(min=1e-6), torch.ones_like(rmean))
        Wt = whub / V0
    else:
        Wt = 1.0 / V0

    if is_4pi:
        Wt = Wt.reshape(B, C, T, H, W).permute(0, 2, 1, 3, 4)
        var_extra = var_extra.reshape(B, C, 1, H, W).permute(0, 2, 1, 3, 4)
        ve_ratio = ve_ratio.reshape(B, C, 1, H, W).permute(0, 2, 1, 3, 4)
    return Wt, var_extra, ve_ratio


class JointIntensitySolve(nn.Module):
    """0-parameter physics widefield joint intensity solver (pass-0 IRLS + empirical-Bayes residual WLS + sandwich variance)."""

    def __init__(self, T=6, S=21, bg_poly=1, n_irls0=3, ridge=1e-6, eps=1e-3,
                 residual_sigma=1.5, lam_max=20.0, huber_tau=3.5, bg_sanitize=True):
        super().__init__()
        if bg_poly not in (0, 1):
            raise ValueError(f'JointIntensitySolve bg_poly {bg_poly}: 0 (none) or 1 (scalar offset per frame)')
        self.T = int(T)
        self.S = int(S)
        self.K = int(bg_poly)
        self.n_irls0 = int(n_irls0)
        self.ridge = float(ridge)
        self.eps = float(eps)
        self.residual_sigma = float(residual_sigma)
        self.lam_max = float(lam_max)
        self.huber_tau = float(huber_tau)
        self.bg_sanitize = bool(bg_sanitize)

    @staticmethod
    def make_fitter(calib, S=21, bg_poly=1, n_irls0=3, psf_template='mean', device='cuda'):
        """Pass-0 fixed-weight joint IRLS fitter (its PSFTemplate is shared by JointIntensitySolve)."""
        return JI.JointIntensityFit(calib, S=S, bg_poly=bg_poly, n_irls=n_irls0, device=device, psf_template=psf_template)

    @torch.no_grad()
    def forward(self, frames, bgA, det, jf, rn2=0., extra=False):
        """frames [B, T, H, W] (photons), bgA [B, H, W] detector window bg map, det dict (b, x, y, z, N, ...),
        jf = make_fitter(), rn2 read-noise variance map [B, H, W] or scalar.
        -> dict(I [n, T], L [n, T, T], sig [n, T], var_solve, vif, overlap, bg_t, bgmap, xyz, I0, var_extra, ve_ratio, ...)."""
        K, eps = self.K, self.eps
        angle = None
        Bn, Tf, H, W = frames.shape
        HW = H * W
        dev, dt = frames.device, torch.float32
        b = det['b'].long()
        x, y, z = det['x'].float(), det['y'].float(), det['z'].float()
        n = len(b)
        yv = frames.to(dt).reshape(Bn, Tf, HW)
        rn2m = (rn2 if torch.is_tensor(rn2) else torch.tensor(float(rn2), device=dev)).to(dt)
        rn2v = rn2m.reshape(Bn, 1, HW) if rn2m.dim() >= 2 else rn2m
        if self.bg_sanitize:
            bgA = sanitize_bgA(bgA.to(dt))
        f = PI.frame_fractions(frames)
        b0 = (bgA.to(dt)[:, None] * f[:, :, None, None]).reshape(Bn, Tf, HW)
        Pk = JI.poly_basis(H, W, K, dev, dt)

        # ---- pass 0: fixed-weight joint IRLS fit (Poisson + read noise, NNLS, scalar offset beta_{t,0})
        o0 = jf.fit(frames, bgA, b, x, y, z, rn2=rn2m, N_init=det.get('N'), angle=angle, cov=False, cond=False)
        mu0 = o0['mu'].reshape(Bn, Tf, HW)
        poly0 = torch.einsum('btk,kq->btq', o0['bg_coef'], Pk) if K else torch.zeros_like(mu0)
        g, cx, cy = o0['stamps']
        I0 = o0['I']

        # ---- empirical-Bayes excess-variance pixel weights (0 parameters, frame-symmetric)
        rs = lambda v: v.reshape(Bn, Tf, H, W)
        v_base_img = (mu0.clamp(min=eps) + rn2v).reshape(Bn, Tf, H, W)
        Wt_img, var_extra_img, ve_ratio_img = residual_excess_variance(
            frames.to(dt), rs(mu0), v_base_img,
            sigma_s=self.residual_sigma, lam_max=self.lam_max, huber_tau=self.huber_tau,
        )
        Wt = Wt_img.reshape(Bn, Tf, HW)
        var_extra = var_extra_img.expand(Bn, Tf, H, W).reshape(Bn, Tf, HW)

        # ---- unconstrained sparse WLS solve (background anchored to pass-0 scalar offset)
        bl_solve = b0 + poly0
        Pk_solve = Pk[:0]
        use_sparse = (H * W >= 4096 and H * W > 2 * self.S * self.S)
        if use_sparse:
            slot, N_raw = JI.pack(b, Bn)
            N = max(N_raw, 1)
            mask = torch.zeros(Bn, N, device=dev, dtype=dt)
            if n:
                mask[b, slot] = 1.
            geom = o0['geom'] if (o0.get('geom') is not None and jf.S == self.S) else None
            if geom is None:
                geom = SG.geometry(g, b, cx, cy, Tf, H, W, dt, pairs=SG._overlap_pairs_s(b, cx, cy, self.S))
            pairs = (geom['pi'], geom['pj']) if n else None
            pad = (1 - mask)[:, None].expand(Bn, Tf, N)
            A, r = SG.sparse_gram(g, b, slot, cx, cy, Bn, N, Wt, yv - bl_solve, Pk_solve, H, W, pairs=pairs, geom=geom)
            Gf = None
        else:
            G, slot, mask = JI.design(g, b, cx, cy, Bn, H, W)
            N = G.shape[2]
            Gf = G.expand(Bn, Tf, N, HW)
            pad = (1 - mask)[:, None].expand(Bn, Tf, N)
            Gw = Gf * Wt[:, :, None]
            A = torch.einsum('btiq,btjq->btij', Gw, Gf)
            r = torch.einsum('btiq,btq->bti', Gw, yv - bl_solve)
            pairs = geom = None

        keep = 1 - pad
        A = A * keep[..., :, None] * keep[..., None, :] + torch.diag_embed(pad)
        r = r * keep
        dA = A.diagonal(dim1=-2, dim2=-1)
        u, Lf = spd_solve(A, r, self.ridge)
        I1 = u[b, :, slot]

        # ---- exact sandwich variance: diag(A^{-1} (H^T W^2 V H) A^{-1})
        if use_sparse:
            mu1 = SG.scatter_add_stamps(bl_solve + 0., g, b, cx, cy, I1, H, W) if n else bl_solve
            V = mu1.clamp(min=eps) + rn2v + var_extra
            Ainv = torch.cholesky_inverse(Lf)
            Mm, _ = SG.sparse_gram(g, b, slot, cx, cy, Bn, N, Wt * Wt * V, None, Pk_solve, H, W, pairs=pairs, geom=geom)
        else:
            mu1 = bl_solve + torch.einsum('btj,btjq->btq', u, Gf)
            V = mu1.clamp(min=eps) + rn2v + var_extra
            Ainv = torch.cholesky_inverse(Lf)
            Mm = torch.einsum('btiq,btjq->btij', Gf * (Wt * Wt * V)[:, :, None], Gf)
        C = Ainv @ Mm @ Ainv
        var = C.diagonal(dim1=-2, dim2=-1)[b, :, slot].clamp(min=1e-6)
        sig = var.sqrt()
        L = torch.diag_embed(sig)
        vif = (Ainv.diagonal(dim1=-2, dim2=-1) * dA)[b, :, slot]
        Aoff = A[..., :N, :N].abs().sum(-1) - dA[..., :N]
        ovl = (Aoff / dA[..., :N].clamp(min=1e-30))[b, :, slot]
        pix = cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)
        bg_t = bl_solve[b, :, pix]
        xyz = torch.stack([x, y, z], 1)

        out = dict(
            n_unconverged=o0['n_unconverged'],
            I=I1, L=L, sig=sig, I_solve=I1, var_solve=var,
            vif=vif, overlap=ovl, bg_t=bg_t, bgmap=rs(b0),
            xyz=xyz, I0=I0,
            var_extra=var_extra_img, ve_ratio=ve_ratio_img,
        )
        if extra:
            out.update(Wt=Wt, fitted_bg=rs(bl_solve), mu=mu1, V=V, N=N, slot=slot)
        return out

    @torch.no_grad()
    def own_readout(self, o, frames, b, x, y, z, jf, angle=None):
        """Per-frame intensity of extra low-p detections with joint-set emitters fixed:
        I = <W g, y - mu> / <W g, g>, var = <W^2 V g^2> / <W g, g>^2 (sandwich) -> I, var [n, T]."""
        from simcode.layers.blocks import extract_patches
        Bn, Tf, H, W = frames.shape
        if len(b) == 0:
            z0 = frames.new_zeros(0, Tf)
            return z0, z0
        g, cx, cy = JI.stamps(jf.tmpl, x, y, z, angle, (H, W))
        bl = b.long()
        res = frames.float().reshape(Bn, Tf, -1) - o['mu']
        Wt, V = o['Wt'], o['V']
        S = g.shape[-1]
        o_px = torch.arange(S, device=frames.device) - S // 2
        py = cy[:, None] + o_px[None]
        px = cx[:, None] + o_px[None]
        valid = (((py >= 0) & (py < H))[:, :, None] & ((px >= 0) & (px < W))[:, None, :]).to(g.dtype)
        g_exp = g.expand(len(bl), Tf, S, S) * valid[:, None]
        W_p = extract_patches(Wt.reshape(Bn, Tf, H, W), bl, cy, cx, S) * valid[:, None]
        r_p = extract_patches(res.reshape(Bn, Tf, H, W), bl, cy, cx, S)
        V_p = extract_patches(V.reshape(Bn, Tf, H, W), bl, cy, cx, S)
        g2 = g_exp.square()
        num = (g_exp * W_p * r_p).sum((2, 3))
        den = (g2 * W_p).sum((2, 3)).clamp(min=1e-30)
        vv = (g2 * W_p.square() * V_p).sum((2, 3))
        return num / den, vv / den.square()


def det_dict(r, sel=None):
    """Detector rows -> det dict for JointIntensitySolve (optionally subset sel)."""
    keys = ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz', 'bg')
    return {k: (r[k] if sel is None else r[k][sel]) for k in keys if k in r}
