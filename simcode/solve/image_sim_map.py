"""Direct image-domain multi-emitter SIM-MAP refinement (Scheme B).

Given a 6-frame window Y [B, T, H, W], estimated SIM pattern pt [n, T, 5] (with relmap already applied),
initial detections from V1Net (x0, y0, z0, sx, sy, sz) and initial mode estimates (x, y, B[, t_on, t_off])
from fast intensity-domain fringe screening, fits all emitters of a window JOINTLY in the image domain:

    mu_t(q) = bg_t(q) + sum_j B_j * o_t(t_on_j, t_off_j) * rel_{jt} * [1 + m_{jt} cos(k_{jt} . r_j - phi_{jt})] * g_{j,a(t)}(q; r_j, z_j)

using exact analytic SplinePSF derivatives (PSFTemplate.call_with_grad), exact SIM phase derivatives,
V1Net's Gaussian prior on (x, y, z), optional learned frame-shared pixel variance inflation var_extra >= 0
(from Scheme A), and optional asymmetric Huber weights on positive excess residuals (Y - mu) / sqrt(V) > huber_tau
to suppress unmodeled blinking background molecules and undetected weak emitters.

Coupled multi-emitter Levenberg-Marquardt assembles exact diagonal [n, K, K] and overlapping off-diagonal
[n_pairs, K, K] Hessian blocks (only for pairs within P pixels, avoiding dense [N, H*W] memory blow-up),
and returns refined (x, y, z, B) plus exact multi-emitter Fisher uncertainties diag(H^-1).
"""
import torch
from simcode.layers.blocks import extract_patches
from simcode.solve import pattern as PAT
from simcode.v1net import patch_int as PI
from simcode.v1net import joint_intensity as JI

T = 6


def _scatter_model(bg, b, cx, cy, I_t, g, H, W):
    """Add sum_j I_{j,t} * g_{j,t} onto bg [B, T, H, W] -> mu [B, T, H, W] (sync-free).
    I_t [n, T], g [n, 1 or T, P, P]."""
    Bn, Tf = bg.shape[:2]
    n = len(b)
    if n == 0:
        return bg.clone()
    P = g.shape[-1]
    o = torch.arange(P, device=bg.device) - P // 2
    py = cy[:, None] + o[None]                                           # [n, P]
    px = cx[:, None] + o[None]                                           # [n, P]
    valid = ((py >= 0) & (py < H))[:, :, None] & ((px >= 0) & (px < W))[:, None, :]
    flat_idx = (b[:, None, None] * (H * W)
                + py.clamp(0, H - 1)[:, :, None] * W
                + px.clamp(0, W - 1)[:, None, :]).reshape(-1)            # [n*P*P]
    g_exp = g.expand(n, Tf, P, P)
    contrib = (I_t[:, :, None, None] * g_exp * valid[:, None].to(g.dtype)).permute(0, 2, 3, 1).reshape(-1, Tf)
    mu_flat = bg.permute(0, 2, 3, 1).contiguous().reshape(Bn * H * W, Tf)
    mu_flat.index_add_(0, flat_idx, contrib)
    return mu_flat.reshape(Bn, H, W, Tf).permute(0, 3, 1, 2).contiguous()


def _assemble_batched(Hdiag, Hoff, grad, b, pi, pj, win_idx, Bn, K):
    """Pack per-window Hessians H [Bn, Nmax*K, Nmax*K] and gradients g [Bn, Nmax*K] with identity padding."""
    dev, dt = Hdiag.device, Hdiag.dtype
    n = len(b)
    n_per = [len(idx) for idx in win_idx]
    Nmax = max(n_per) if n_per else 0
    D = Nmax * K
    slot = torch.zeros(n, dtype=torch.long, device=dev)
    for idx in win_idx:
        if len(idx):
            slot[idx] = torch.arange(len(idx), device=dev)
    Hb = torch.zeros(Bn, Nmax, K, Nmax, K, device=dev, dtype=dt)
    gb = torch.zeros(Bn, Nmax, K, device=dev, dtype=dt) if grad is not None else None
    if n:
        Hb[b, slot, :, slot, :] = Hdiag
        if gb is not None:
            gb[b, slot] = grad
    if len(pi):
        pb = b[pi]; si = slot[pi]; sj = slot[pj]
        Hb[pb, si, :, sj, :] = Hoff
        Hb[pb, sj, :, si, :] = Hoff.transpose(-1, -2)
    Hm = Hb.reshape(Bn, D, D)
    Hm = 0.5 * (Hm + Hm.transpose(-1, -2))
    # Identity on padded slots
    pad = torch.ones(Bn, Nmax, device=dev, dtype=torch.bool)
    if n:
        pad[b, slot] = False
    pad_d = pad[:, :, None].expand(Bn, Nmax, K).reshape(Bn, D)
    Hm = Hm + torch.diag_embed(pad_d.to(dt))
    return Hm, (gb.reshape(Bn, D) if gb is not None else None), slot, Nmax


def _safe_cholesky_inv_diag(Hm, Hdiag, b, slot, Bn, Nmax, K):
    """Batched SPD Cholesky inverse diagonal with escalating ridge fallback (never crashes cuSOLVER eigh)."""
    dev, dt = Hm.device, Hm.dtype
    D = Nmax * K
    dH = Hm.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6)
    eye = torch.eye(D, device=dev, dtype=dt)[None]
    L, info = torch.linalg.cholesky_ex(Hm + 1e-6 * torch.diag_embed(dH))
    for r in (1e-4, 1e-2, 1e-1):
        bad = (info != 0)
        if not bool(bad.any()):
            break
        L2, info2 = torch.linalg.cholesky_ex(Hm[bad] + r * torch.diag_embed(dH[bad]) + r * eye)
        L[bad] = L2; info[bad] = info2
    ok = (info == 0)
    var = torch.zeros(Bn, Nmax, K, device=dev, dtype=dt)
    if bool(ok.any()):
        cov_ok = torch.cholesky_inverse(L[ok])
        var[ok] = cov_ok.diagonal(dim1=-2, dim2=-1).reshape(-1, Nmax, K).clamp(min=0.0)
    out = var[b, slot]
    if bool((~ok).any()):
        bad_e = (~ok)[b]
        # Safe diagonal fallback for degenerate windows
        out[bad_e] = 1.0 / Hdiag[bad_e].diagonal(dim1=-2, dim2=-1).clamp(min=1e-6)
    return out[:, :3].clamp(min=0.0).sqrt()


def _overlap_pairs(b, cx, cy, P):
    """All unordered emitter pairs (i < j) in the same window with |cx_i - cx_j| < P and |cy_i - cy_j| < P."""
    n = len(b)
    if n < 2:
        e = torch.empty(0, dtype=torch.long, device=b.device)
        return e, e
    same = (b[:, None] == b[None, :])
    near = ((cx[:, None] - cx[None, :]).abs() < P) & ((cy[:, None] - cy[None, :]).abs() < P)
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=b.device), diagonal=1)
    return torch.nonzero(same & near & upper, as_tuple=True)


def _pair_hessian(J, Wp, cx, cy, pi, pj, chunk=2048):
    """Fully vectorized exact off-diagonal blocks H_{ij} = sum_{t, q in overlap} J_i^T W_t(q) J_j [np, K, K].
    Uses already-extracted valid-masked Wp [n, T, P, P] and a single zero-padded gather + cuBLAS bmm (zero Python shift loops)."""
    npairs = len(pi)
    K, Tf, P = J.shape[1], J.shape[2], J.shape[3]
    if npairs == 0:
        return torch.zeros(0, K, K, device=J.device, dtype=J.dtype)
    dev, dt = J.device, J.dtype
    P2 = P * P
    # Weighted Jacobian of i on i's patch: [n, K, T*P2]
    Jw = (J * Wp[:, None]).reshape(-1, K, Tf * P2)
    # Zero-padded flattened J of j: [n, K*T, P2 + 1] (last slot = 0 for out-of-overlap pixels)
    Jf = J.reshape(-1, K * Tf, P2)
    Jf_pad = torch.cat([Jf, torch.zeros(Jf.shape[0], K * Tf, 1, device=dev, dtype=dt)], dim=2)
    u = torch.arange(P, device=dev)
    dx = cx[pj] - cx[pi]
    dy = cy[pj] - cy[pi]
    out = torch.empty(npairs, K, K, device=dev, dtype=dt)
    for s in range(0, npairs, chunk):
        e = min(s + chunk, npairs)
        ii = pi[s:e]; jj = pj[s:e]
        yj = u[None, :] - dy[s:e, None]                                  # [c, P]
        xj = u[None, :] - dx[s:e, None]                                  # [c, P]
        inb = ((yj >= 0) & (yj < P))[:, :, None] & ((xj >= 0) & (xj < P))[:, None, :]
        idx = torch.where(inb, yj[:, :, None] * P + xj[:, None, :], P2).reshape(e - s, P2)
        # Gather J_j shifted into i's patch coordinates: [c, K*T, P2] -> [c, K, T*P2]
        Jj_s = Jf_pad[jj].gather(2, idx[:, None, :].expand(-1, K * Tf, -1)).reshape(e - s, K, Tf * P2)
        out[s:e] = torch.bmm(Jw[ii], Jj_s.transpose(1, 2))
    return out


class ImageSimMAP:
    """Multi-emitter image-domain SIM-MAP solver (Scheme B).

    Parameters:
      calib: path to PSF calibration (.psf.zip / .json)
      P: PSF stamp size (odd integer, e.g. 15 or 21)
      psf_template: 'per_angle' (recommended for SIM with angle-dependent PSF) or 'mean'
      z_range: (z_lo, z_hi) in um
      huber_tau: >0 applies asymmetric Huber weight on positive excess residuals (Y - mu)/sqrt(V) > huber_tau
                 (suppresses unmodeled blinking background molecules & undetected weak emitters); 0 disables.
      cmult: multiplicative per-frame brightness noise c (Sigma_pix += (c * (mu - bg))^2)
      bg_poly: per-frame affine background update order (0, 1, 3)
    """

    def __init__(self, calib, P=15, psf_template='per_angle', z_range=(0.0, 0.7), device='cuda',
                 huber_tau=3.5, cmult=0.0, bg_poly=3, eps=1e-3):
        self.tmpl = PI.PSFTemplate(calib, P=P, R=PI.RENDER, z_range=z_range, device=device, mode=psf_template)
        self.P = int(P)
        self.zr = z_range
        self.device = device
        self.huber_tau = float(huber_tau)
        self.cmult = float(cmult)
        self.bg_poly = int(bg_poly)
        self.eps = float(eps)

    def _eval_emitters(self, x, y, z, B, ton, toff, pt, angle, H, W, fit_kin=False, fixed_mask=None, fixed_I=None):
        """Evaluate per-emitter I_t [n, T], stamps g [n, Tg, P, P], and Jacobian J [n, K, T, P, P]."""
        n = len(x)
        Tf = pt.shape[1]
        cx, cy, off = PI.patch_centres(x, y, H, W)
        g, gx, gy, gz = self.tmpl.call_with_grad(off, z, angle)
        if g.dim() == 3:
            g = g[:, None]; gx = gx[:, None]; gy = gy[:, None]; gz = gz[:, None]
        g = g.expand(n, Tf, self.P, self.P)
        gx = gx.expand(n, Tf, self.P, self.P)
        gy = gy.expand(n, Tf, self.P, self.P)
        gz = gz.expand(n, Tf, self.P, self.P)

        il, dil_x, dil_y = PAT.illum_at(pt, x, y)
        onf, don, doff = PAT.onfrac(ton, toff, Tf)
        I_t = B[:, None] * onf * il                                       # [n, T]

        # d(I_t * g)/d(x, y, z, B[, ton, toff])
        Jx = (B[:, None] * onf * dil_x)[:, :, None, None] * g + I_t[:, :, None, None] * gx
        Jy = (B[:, None] * onf * dil_y)[:, :, None, None] * g + I_t[:, :, None, None] * gy
        Jz = I_t[:, :, None, None] * gz
        JB = (onf * il)[:, :, None, None] * g
        cols = [Jx, Jy, Jz, JB]
        if fit_kin:
            Jton = (B[:, None] * il * don)[:, :, None, None] * g
            Jtoff = (B[:, None] * il * doff)[:, :, None, None] * g
            cols += [Jton, Jtoff]
        J = torch.stack(cols, 1)                                          # [n, K, T, P, P]
        if fixed_mask is not None and bool(fixed_mask.any()):
            if fixed_I is not None:
                I_t = torch.where(fixed_mask[:, None], fixed_I, I_t)
            J = torch.where(fixed_mask[:, None, None, None, None], torch.zeros_like(J), J)
        return I_t, g, J, cx, cy

    def _weights_and_cost(self, frames, mu, bg, rn2, var_extra, theta, theta0, prior_prec, b):
        """Pixel weights W [B, T, H, W] (Poisson + rn2 + optional var_extra + asymmetric Huber) and per-window MAP cost [B].
        Uses exact shifted-Poisson deviance V - (y + v_off) ln V (gradient == -(y - mu)/V, unbiased even for y < 0)
        with asymmetric Huber clipping for positive excess residuals z_pos > huber_tau."""
        Bn, Tf, H, W = frames.shape
        v_off = rn2 if var_extra is None else (rn2 + var_extra)
        mu_c = mu.clamp(min=self.eps)
        V = mu_c + v_off
        res = frames - mu_c
        # Shifted-Poisson deviance: exact gradient dL/dmu = -(y - mu)/V, zero at mu = y
        y_s = frames + v_off
        vy = y_s.clamp(min=self.eps)
        pois_dev = (V - vy) - y_s * (V.log() - vy.log())
        if self.huber_tau > 0:
            z_pos = res / V.sqrt()
            over = z_pos > self.huber_tau
            whub = torch.where(over, self.huber_tau / z_pos.clamp(min=1e-6), torch.ones_like(z_pos))
            pix_loss = torch.where(over, self.huber_tau * (z_pos - 0.5 * self.huber_tau), pois_dev)
        else:
            whub = torch.ones_like(V)
            pix_loss = pois_dev
        W_img = whub / V
        data_cost = pix_loss.sum((1, 2, 3))                               # [B]
        # Prior cost on (x, y, z)
        prior_e = 0.5 * ((theta[:, :3] - theta0).square() * prior_prec).sum(1)
        prior_cost = torch.zeros(Bn, device=frames.device, dtype=frames.dtype)
        if len(b):
            prior_cost.index_add_(0, b, prior_e)
        return W_img, res, data_cost + prior_cost

    def _update_bg_plane(self, frames, mu_emit, b0, W_img):
        """1-step weighted LS update of per-window, per-frame affine background plane P_k (1, x, y)."""
        if self.bg_poly == 0:
            return b0
        Bn, Tf, H, W = frames.shape
        Pk = JI.poly_basis(H, W, self.bg_poly, frames.device, frames.dtype)   # [K, HW]
        Wv = W_img.reshape(Bn, Tf, H * W)
        rv = (frames - mu_emit - b0).reshape(Bn, Tf, H * W)
        Pw = Pk[None, None] * Wv[:, :, None]                                  # [B, T, K, HW]
        A = torch.einsum('btkq,jq->btkj', Pw, Pk) + 1e-6 * torch.eye(self.bg_poly, device=frames.device)
        rhs = torch.einsum('btkq,btq->btk', Pw, rv)
        coef = torch.linalg.solve(A, rhs[..., None])[..., 0]                  # [B, T, K]
        return b0 + torch.einsum('btk,kq->btq', coef, Pk).reshape(Bn, Tf, H, W)

    def _woodbury_cmult(self, g, J, Wp, rp, I_t):
        """Exact per-emitter-frame Woodbury correction for correlated brightness noise Sigma_t += (c * I_t)^2 g g^T.
        Returns (grad_corr [n, K], Hdiag_corr [n, K, K]) to SUBTRACT from (grad, Hdiag)."""
        if self.cmult <= 0:
            return None, None
        c2I2 = (self.cmult * I_t.clamp(min=0.0)).square()                    # [n, T]
        a = (Wp * g.square()).sum((2, 3))                                    # [n, T]
        coef = c2I2 / (1.0 + c2I2 * a).clamp(min=1e-12)                      # [n, T]
        gWr = (Wp * g * rp).sum((2, 3))                                      # [n, T]
        JWg = torch.einsum('nktpq,ntpq->nkt', J, Wp * g)                     # [n, K, T]
        g_corr = (JWg * (coef * gWr)[:, None, :]).sum(2)                     # [n, K]
        H_corr = torch.einsum('nkt,nlt,nt->nkl', JWg, JWg, coef)             # [n, K, K]
        return g_corr, H_corr

    @torch.no_grad()
    def solve(self, frames, b0, rn2, det, pt, init=None, var_extra=None, iters=6, fit_kin=False,
              box_xy=1.5, damp0=1e-2, update_bg=True, prior_mode='soft', guard_xy=0.5, guard_z=0.35,
              prior_scale=1.5, fixed_mask=None, fixed_I=None):
        """Joint multi-emitter image-domain SIM-MAP over a batch of B windows.

        frames: [B, T, H, W] photoelectrons
        b0: [B, T, H, W] background start (e.g. bgA * f_t)
        rn2: [B, 1, H, W] or [B, H, W] or scalar read-noise variance
        det: dict with b, x, y, z, sx, sy, sz [n] (V1Net prior)
        pt: [n, T, 5] per-emitter pattern (already scaled by relmap if present)
        init: optional dict with x, y, z, B, t_on, t_off [n] (e.g. from intensity-domain pre-screening)
        var_extra: optional [B, 1 or T, H, W] learned extra pixel variance >= 0 (Scheme A)
        -> dict with x, y, z, B, t_on, t_off, sx, sy, sz (joint image-domain Fisher SDs), cost, mu, bg
        """
        dev, dt = frames.device, torch.float32
        frames = frames.to(dt)
        b0 = b0.to(dt)
        Bn, Tf, H, W = frames.shape
        b = det['b'].long()
        n = len(b)
        if not torch.is_tensor(rn2):
            rn2m = torch.full((Bn, 1, H, W), float(rn2), device=dev, dtype=dt)
        elif rn2.dim() == 2:
            rn2m = rn2[None, None].expand(Bn, 1, H, W).to(dt)
        elif rn2.dim() == 3:
            rn2m = rn2[:, None].to(dt)
        else:
            rn2m = rn2.to(dt)
        vx = var_extra.to(dt) if var_extra is not None else None

        x0 = det['x'].to(dt); y0 = det['y'].to(dt); z0 = det['z'].to(dt)
        if prior_mode == 'soft':
            # Calibrated soft lateral basin guard (prior_scale * sx_net) + broad z guard to prevent fringe jumps without double-counting
            sx0 = (float(prior_scale) * det['sx'].to(dt)).clamp(min=0.12, max=float(guard_xy))
            sy0 = (float(prior_scale) * det['sy'].to(dt)).clamp(min=0.12, max=float(guard_xy))
            sz0 = det['sz'].to(dt).clamp(min=float(guard_z))
        elif prior_mode == 'guard':
            sx0 = det['sx'].to(dt).clamp(min=float(guard_xy))
            sy0 = det['sy'].to(dt).clamp(min=float(guard_xy))
            sz0 = det['sz'].to(dt).clamp(min=float(guard_z))
        elif prior_mode == 'full':
            sx0 = det['sx'].to(dt).clamp(min=0.05); sy0 = det['sy'].to(dt).clamp(min=0.05); sz0 = det['sz'].to(dt).clamp(min=0.02)
        else:
            raise ValueError(f"prior_mode {prior_mode!r}: 'soft', 'guard' or 'full'")
        theta0 = torch.stack([x0, y0, z0], 1)
        prior_prec = torch.stack([1.0 / sx0.square(), 1.0 / sy0.square(), 1.0 / sz0.square()], 1)

        if n == 0:
            z0e = torch.zeros(0, device=dev, dtype=dt)
            return dict(x=z0e, y=z0e, z=z0e, B=z0e, t_on=z0e, t_off=z0e, sx=z0e, sy=z0e, sz=z0e,
                        cost=torch.zeros(Bn, device=dev, dtype=dt), mu=b0, bg=b0)

        # Initial parameters
        x = (init['x'].to(dt).clone() if (init and 'x' in init) else x0.clone())
        y = (init['y'].to(dt).clone() if (init and 'y' in init) else y0.clone())
        z = (init['z'].to(dt).clone() if (init and 'z' in init) else z0.clone()).clamp(*self.zr)
        if init and 'B' in init:
            B_em = init['B'].to(dt).clamp(min=5.0).clone()
        else:
            B_em = (det['N'].to(dt) / Tf).clamp(min=5.0) if 'N' in det else torch.full((n,), 100.0, device=dev, dtype=dt)
        ton = (init['t_on'].to(dt).clone() if (init and 't_on' in init) else torch.full((n,), -1.0, device=dev, dtype=dt))
        toff = (init['t_off'].to(dt).clone() if (init and 't_off' in init) else torch.full((n,), float(Tf + 1.0), device=dev, dtype=dt))

        # Per-frame pattern angle (for per_angle PSFTemplate)
        angle = PAT.angle_index(pt) if self.tmpl.mode == 'per_angle' else None
        K = 6 if fit_kin else 4
        lo_x = (x - box_xy).clamp(min=-0.5); hi_x = (x + box_xy).clamp(max=W - 0.5)
        lo_y = (y - box_xy).clamp(min=-0.5); hi_y = (y + box_xy).clamp(max=H - 0.5)

        bg = b0.clone()
        fmask = fixed_mask.to(dev, dtype=torch.bool) if fixed_mask is not None else None
        fI = fixed_I.to(dev, dtype=dt) if fixed_I is not None else None
        I_t, g, J, cx, cy = self._eval_emitters(x, y, z, B_em, ton, toff, pt, angle, H, W, fit_kin=fit_kin, fixed_mask=fmask, fixed_I=fI)
        mu = _scatter_model(bg, b, cx, cy, I_t, g, H, W)
        theta = torch.stack([x, y, z, B_em, ton, toff], 1) if fit_kin else torch.stack([x, y, z, B_em], 1)
        W_img, res, cost = self._weights_and_cost(frames, mu, bg, rn2m, vx, theta, theta0, prior_prec, b)

        if update_bg and self.bg_poly > 0:
            bg = self._update_bg_plane(frames, mu - bg, b0, W_img)
            mu = _scatter_model(bg, b, cx, cy, I_t, g, H, W)
            W_img, res, cost = self._weights_and_cost(frames, mu, bg, rn2m, vx, theta, theta0, prior_prec, b)

        lam = torch.full((Bn,), float(damp0), device=dev, dtype=dt)
        P = self.P
        o_px = torch.arange(P, device=dev) - P // 2

        # Group emitter indices per window once
        win_idx = [torch.nonzero(b == bi)[:, 0] for bi in range(Bn)]

        for it in range(iters):
            if it == 2 and update_bg and self.bg_poly > 0:
                bg = self._update_bg_plane(frames, mu - bg, bg, W_img)
                mu = _scatter_model(bg, b, cx, cy, I_t, g, H, W)
                W_img, res, cost = self._weights_and_cost(frames, mu, bg, rn2m, vx, theta, theta0, prior_prec, b)
            # Extract per-emitter W and res patches
            py = cy[:, None] + o_px[None]; px = cx[:, None] + o_px[None]
            valid = ((py >= 0) & (py < H))[:, :, None] & ((px >= 0) & (px < W))[:, None, :]
            Wp = extract_patches(W_img, b, cy, cx, P) * valid[:, None].float()    # [n, T, P, P]
            rp = extract_patches(res, b, cy, cx, P)                               # [n, T, P, P]

            # Per-emitter gradient [n, K] and diagonal Hessian [n, K, K] (+ exact Woodbury cmult correction)
            grad = torch.einsum('nktpq,ntpq->nk', J, Wp * rp)
            Hdiag = torch.einsum('nktpq,nltpq,ntpq->nkl', J, J, Wp)
            gc, hc = self._woodbury_cmult(g, J, Wp, rp, I_t)
            if gc is not None:
                grad = grad - gc; Hdiag = Hdiag - hc
            grad[:, :3] -= prior_prec * (theta[:, :3] - theta0)
            Hdiag[:, 0, 0] += prior_prec[:, 0]
            Hdiag[:, 1, 1] += prior_prec[:, 1]
            Hdiag[:, 2, 2] += prior_prec[:, 2]
            if fmask is not None and bool(fmask.any()):
                grad = torch.where(fmask[:, None], torch.zeros_like(grad), grad)
                eyeK = torch.eye(K, device=dev, dtype=dt)[None]
                Hdiag = torch.where(fmask[:, None, None], eyeK, Hdiag)

            # Exact off-diagonal Hessian blocks for overlapping pairs
            pi, pj = _overlap_pairs(b, cx, cy, P)
            Hoff = _pair_hessian(J, Wp, cx, cy, pi, pj)               # [np, K, K]

            # Batched per-window coupled LM solve (one GPU solve across all B windows)
            Hm, gb, slot, Nmax = _assemble_batched(Hdiag, Hoff, grad, b, pi, pj, win_idx, Bn, K)
            dH = Hm.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6)
            Hd = Hm + torch.diag_embed(lam[:, None] * dH + 1e-6)
            dp = torch.nan_to_num(torch.linalg.solve_ex(Hd, gb[..., None])[0][..., 0]).reshape(Bn, Nmax, K)
            step = dp[b, slot]

            # Per-iteration trust-region step clamp so one noisy emitter cannot blow up a window
            step_c = step.clone()
            step_c[:, 0] = step_c[:, 0].clamp(-0.35, 0.35)
            step_c[:, 1] = step_c[:, 1].clamp(-0.35, 0.35)
            step_c[:, 2] = step_c[:, 2].clamp(-0.15, 0.15)
            step_c[:, 3] = torch.maximum(torch.minimum(step_c[:, 3], theta[:, 3]), -0.5 * theta[:, 3])
            if fit_kin:
                step_c[:, 4] = step_c[:, 4].clamp(-1.0, 1.0)
                step_c[:, 5] = step_c[:, 5].clamp(-1.0, 1.0)
            tn = theta + step_c
            xn = torch.maximum(torch.minimum(tn[:, 0], hi_x), lo_x)
            yn = torch.maximum(torch.minimum(tn[:, 1], hi_y), lo_y)
            zn = tn[:, 2].clamp(*self.zr)
            Bn_ = tn[:, 3].clamp(min=1.0)
            if fit_kin:
                ton_n = tn[:, 4].clamp(-1.0, Tf - 0.25)
                toff_n = torch.maximum(tn[:, 5], ton_n + 0.25).clamp(max=Tf + 1.0)
                tn_c = torch.stack([xn, yn, zn, Bn_, ton_n, toff_n], 1)
            else:
                ton_n, toff_n = ton, toff
                tn_c = torch.stack([xn, yn, zn, Bn_], 1)

            I_n, g_n, J_n, cx_n, cy_n = self._eval_emitters(xn, yn, zn, Bn_, ton_n, toff_n, pt, angle, H, W, fit_kin=fit_kin, fixed_mask=fmask, fixed_I=fI)
            mu_n = _scatter_model(bg, b, cx_n, cy_n, I_n, g_n, H, W)
            W_n, res_n, cost_n = self._weights_and_cost(frames, mu_n, bg, rn2m, vx, tn_c, theta0, prior_prec, b)

            acc_w = cost_n < cost
            acc_e = acc_w[b]
            theta = torch.where(acc_e[:, None], tn_c, theta)
            x, y, z, B_em = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
            if fit_kin:
                ton, toff = theta[:, 4], theta[:, 5]
            I_t = torch.where(acc_e[:, None], I_n, I_t)
            g = torch.where(acc_e[:, None, None, None], g_n, g)
            J = torch.where(acc_e[:, None, None, None, None], J_n, J)
            cx = torch.where(acc_e, cx_n, cx); cy = torch.where(acc_e, cy_n, cy)
            mu = torch.where(acc_w[:, None, None, None], mu_n, mu)
            W_img = torch.where(acc_w[:, None, None, None], W_n, W_img)
            res = torch.where(acc_w[:, None, None, None], res_n, res)
            cost = torch.where(acc_w, cost_n, cost)
            lam = torch.where(acc_w, lam / 3.0, lam * 4.0).clamp(1e-6, 1e6)

        # Final exact joint multi-emitter Fisher covariance diag(H^-1)
        py = cy[:, None] + o_px[None]; px = cx[:, None] + o_px[None]
        valid = ((py >= 0) & (py < H))[:, :, None] & ((px >= 0) & (px < W))[:, None, :]
        Wp = extract_patches(W_img, b, cy, cx, P) * valid[:, None].float()
        Hdiag = torch.einsum('nktpq,nltpq,ntpq->nkl', J, J, Wp)
        _, hc = self._woodbury_cmult(g, J, Wp, torch.zeros_like(Wp), I_t)
        if hc is not None:
            Hdiag = Hdiag - hc
        Hdiag[:, 0, 0] += prior_prec[:, 0]; Hdiag[:, 1, 1] += prior_prec[:, 1]; Hdiag[:, 2, 2] += prior_prec[:, 2]
        if fmask is not None and bool(fmask.any()):
            Hdiag = torch.where(fmask[:, None, None], torch.eye(K, device=dev, dtype=dt)[None], Hdiag)
        pi, pj = _overlap_pairs(b, cx, cy, P)
        Hoff = _pair_hessian(J, Wp, cx, cy, pi, pj)
        Hm, _, slot, Nmax = _assemble_batched(Hdiag, Hoff, None, b, pi, pj, win_idx, Bn, K)
        sig_xyz = _safe_cholesky_inv_diag(Hm, Hdiag, b, slot, Bn, Nmax, K)

        return dict(x=x, y=y, z=z, B=B_em, t_on=ton, t_off=toff,
                    sx=sig_xyz[:, 0], sy=sig_xyz[:, 1], sz=sig_xyz[:, 2],
                    I_model=I_t, cost=cost, mu=mu, bg=bg)
