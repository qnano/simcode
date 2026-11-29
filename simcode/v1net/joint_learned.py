"""Joint multi-emitter per-frame intensity solve with LEARNED weights ('jsolve', model C).

Network A (the frozen 6-frame V1Net base: detections by the offset-aware merge rule, x / y / z + sigmas, window N, window bg map) gives
the emitters of a window; C estimates their per-frame intensities I_{j,t} JOINTLY, as the fixed-weight joint fit
(simcode.v1net.joint_intensity, 'jfit'), but with learned weights, a learned background and a learned calibrated covariance:

  model per window b and frame t:  y_t(q) ~ sum_j I_{j,t} g_{j,t}(q) + bg_t(q) + sum_k c_{t,k} P_k(q)

  * g_{j,t}: the PSF template at A's position (patch_int.PSFTemplate, detected-photon units, S x S stamp pasted at round(x), round(y),
    clipped to the FOV; 'mean' or 'per_angle' templates), optionally at a learned refined position (refine=True, see below).
  * bg_t: b0_t = A's window bg map x f_t (the per-frame share of the FOV median levels, as B and jfit), or A's own per-frame bg
    maps for a bg_frames = 6 base (a_bg_frames; forward bg_t0), also the background of pass 0, + a learned per-pixel
    correction (bg_frames, below); P_k the affine per-frame correction of jfit (bg_poly = 3: 1, x, y), fitted.
  * Pass 0 (no gradient): the fixed-weight joint fit (JointIntensityFit, n_irls0 IRLS iterations, Poisson weights, NNLS) -> mu0, I0.
  * Weight / background net (full window, conv): inputs = the frames, A's head and projected feature maps, the pass-0 emitter model
    image, the pass-0 weighted residual, b0 -> per-pixel log-weight map(s) m(q) and the bg correction (zero-initialised).
    Learned weights W_t(q) = exp(m(q)) / (mu0_t(q) + rn^2)  (= jfit's last-iteration Poisson weights at m = 0).
    w_frames 'per_frame' (default): one learned log-weight map per frame; 'shared': one map per window (all frames).
    learn_bg False (2026-11-27): no learned correction, bg_t = b0_t (+ the fitted affine terms), and no background loss in train_jlearn.
    bg_frames 'per_frame' (default): bg_t = b0_t + q_t sqrt(b0_t + 1), a learned per-pixel, per-frame map; 'shared': one correction
    of A's window bg map split by f_t, bg_t = (bg_A + q sqrt(bg_A + 1)) f_t. bg_coarse > 1 (default 1 = off): q averaged on cells of
    bg_coarse px, interpolated bilinearly.
    bg_qmax > 0 (default 0 = off): soft bound of the correction, q = bg_qmax tanh(q_raw / bg_qmax). logw_soft (default False): the
    log-weights bounded by logw_clamp tanh(raw / logw_clamp) instead of the hard clamp (which has no gradient beyond the bound);
    logw_center (default False): the raw log-weight map minus its pixel mean per window and map before the bound (a common per-frame
    offset is irrelevant to the per-frame WLS).
    Modulation: the NLL alone rewards shrinking the per-frame intensities towards the window mean (data-dependent weights / bg maps
    and the scale correction can implement it: fraction slope 0.96 -> 0.75 within 1000 steps, with per-frame maps and also with
    shared maps + coarse bg); the w_slope loss term (below) holds the fraction slope at 1.
  * Learned solve (differentiable): weighted LS  A u = r, A = Gf^T W Gf, r = Gf^T W (y - bg) per window-frame (Cholesky; the gradient
    flows through torch.linalg.cholesky / cholesky_solve into W and q). Soft nonnegativity: nn_iter re-solves with a quadratic penalty
    nn_rho x A_jj on the intensities that are negative in the previous solve (the active set is not differentiated). solve='nnls'
    (inference option): the exact active-set NNLS of jfit with the learned weights (no gradient).
    Any weights give an unbiased solve when the model (positions, bg) is right; the learned W can only trade variance and
    template-mismatch bias.
  * Solve statistics per emitter and frame: the sandwich covariance of the weighted LS under Poisson + read noise,
    A^-1 (Gf^T W^2 V Gf) A^-1 (V = mu + rn^2; = the Fisher inverse when W = 1 / V), its marginal var_solve, the variance inflation
    vif = (A^-1)_jj A_jj, the neighbour overlap sum_{k != j} |A_jk| / A_jj, the weighted residual energy of the core 5 x 5 pixels.
  * Per-emitter head (B-style patch trunk, P x P patches of: frames, A's head / projected features, the model image of the OTHER
    emitters, the weighted residual after the solve, the own template g, offset maps, valid mask; + scalars: the solve statistics,
    A's sigmas, p, N, z, offsets) -> the intensity correction and the covariance:
      dI_mode 'scale' (default): I_t = exp(s_j) I_solve,t, one learned per-emitter factor (the per-frame FRACTIONS of the solve are kept
        exactly: no modulation compression by the correction; corrects the template-mismatch bias, cf. jfit's kappa);
      dI_mode 'full': + c dI_t, a free per-frame additive correction (as B; can compress the modulation).
      Covariance Sigma = diag(var_solve,t exp(2 a_t)) + r_j^2 I I^T + v v^T (I detached in the rank-1 term: the covariance must not
        pull the mean): the learned per-frame inflation, a learned relative common-mode (scale) error r_j (position / template
        mismatch is common to all frames of an emitter) and a free rank-1 term v = c u; L = cholesky(Sigma) (the pass-1 rows' L).
  * refine=True (default off): a bounded position step (dx, dy, dz) = refine_max tanh(.) from a second patch trunk on the pass-0
    maps, applied to the templates to first order (g + sum_k delta_k dg/dtheta_k, central differences), trained through the solve.

Loss (jsolve_loss): full-covariance Gaussian NLL of the true per-frame detected N_i (patch_int.nll_full) / 6 on the detections matched to
labels, + w_bg x mean (bg_t - bg_true,t)^2 / (bg_true,t + 1) over all pixels (the learned map, without the fitted affine terms),
+ w_frac x the squared error of the per-frame fractions (optional), + w_slope x (OLS slope of the estimated on the true
per-frame fractions in the batch - 1)^2 (optional; a shrinking estimator has slope < 1, an unbiased one 1); slope_bins: the same
per bin of the true window photons (mean over the bins with >= slope_min emitters). Unmatched / split detections take part in the solve as emitters
(they take flux and enter the neighbour model) but have no target.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, extract_patches, norm_photons
from .covariance import correlations
from . import patch_int as PI
from . import joint_intensity as JI
from . import sparse_gram as SG

T = 6


# ------------------------------------------------------------------------------------------------ linear algebra
def spd_solve(A, r, ridge=1e-6):
    """A u = r for SPD A [..., n, n] (relative ridge on the diagonal) -> u, the Cholesky factor (of the ridged A)."""
    d = A.diagonal(dim1=-2, dim2=-1).clamp(min=1e-30)
    A2 = A + ridge*torch.diag_embed(d)
    L, info = torch.linalg.cholesky_ex(A2)
    if bool((info > 0).any()):
        bad = (info > 0).to(A.dtype)
        A2 = A2 + (bad*d.mean(-1)*1e-3)[..., None, None]*torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
        L, info = torch.linalg.cholesky_ex(A2)
    return torch.cholesky_solve(r[..., None], L)[..., 0], L


def propagate_position(L, response, cov_xyz):
    """Return marginal I Cholesky, conditional I|xy Cholesky and standardized xy coupling."""
    K = response @ torch.linalg.cholesky(cov_xyz)

    def factor(extra):
        # QR of [L, extra]^T retains the noise floor even for nearly collinear,
        # high-amplitude coupling columns in an ill-conditioned crowded fit.
        _, R = torch.linalg.qr(torch.cat((L, extra), -1).mT, mode='reduced')
        return R.mT * R.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)

    return factor(K), factor(K[:, :, 2:]), K[:, :, :2]


def chol_cov(D, r, I, v, jitter=1e-4):
    """L = cholesky(diag(D) + r^2 I I^T + v v^T) [n, T, T] (D [n, T] > 0, r [n], I, v [n, T])."""
    S = torch.diag_embed(D) + (r[:, None, None]**2)*I[:, :, None]*I[:, None, :] + v[:, :, None]*v[:, None, :]
    S = S + torch.diag_embed(jitter*D.mean(1, keepdim=True).expand_as(D))
    L, info = torch.linalg.cholesky_ex(S)
    if bool((info > 0).any()):
        S = S + torch.diag_embed(1e-2*D.mean(1, keepdim=True).expand_as(D))*(info > 0).float()[:, None, None]
        L, info = torch.linalg.cholesky_ex(S)
    return L


# ------------------------------------------------------------------------------------------------ modules
class PatchTrunk(nn.Module):
    """B's patch trunk: conv on P x P patches + ResBlocks -> 4 x 4 pooled features + scalars -> MLP -> nout (zero-initialised)."""

    def __init__(self, cin, nsc, nout, ch=64, nblk=4, hidden=192):
        super().__init__()
        self.cin = nn.Conv2d(cin, ch, 3, padding=1)
        self.blk = nn.Sequential(*[ResBlock(ch, 1 + (i % 2)) for i in range(nblk)])
        self.down = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(),
                                  nn.AdaptiveAvgPool2d(4))
        self.mlp = nn.Sequential(nn.Linear(ch*16 + nsc, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, nout)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, sc, bf16=True):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16 and x.is_cuda):
            h = self.blk(F.gelu(self.cin(x)))
            h = self.mlp(torch.cat([self.down(h).flatten(1), sc], 1))
        return self.out(h.float())


class ScalarHead(nn.Module):
    """Lightweight per-emitter MLP head on solve statistics only (Scheme A: no 21x21 spatial conv trunk)."""

    def __init__(self, nsc, nout, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(nsc, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, nout)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, sc):
        return self.out(self.mlp(sc.float()))


def sanitize_bgA(bgA, k_mad=6.0):
    """Guard against unsupervised V1Net bg spikes on empty (p=0) pixels (where GMM gives zero gradient).
    Clamps per-FOV bgA [B, H, W] to [max(0, med - k*MAD), med + k*MAD] with MAD >= 1.0 e-/window."""
    B = bgA.shape[0]
    flat = bgA.reshape(B, -1)
    med = flat.median(dim=1).values[:, None, None]
    mad = (flat - med.reshape(B, 1)).abs().median(dim=1).values[:, None, None].clamp(min=1.0)
    lo = (med - k_mad * mad).clamp(min=0.0)
    hi = med + k_mad * mad
    return bgA.clamp(min=lo, max=hi)


class JointLearnedNet(nn.Module):
    """Model C (module doc). forward(frames, head, feat, bgA, det, jf, rn2, angle=None) with jf = make_fitter(...)."""
    NHEAD = 11

    def __init__(self, T=T, S=21, wch=48, wblk=4, ch=64, nblk=4, n_proj=16, hidden=192, n_feat=256, bg_poly=3, n_irls0=3,
                 nn_rho=1.0, nn_iter=3, ridge=1e-6, eps=1e-3, dI_mode='scale', refine=False, refine_max=(0.25, 0.25, 0.08),
                 bf16=True, input_scale=0.01, input_offset=3., w_frames='per_frame', bg_frames='per_frame', bg_coarse=1, position_cov=False,
                 learn_bg=True, logw_clamp=4.0, logw_soft=False, logw_center=False, bg_qmax=0.0,
                 weight_mode='logw', head_mode='patch', pos_gn_iters=0, pos_gn_max=(0.5, 0.5, 0.25), huber_tau=0.0, scale_free=True, P_head=None, bg_sanitize=None):
        super().__init__()
        for k_, v_ in (('w_frames', w_frames), ('bg_frames', bg_frames)):
            if v_ not in ('shared', 'per_frame'):
                raise ValueError(f"{k_} {v_!r}: 'shared' or 'per_frame'")
        self.w_frames, self.bg_frames, self.bg_coarse = w_frames, bg_frames, int(bg_coarse)
        if dI_mode not in ('scale', 'full'):
            raise ValueError(f"dI_mode {dI_mode!r}: 'scale' or 'full'")
        self.T, self.S, self.K, self.n_irls0 = T, int(S), int(bg_poly), int(n_irls0)
        self.P = int(S) if P_head is None else int(P_head)
        if self.P < 5 or self.P > self.S or (self.P % 2 == 0):
            raise ValueError(f'P_head={self.P} must be odd in [5, S={self.S}]')
        self.nn_rho, self.nn_iter, self.ridge, self.eps, self.dI_mode = float(nn_rho), int(nn_iter), float(ridge), float(eps), dI_mode
        self.refine, self.bf16 = bool(refine), bf16
        self.register_buffer('refine_max', torch.tensor(refine_max, dtype=torch.float32))
        self.input_scale, self.input_offset = input_scale, input_offset
        self.register_buffer('head_mu', torch.zeros(self.NHEAD)); self.register_buffer('head_sd', torch.ones(self.NHEAD))
        self.register_buffer('feat_mu', torch.zeros(n_feat)); self.register_buffer('feat_sd', torch.ones(n_feat))
        self.register_buffer('stats_set', torch.zeros(()))
        if weight_mode not in ('logw', 'var_extra'):
            raise ValueError(f"weight_mode {weight_mode!r}: 'logw' or 'var_extra'")
        if head_mode not in ('patch', 'scalar'):
            raise ValueError(f"head_mode {head_mode!r}: 'patch' or 'scalar'")
        self.weight_mode, self.head_mode = weight_mode, head_mode
        self.pos_gn_iters = int(pos_gn_iters)
        self.register_buffer('pos_gn_max', torch.tensor(pos_gn_max, dtype=torch.float32), persistent=False)
        self.huber_tau = float(huber_tau)
        self.scale_free = bool(scale_free)
        self.w_shared_sym = (weight_mode == 'var_extra' and w_frames == 'shared')
        self.bg_sanitize = (weight_mode == 'var_extra') if bg_sanitize is None else bool(bg_sanitize)
        self.proj = nn.Conv2d(n_feat, n_proj, 1)
        nA = T + self.NHEAD + n_proj                                  # frames (normalised), A's head, projected features
        # weight / background net (full window)
        wcin_ch = (self.NHEAD + n_proj + 5) if self.w_shared_sym else (nA + 3*T)
        self.wcin = nn.Conv2d(wcin_ch, wch, 3, padding=1)
        self.wblk = nn.Sequential(*[ResBlock(wch, (1, 2, 4, 1, 2, 1)[i % 6]) for i in range(wblk)])
        self.nw = T if w_frames == 'per_frame' else 1
        # learn_bg False (2026-11-27): no learned background correction; the solve's background is the start b0 (the detection network's
        # per-frame maps, or its window map x f_t) plus the fitted per-window affine terms (bg_poly). A learned per-pixel correction can
        # form emitter-shaped bumps that absorb the flux of a few % of the emitters (the scale-floor oscillation of the bg_frames runs).
        self.learn_bg = bool(learn_bg)
        # logw_clamp (2026-11-27): bound of the learned log-weights m (W = exp(m) / (mu0 + rn^2), relative to the pass-0 inverse Poisson
        # variance); default 4 = the original range
        self.logw_clamp = float(logw_clamp)
        self.nq = (T if bg_frames == 'per_frame' else 1) if self.learn_bg else 0
        # logw_soft / logw_center (2026-11-28): the hard clamp of the log-weights has zero gradient beyond the bound; a common per-frame offset
        # of m is irrelevant to the per-frame WLS (a null direction), so the raw output can drift below -logw_clamp everywhere and the weights
        # are then frozen at uniform Poisson weights (the m25 / m1809 final runs). logw_soft: m = c tanh(raw / c) (c = logw_clamp, keeps the
        # gradient); logw_center: the raw output minus its per-(window, map) pixel mean before the bound (removes the null direction).
        self.logw_soft, self.logw_center = bool(logw_soft), bool(logw_center)
        # bg_qmax (2026-11-28, 0 = off): soft bound of the learned bg correction q (bg = b0 + q sqrt(b0 + 1)): q = qmax tanh(q_raw / qmax)
        self.bg_qmax = float(bg_qmax)
        if self.bg_qmax < 0: raise ValueError('bg_qmax must be >= 0')
        self.wout = nn.Conv2d(wch, self.nw + self.nq, 1)
        nn.init.zeros_(self.wout.weight); nn.init.zeros_(self.wout.bias)
        if self.weight_mode == 'var_extra':
            with torch.no_grad():
                self.wout.bias[:self.nw].fill_(-3.0)       # softplus(-3)^2 ~ 0.0023 e^2: step 0 = exact Poisson WLS
        # per-emitter head
        cin_e = nA + 2*T + 4
        self.position_cov = position_cov
        self.nsc = (3 if position_cov else 0) + 6*T + 2 + 1 + 3 + 1 + 1 + 1
        if self.head_mode == 'scalar':
            self.head = ScalarHead(self.nsc, 1 + T + T + 1 + T, hidden=max(64, hidden // 3))
        else:
            self.head = PatchTrunk(cin_e, self.nsc, 1 + T + T + 1 + T, ch, nblk, hidden)
        if self.refine:
            self.rhead = PatchTrunk(cin_e, 2*T + 2 + 1 + 3 + 1 + 1, 3, ch, max(2, nblk//2), hidden//2)

    # -------------------------------------------------------------- inputs
    @torch.no_grad()
    def set_input_stats(self, head, feat):
        self.head_mu.copy_(head.mean((0, 2, 3))); self.head_sd.copy_(head.std((0, 2, 3)).clamp(min=1e-4))
        self.feat_mu.copy_(feat.mean((0, 2, 3))); self.feat_sd.copy_(feat.std((0, 2, 3)).clamp(min=1e-4))
        self.stats_set.fill_(1.)

    def a_inputs(self, frames, head, feat):
        nh = (head - self.head_mu[None, :, None, None])/self.head_sd[None, :, None, None]
        nf = self.proj((feat - self.feat_mu[None, :, None, None])/self.feat_sd[None, :, None, None])
        return torch.cat([(frames.float() - self.input_offset)*self.input_scale, nh, nf], 1)

    @staticmethod
    def make_fitter(calib, S=21, bg_poly=3, n_irls0=3, psf_template='mean', device='cuda'):
        """the pass-0 fixed-weight joint fit (its PSFTemplate is C's template)."""
        return JI.JointIntensityFit(calib, S=S, bg_poly=bg_poly, n_irls=n_irls0, device=device, psf_template=psf_template)

    # -------------------------------------------------------------- pieces
    def _patch_inputs(self, aI, model, wres, g, b, cx, cy, I_own):
        """patch channels [n, C, P, P]: A inputs, norm model of the OTHER emitters (model - own I g), weighted residual, g / max g, dx, dy,
        valid. aI [B, nA, H, W], model / wres [B, T, H, W], g [n, Tg, P, P], I_own [n, T]."""
        H, W = model.shape[-2:]
        P = self.P
        q = extract_patches(torch.cat([aI, model, wres], 1), b, cy, cx, P)
        nA = aI.shape[1]
        o = torch.arange(P, device=g.device) - P//2
        vy = ((cy[:, None] + o[None]) >= 0) & ((cy[:, None] + o[None]) < H)
        vx = ((cx[:, None] + o[None]) >= 0) & ((cx[:, None] + o[None]) < W)
        valid = (vy[:, :, None] & vx[:, None, :]).float()
        if g.shape[-1] != P:
            c0 = (g.shape[-1] - P)//2
            g = g[..., c0:c0 + P, c0:c0 + P]
        ge = g.expand(len(b), self.T, P, P)*valid[:, None]
        others = q[:, nA:nA + self.T] - I_own[:, :, None, None]*ge
        gm = ge.mean(1)
        gn = gm/gm.amax((1, 2), keepdim=True).clamp(min=1e-12)
        of = torch.arange(P, device=g.device, dtype=torch.float32) - P//2
        return torch.cat([q[:, :nA], norm_photons(others), q[:, nA + self.T:], gn[:, None],
                          (of[None, None, :].expand(len(b), P, P))[:, None]/(P//2), (of[None, :, None].expand(len(b), P, P))[:, None]/(P//2),
                          valid[:, None]], 1), valid

    def _template_grads(self, tmpl, x, y, z, angle, cx, cy, h=(0.05, 0.05, 0.02)):
        """central-difference derivatives of the stamps w.r.t. x, y (px), z (um) at fixed centre pixels -> [3, n, Tg, S, S]."""
        out = []
        for k in range(3):
            gs = []
            for sgn in (1., -1.):
                xx, yy, zz = x.float().clone(), y.float().clone(), z.float().clone()
                (xx, yy, zz)[k].add_(sgn*h[k])
                g = tmpl(torch.stack([xx - cx, yy - cy], 1), zz, angle)
                gs.append(g[:, None] if g.dim() == 3 else g)
            out.append((gs[0] - gs[1])/(2*h[k]))
        return torch.stack(out)

    @torch.no_grad()
    def _pos_gn_refine(self, jf, yv, bl, poly0, Wt, b, x, y, z, sx, sy, sz, I_cur, angle, shape, iters=1):
        """Damped block-diagonal per-emitter 3x3 Gauss-Newton refinement of (x, y, z) across all T frames
        using V1Net's Gaussian prior and exact analytic PSFTemplate.call_with_grad derivatives."""
        Bn, Tf, H, W = shape
        n = len(b)
        if n == 0 or iters <= 0:
            g, cx, cy = JI.stamps(jf.tmpl, x, y, z, angle, (H, W))
            return x, y, z, g, cx, cy
        xr, yr, zr = x.float().clone(), y.float().clone(), z.float().clone()
        x0, y0, z0 = x.float(), y.float(), z.float()
        # Prior precision diagonal (clamp tiny sigmas for numerical stability)
        px0 = 1.0 / sx.float().clamp(min=0.05).square()
        py0 = 1.0 / sy.float().clamp(min=0.05).square()
        pz0 = 1.0 / sz.float().clamp(min=0.02).square()
        P = jf.tmpl.P
        o_px = torch.arange(P, device=yv.device) - P // 2
        I_pos = I_cur.float().clamp(min=0.0)
        z_lo, z_hi = jf.tmpl.zr
        y_img = yv.reshape(Bn, Tf, H, W)
        bg_img = (bl + poly0).reshape(Bn, Tf, H, W)
        W_img = Wt.reshape(Bn, Tf, H, W)
        for _ in range(iters):
            cx, cy, off = PI.patch_centres(xr, yr, H, W)
            g, gx, gy, gz = jf.tmpl.call_with_grad(off, zr, angle)
            if g.dim() == 3:
                g = g[:, None]; gx = gx[:, None]; gy = gy[:, None]; gz = gz[:, None]
            # Build full-frame model from current stamps + I_pos
            mu = bg_img.clone()
            py = cy[:, None] + o_px[None]; px = cx[:, None] + o_px[None]
            vy = (py >= 0) & (py < H); vx = (px >= 0) & (px < W)
            valid = vy[:, :, None] & vx[:, None, :]
            jj, sy_i, sx_i = torch.nonzero(valid, as_tuple=True)
            py_v = py[jj, sy_i]; px_v = px[jj, sx_i]; bj = b[jj]
            g_exp = g.expand(n, Tf, P, P)
            contrib = I_pos[jj] * g_exp[jj, :, sy_i, sx_i]             # [nnz, Tf]
            flat_idx = bj * (H * W) + py_v * W + px_v
            mu_flat = mu.permute(0, 2, 3, 1).reshape(Bn * H * W, Tf)
            mu_flat.index_add_(0, flat_idx, contrib)
            res = y_img - mu                                            # [Bn, Tf, H, W]
            # Extract W and res patches [n, Tf, P, P]
            W_p = extract_patches(W_img, b, cy, cx, P) * valid[:, None].float()
            r_p = extract_patches(res, b, cy, cx, P)
            # Stack J = [gx, gy, gz, g] -> [n, 4, Tf, P, P]: jointly fits (dx, dy, dz, dlogI) so brightness-defocus coupling is exact!
            dg = torch.stack([gx, gy, gz, g], 1).expand(n, 4, Tf, P, P)
            IW = I_pos[:, None, :, None, None] * W_p[:, None]           # [n, 1, Tf, P, P]
            grad = (dg * IW * r_p[:, None]).sum((2, 3, 4))              # [n, 4]
            # Prior gradient on (x, y, z)
            grad[:, 0] -= px0 * (xr - x0)
            grad[:, 1] -= py0 * (yr - y0)
            grad[:, 2] -= pz0 * (zr - z0)
            I2W = (I_pos.square()[:, :, None, None] * W_p)              # [n, Tf, P, P]
            Hmat = torch.einsum('nktpq,nltpq,ntpq->nkl', dg, dg, I2W)
            Hmat[:, 0, 0] += px0; Hmat[:, 1, 1] += py0; Hmat[:, 2, 2] += pz0
            dH = Hmat.diagonal(dim1=-2, dim2=-1).clamp(min=1e-6)
            Hmat = Hmat + torch.diag_embed(0.05 * dH + 1e-4)
            step = torch.nan_to_num(torch.linalg.solve_ex(Hmat, grad[..., None])[0][..., 0])
            dxyz = torch.maximum(torch.minimum(step[:, :3], self.pos_gn_max), -self.pos_gn_max)
            xr = (xr + dxyz[:, 0]).clamp(0.0, W - 1.0)
            yr = (yr + dxyz[:, 1]).clamp(0.0, H - 1.0)
            zr = (zr + dxyz[:, 2]).clamp(z_lo, z_hi)
            I_pos = I_pos * (1.0 + step[:, 3].clamp(-0.5, 0.5))[:, None]
        g, cx, cy = JI.stamps(jf.tmpl, xr, yr, zr, angle, (H, W))
        return xr, yr, zr, g, cx, cy

    @torch.no_grad()
    def _position_response(self, jf, xyz, angle, b, cx, cy, shape, Ainv, Gw, residual, weights, u, slot):
        """Own dI/d(position estimate) for the local linear fit at fixed W, penalties and learned corrections.

        Differentiate the normal equations: du = A^-1 (dG W residual - G W dG^T u).
        Only one emitter moves at once. Clip derivative stamps exactly like the fit stamps.
        """
        B, H, W = shape
        deriv = self._template_grads(jf.tmpl, *xyz.T, angle, cx, cy)
        influence = Ainv @ Gw
        result = []
        for dg in deriv:
            grid, _, _ = JI.design(dg, b, cx, cy, B, H, W)
            n = grid.shape[2]
            residual_term = (grid * (weights*residual)[:, :, None]).sum(-1)
            template_term = (grid * influence[:, :, :n]).sum(-1)
            response = Ainv.diagonal(dim1=-2, dim2=-1)[:, :, :n]*residual_term - u[:, :, :n]*template_term
            result.append(response[b, :, slot])
        return torch.stack(result, -1)

    # -------------------------------------------------------------- forward
    def forward(self, frames, head, feat, bgA, det, jf, rn2=0., angle=None, solve='soft', extra=False, bg_t0=None):
        """frames [B, T, H, W] (photons), head / feat: A's maps (patch_int.a_maps), bgA [B, H, W] A's window bg map, det: dict b, x, y, z,
        p, N, sx, sy, sz [n] (A's detections of the joint set), jf: make_fitter(), rn2 read-noise variance map [B, H, W] or scalar,
        angle [n, T] (per_angle templates), bg_t0 [B, T, H, W]: A's per-frame background maps (a bg_frames = T base, a_bg_frames) as
        the start of the per-frame background instead of bgA x f_t (None: bgA x f_t). -> dict I [n, T], L [n, T, T], sig [n, T], I_solve, var_solve, vif, scale, bg_t [n, T]
        (per-frame bg per pixel at the detection), bgmap [B, T, H, W] (learned map b0 + q, without the affine terms), xyz (refined
        positions) (+ extra: W, mu, Gf ... for fixed-neighbour read-outs of other detections)."""
        Tn, K, eps = self.T, self.K, self.eps
        Bn, Tf, H, W = frames.shape
        HW = H*W
        dev, dt = frames.device, torch.float32
        b = det['b'].long(); x, y, z = det['x'].float(), det['y'].float(), det['z'].float()
        n = len(b)
        yv = frames.to(dt).reshape(Bn, Tf, HW)
        rn2m = (rn2 if torch.is_tensor(rn2) else torch.tensor(float(rn2), device=dev)).to(dt)
        rn2v = rn2m.reshape(Bn, 1, HW) if rn2m.dim() >= 2 else rn2m
        if self.bg_sanitize and bg_t0 is None:
            bgA = sanitize_bgA(bgA.to(dt))
        f = PI.frame_fractions(frames)
        b0 = (bgA.to(dt)[:, None]*f[:, :, None, None] if bg_t0 is None else bg_t0.to(dt)).reshape(Bn, Tf, HW)
        Pk = JI.poly_basis(H, W, K, dev, dt)
        # ---- pass 0: fixed-weight joint fit (no gradient)
        with torch.no_grad():
            o0 = jf.fit(frames, bgA, b, x, y, z, rn2=rn2m, N_init=det['N'], angle=angle, cov=False, cond=False,
                        b0=None if bg_t0 is None else bg_t0.to(dt))
            mu0 = o0['mu'].reshape(Bn, Tf, HW)
            poly0 = torch.einsum('btk,kq->btq', o0['bg_coef'], Pk) if K else torch.zeros_like(mu0)
            model0 = mu0 - b0 - poly0
            wres0 = ((yv - mu0)/(mu0.clamp(min=eps) + rn2v).sqrt()).clamp(-8, 8)/2
            g, cx, cy = JI.stamps(jf.tmpl, x, y, z, angle, (H, W))                       # [n, Tg, S, S]
            I0 = o0['I']
        aI = self.a_inputs(frames, head, feat)
        rs = lambda v: v.reshape(Bn, Tf, H, W)
        if self.w_shared_sym:
            # Strictly frame-symmetric inputs: blind to per-frame Poisson noise & SIM modulation
            wres0_img = rs(wres0)
            xw = torch.cat([norm_photons(frames.float().mean(1, keepdim=True)), aI[:, Tf:],
                            norm_photons(rs(model0).mean(1, keepdim=True)),
                            wres0_img.pow(2).mean(1, keepdim=True).sqrt(),
                            wres0_img.mean(1, keepdim=True),
                            norm_photons(rs(b0).mean(1, keepdim=True))], 1)
        else:
            xw = torch.cat([aI, norm_photons(rs(model0)), rs(wres0), norm_photons(rs(b0))], 1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            hw = self.wblk(F.gelu(self.wcin(xw)))
        wo = self.wout(hw.float())
        if self.bg_coarse > 1 and self.nq:     # bg correction on a coarse grid (cells of bg_coarse px, bilinear): no emitter-scale structure
            qc = F.adaptive_avg_pool2d(wo[:, self.nw:], (max(1, round(H/self.bg_coarse)), max(1, round(W/self.bg_coarse))))
            wo = torch.cat([wo[:, :self.nw], F.interpolate(qc, size=(H, W), mode='bilinear', align_corners=False)], 1)
        wo = wo.reshape(Bn, self.nw + self.nq, HW)
        if self.bg_qmax > 0 and self.nq:
            wo = torch.cat([wo[:, :self.nw], self.bg_qmax*torch.tanh(wo[:, self.nw:]/self.bg_qmax)], 1)
        var_extra = None
        if self.weight_mode == 'var_extra':
            v_base = mu0.clamp(min=eps) + rn2v
            v_scale = v_base.mean(1, keepdim=True) if self.nw == 1 else v_base
            raw_ve = F.softplus(wo[:, :self.nw]).square()
            ve_ratio = 20.0 * torch.tanh(raw_ve / 20.0)
            var_extra = (v_scale * ve_ratio).expand(Bn, Tf, HW)
            V0 = v_base + var_extra
            if self.huber_tau > 0:
                # Frame-symmetric Huber weight on window-mean excess residual (protects against OOD persistent outliers)
                rmean = ((yv - mu0) / V0.detach().sqrt()).mean(1, keepdim=True).abs()
                whub = torch.where(rmean > self.huber_tau, self.huber_tau / rmean.clamp(min=1e-6), torch.ones_like(rmean))
                Wt = whub / V0
            else:
                Wt = 1.0 / V0
            m = -torch.log1p(var_extra / (mu0.clamp(min=eps) + rn2v))
        else:
            mr = wo[:, :self.nw]
            if self.logw_center:
                mr = mr - mr.mean(-1, keepdim=True)
            m = (self.logw_clamp*torch.tanh(mr/self.logw_clamp) if self.logw_soft else mr.clamp(-self.logw_clamp, self.logw_clamp)).expand(Bn, Tf, HW)
            Wt = torch.exp(m)/(mu0.clamp(min=eps) + rn2v)
        if not self.learn_bg:
            bl = b0
        elif self.bg_frames == 'per_frame':
            bl = b0 + wo[:, self.nw:]*(b0.clamp(min=0) + 1).sqrt()
        else:           # one correction map of the window background, split over the frames by f_t as A's map
            if bg_t0 is None:
                bA = bgA.to(dt).reshape(Bn, 1, HW)
                bl = (bA + wo[:, self.nw:]*(bA.clamp(min=0) + 1).sqrt())*f[:, :, None]
            else:      # A's per-frame maps: one correction map shared by the frames
                bl = b0 + wo[:, self.nw:]*(b0.clamp(min=0) + 1).sqrt()
        # ---- optional damped Gauss-Newton (x, y, z) template refinement (Scheme A)
        if self.pos_gn_iters > 0 and n:
            x, y, z, g, cx, cy = self._pos_gn_refine(jf, yv, bl.detach(), poly0, Wt.detach(), b, x, y, z,
                                                     det['sx'], det['sy'], det['sz'], I0, angle, (Bn, Tf, H, W),
                                                     iters=self.pos_gn_iters)
        # ---- optional position refinement (first-order template update, bounded step)
        xyz = torch.stack([x, y, z], 1)
        if self.refine and n:
            pin, _ = self._patch_inputs(aI, rs(model0), rs(wres0), g, b, cx, cy, I0)
            sc = torch.cat([norm_photons(I0), norm_photons(o0['mu'].new_zeros(n, Tf) + bl.detach()[b, :, cy*W + cx]),
                            torch.stack([x - cx.float(), y - cy.float()], 1), z[:, None],
                            torch.stack([det['sx'], det['sy'], det['sz']], 1).float().clamp(min=1e-4).log(), det['p'].float()[:, None],
                            norm_photons(det['N'].float())[:, None]], 1)
            dlt = torch.tanh(self.rhead(pin, sc, self.bf16))*self.refine_max
            with torch.no_grad():
                dg = self._template_grads(jf.tmpl, x, y, z, angle, cx, cy)               # [3, n, Tg, S, S]
            g = g + (dlt.T[:, :, None, None, None]*dg).sum(0)
            xyz = xyz + dlt
        # ---- learned solve
        # In var_extra mode, anchor the affine plane to pass 0 (Poisson weights over all background pixels)
        # so the learned variance map cannot unanchor Pk by down-weighting background pixels.
        K_solve = 0 if self.weight_mode == 'var_extra' else K
        bl_solve = (bl + poly0) if self.weight_mode == 'var_extra' else bl
        Pk_solve = Pk[:K_solve] if K_solve else Pk[:0]
        use_sparse = (H * W >= 4096 and H * W > 2 * self.S * self.S) and (not self.position_cov)
        if use_sparse:
            slot, N_raw = JI.pack(b, Bn)
            N = max(N_raw, 1)
            mask = torch.zeros(Bn, N, device=dev, dtype=dt)
            if n:
                mask[b, slot] = 1.
            pairs = SG._overlap_pairs_s(b, cx, cy, self.S)
            pad = (torch.cat([1 - mask, torch.zeros(Bn, K_solve, device=dev)], 1) if K_solve else (1 - mask))[:, None].expand(Bn, Tf, N + K_solve)
            A, r = SG.sparse_gram(g, b, slot, cx, cy, Bn, N, Wt, yv - bl_solve, Pk_solve, H, W, pairs=pairs)
            Gf = Gw = None
        else:
            G, slot, mask = JI.design(g, b, cx, cy, Bn, H, W)                        # [B, Tg, N, HW]
            N = G.shape[2]
            Gf = torch.cat([G.expand(Bn, Tf, N, HW), Pk[None, None].expand(Bn, Tf, K_solve, HW)], 2) if K_solve else G.expand(Bn, Tf, N, HW)
            pad = (torch.cat([1 - mask, torch.zeros(Bn, K_solve, device=dev)], 1) if K_solve else (1 - mask))[:, None].expand(Bn, Tf, N + K_solve)
            Gw = Gf*Wt[:, :, None]
            A = torch.einsum('btiq,btjq->btij', Gw, Gf)
            r = torch.einsum('btiq,btq->bti', Gw, yv - bl_solve)
            pairs = None
        keep = 1 - pad
        A = A*keep[..., :, None]*keep[..., None, :] + torch.diag_embed(pad)
        r = r*keep
        dA = A.diagonal(dim1=-2, dim2=-1)
        emit = (torch.cat([mask, torch.zeros(Bn, K_solve, device=dev)], 1) if K_solve else mask)[:, None].expand(Bn, Tf, N + K_solve) > 0
        n_unconverged = o0['n_unconverged']
        if solve == 'nnls':
            with torch.no_grad():
                cons = torch.cat([torch.ones(N, dtype=torch.bool, device=dev), torch.zeros(K_solve, dtype=torch.bool, device=dev)]) if K_solve else torch.ones(N, dtype=torch.bool, device=dev)
                u, free, converged = JI.nnls(A.reshape(Bn*Tf, N + K_solve, N + K_solve), r.reshape(Bn*Tf, -1), cons, ridge=self.ridge)
                n_unconverged += int((~converged).sum())
                u = u.reshape(Bn, Tf, N + K_solve)
                Afin = A
                _, Lf = spd_solve(Afin, r, self.ridge)
        else:
            u, Lf = spd_solve(A, r, self.ridge)
            Afin = A
            for _ in range(self.nn_iter if self.nn_rho > 0 else 0):
                neg = ((u.detach() < 0) & emit).to(dt)
                if not bool(neg.any()):
                    break
                Afin = A + torch.diag_embed(self.nn_rho*dA.detach()*neg)
                u, Lf = spd_solve(Afin, r, self.ridge)
        I1 = u[b, :, slot]
        # ---- solve statistics (no gradient)
        with torch.no_grad():
            ud = u.detach()
            if use_sparse:
                bg_s = bl_solve.detach() + (torch.einsum('btk,kq->btq', ud[..., N:], Pk_solve) if K_solve else 0.)
                mu1 = SG.scatter_add_stamps(bg_s, g.detach(), b, cx, cy, ud[b, :, slot], H, W) if n else bg_s
                V = mu1.clamp(min=eps) + rn2v + (var_extra.detach() if var_extra is not None else 0.0)
                Ainv = torch.cholesky_inverse(Lf.detach())
                Wd = Wt.detach()
                Mm, _ = SG.sparse_gram(g.detach(), b, slot, cx, cy, Bn, N, Wd*Wd*V, None, Pk_solve, H, W, pairs=pairs)
            else:
                mu1 = bl_solve.detach() + torch.einsum('btj,btjq->btq', ud, Gf.detach())
                V = mu1.clamp(min=eps) + rn2v + (var_extra.detach() if var_extra is not None else 0.0)
                Ainv = torch.cholesky_inverse(Lf.detach())
                Wd = Wt.detach()
                Mm = torch.einsum('btiq,btjq->btij', Gf.detach()*(Wd*Wd*V)[:, :, None], Gf.detach())
            C = Ainv @ Mm @ Ainv
            var = C.diagonal(dim1=-2, dim2=-1)[b, :, slot].clamp(min=1e-6)
            dAd = dA.detach()
            vif = (Ainv.diagonal(dim1=-2, dim2=-1)*dAd)[b, :, slot]
            Aoff = A.detach()[..., :N, :N].abs().sum(-1) - dAd[..., :N]
            ovl = (Aoff/dAd[..., :N].clamp(min=1e-30))[b, :, slot]
            polyc = torch.einsum('btk,kq->btq', ud[..., N:], Pk) if K_solve else (poly0 if self.weight_mode == 'var_extra' else torch.zeros_like(mu1))
            model1 = mu1 - bl.detach() - polyc
            wres1 = ((yv - mu1)/V.sqrt()).clamp(-8, 8)
            pix = (cy.clamp(0, H - 1)*W + cx.clamp(0, W - 1))
            fitted_bg = bl.detach() + polyc
            bg_t = fitted_bg[b, :, pix]
        # ---- per-emitter head
        if n:
            wr = extract_patches(rs(wres1), b, cy, cx, self.P)[:, :, self.P//2 - 2:self.P//2 + 3, self.P//2 - 2:self.P//2 + 3]
            chi2 = (wr**2).mean((2, 3))
            Id = I1.detach()
            sc = torch.cat([norm_photons(Id), norm_photons(var.sqrt()), vif.clamp(min=1).log(), chi2.log1p(), ovl.log1p(), norm_photons(bg_t),
                            torch.stack([x - cx.float(), y - cy.float()], 1), z[:, None],
                            torch.stack([det['sx'], det['sy'], det['sz']], 1).float().clamp(min=1e-4).log(), det['p'].float()[:, None],
                            norm_photons(det['N'].float())[:, None], norm_photons(Id.sum(1))[:, None]], 1)
            if self.position_cov:
                sc = torch.cat((sc, correlations(det['cov_xyz'])), 1)
            if self.head_mode == 'scalar':
                q = self.head(sc)
            else:
                pin, valid = self._patch_inputs(aI, rs(model1), rs(wres1)/2, g.detach(), b, cx, cy, I1.detach())
                q = self.head(pin, sc, self.bf16)
        else:
            q = torch.zeros(0, 1 + 3*Tn + 1, device=dev)
        s = torch.tanh(q[:, 0]) if self.scale_free else torch.zeros_like(q[:, 0])
        scale = torch.exp(s)
        I = scale[:, None]*I1
        csc = var.mean(1).sqrt().clamp(min=1.)
        if self.dI_mode == 'full':
            I = I + csc[:, None]*q[:, 1:1 + Tn]
        a = q[:, 1 + Tn:1 + 2*Tn].clamp(-3, 3)
        D = var*torch.exp(2*a)*scale.detach()[:, None]**2 + 1e-2
        rr = 0.03*torch.exp(q[:, 1 + 2*Tn].clamp(-4, 2.5))
        v = csc[:, None]*q[:, 2 + 2*Tn:2 + 3*Tn]
        L = chol_cov(D, rr, I.detach(), v)
        sig = (L*L).sum(-1).sqrt()
        out = dict(n_unconverged=n_unconverged, I=I, L=L, sig=sig, I_solve=I1, var_solve=var, vif=vif, overlap=ovl, scale=scale, rel_common=rr, bg_t=bg_t,
                   bgmap=rs(bl), xyz=xyz, I0=I0, logw=rs(m))
        if self.position_cov:
            # Linearization of the template fit. The MLP scale is held fixed.
            response_inv = Ainv
            if solve == 'nnls':
                free = free.reshape_as(u)
                # Differentiate the final free system with constrained fluxes fixed at zero.
                active = free[..., :, None] & free[..., None, :]
                subset = torch.where(active, A, 0.) + torch.diag_embed((~free).float())
                _, factor = spd_solve(subset, r, self.ridge)
                response_inv = torch.where(active, torch.cholesky_inverse(factor), 0.)
            response = self._position_response(jf, torch.stack((x, y, z), 1), angle, b, cx, cy, (Bn, H, W),
                                               response_inv, Gw.detach(), yv - mu1, Wd, ud, slot)
            response = scale.detach()[:, None, None] * response
            marginal, conditional, coupling = propagate_position(L, response, det['cov_xyz'])
            out.update(C=coupling, L_cond=conditional, L=marginal, sig=marginal.norm(dim=-1))
        if var_extra is not None:
            out['var_extra'] = var_extra[:, :1].reshape(Bn, 1, H, W)
            out['ve_ratio'] = ve_ratio
        if extra:
            out.update(Wt=Wt.detach(), fitted_bg=rs(fitted_bg), mu=mu1, V=V, N=N, slot=slot)
        return out

    # -------------------------------------------------------------- read-out of detections outside the joint set
    @torch.no_grad()
    def own_readout(self, o, frames, b, x, y, z, jf, angle=None, cov_xyz=None):
        """own per-frame intensity of extra detections (e.g. p below the joint set's threshold) with ALL joint-set emitters fixed at the
        solve (o = forward(..., extra=True)): I = <W g, y - mu> / <W g, g>, var = <W^2 V g^2> / <W g, g>^2 (sandwich) -> I, var [n, T].
        With cov_xyz, return I, conditional Cholesky and standardized xy coupling."""
        Bn, Tf, H, W = frames.shape
        if len(b) == 0:
            z0 = frames.new_zeros(0, Tf)
            if cov_xyz is not None:
                return z0, frames.new_empty(0, Tf, Tf), frames.new_empty(0, Tf, 2)
            return z0, z0
        g, cx, cy = JI.stamps(jf.tmpl, x, y, z, angle, (H, W))
        bl = b.long()
        res = frames.float().reshape(Bn, Tf, -1) - o['mu']
        Wt, V = o['Wt'], o['V']
        if cov_xyz is None:
            S = g.shape[-1]
            o_px = torch.arange(S, device=frames.device) - S // 2
            py = cy[:, None] + o_px[None]; px = cx[:, None] + o_px[None]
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
        G, slot, mask = JI.design(g, bl, cx, cy, Bn, H, W)
        G = G.expand(Bn, Tf, G.shape[2], H*W)
        num = torch.einsum('btjq,btq->btj', G, Wt*res)
        den = torch.einsum('btjq,btq->btj', G*G, Wt).clamp(min=1e-30)
        vv = torch.einsum('btjq,btq->btj', G*G, Wt*Wt*V)
        I, var = (num/den)[bl, :, slot], (vv/den**2)[bl, :, slot]
        # Differentiate the scalar matched-filter quotient with the neighbours fixed.
        derivatives = []
        for dg in self._template_grads(jf.tmpl, x, y, z, angle, cx, cy):
            dG, _, _ = JI.design(dg, bl, cx, cy, Bn, H, W)
            dnum = (dG * (Wt*res)[:, :, None]).sum(-1)
            dden = 2*(dG * G * Wt[:, :, None]).sum(-1)
            derivatives.append(((dnum - (num/den)*dden)/den)[bl, :, slot])
        _, conditional, coupling = propagate_position(torch.diag_embed(var.clamp_min(1e-6).sqrt()),
                                                      torch.stack(derivatives, -1), cov_xyz)
        return I, conditional, coupling


# ------------------------------------------------------------------------------------------------ loss
def fraction_slope_t(I, Ig, min_frac=0.1, red=None):
    """differentiable OLS slope of the estimated per-frame fractions on the true ones (emitters with est. window sum > min_frac x true).
    red (ddp.Reducer): the slope over the emitters of all ranks, from the global sums n, sum fe, sum ft, sum fe ft, sum ft^2 (float64)."""
    Se, St = I.sum(1, keepdim=True), Ig.sum(1, keepdim=True)
    k = (Se[:, 0] > min_frac*St[:, 0]) & (St[:, 0] > 0)
    fe, ft = (I[k]/Se[k]).ravel(), (Ig[k]/St[k]).ravel()
    if red is not None:
        fe, ft = fe.double(), ft.double()
        n = max(red.count(fe.numel()), 1.)
        sx, sy, sxy, syy = red.sum(fe), red.sum(ft), red.sum(fe*ft), red.sum(ft*ft)
        return ((sxy - sx*sy/n)/(syy - sy*sy/n).clamp(min=1e-12)).float()
    ftc = ft - ft.mean()
    return ((fe - fe.mean())*ftc).sum()/(ftc*ftc).sum().clamp(min=1e-12)


def jsolve_loss(o, Ig, bg_true=None, w_bg=0.1, w_frac=0., w_slope=0., slope_bins=None, slope_min=20, w_solve=0., w_ve=0., red=None):
    """nll_full / 6 (+ w_bg x the per-pixel bg term of the learned map, + w_frac x the per-frame fraction error, + w_solve x the
    per-frame Gaussian NLL / 6 of the solve's own I_solve under its sandwich variance var_solve: o needs I_solve / var_solve) -> loss, parts.
    red (simcode.v1net.ddp.Reducer, data-parallel training; default None = unchanged): every mean (emitters, bg pixels) over all ranks."""
    if red is not None:
        return _jsolve_loss_global(o, Ig, bg_true, w_bg, w_frac, w_slope, slope_bins, slope_min, w_solve, w_ve, red)
    nll, _ = PI.nll_full(Ig, o['I'], o['L'])
    loss = nll.mean()/6
    parts = dict(nll=float(nll.mean().detach()))
    if w_solve > 0:      # anchor of the learned solve itself (2026-11-27): Gaussian NLL of I_solve under its sandwich variance (fixed)
        vs = o['var_solve'].detach().clamp(min=1e-6)
        l_s = (0.5*(Ig - o['I_solve'])**2/vs + 0.5*vs.log()).sum(1).mean()/6
        loss = loss + w_solve*l_s; parts['solve'] = float(l_s.detach())
    if bg_true is not None and w_bg > 0:
        l_bg = (((o['bgmap'] - bg_true)**2)/(bg_true + 1.)).mean()
        loss = loss + w_bg*l_bg; parts['bg'] = float(l_bg.detach())
    if w_frac > 0:
        Se = o['I'].sum(1, keepdim=True); St = Ig.sum(1, keepdim=True)
        k = (Se[:, 0] > 0.1*St[:, 0]) & (St[:, 0] > 0)
        if bool(k.any()):
            l_f = ((o['I'][k]/Se[k] - Ig[k]/St[k])**2).sum(1).mean()
            loss = loss + w_frac*l_f; parts['frac'] = float(l_f.detach())
    st, sp = slope_term(o['I'], Ig, w_slope, slope_bins, slope_min)
    parts.update(sp)
    if st is not None:
        loss = loss + st
    if w_ve > 0 and 've_ratio' in o:
        l_ve = torch.log1p(o['ve_ratio']).mean()
        loss = loss + w_ve * l_ve; parts['ve'] = float(l_ve.detach())
    return loss, parts


def _jsolve_loss_global(o, Ig, bg_true, w_bg, w_frac, w_slope, slope_bins, slope_min, w_solve, w_ve, red):
    """jsolve_loss of the global batch (red = ddp.Reducer)."""
    nll, _ = PI.nll_full(Ig, o['I'], o['L'])
    m = red.mean(nll)
    loss, parts = m/6, dict(nll=float(m.detach()))
    if w_solve > 0:      # the solve anchor: mean over the matched emitters of all ranks
        vs = o['var_solve'].detach().clamp(min=1e-6)
        l_s = red.mean((0.5*(Ig - o['I_solve'])**2/vs + 0.5*vs.log()).sum(1))/6
        loss = loss + w_solve*l_s; parts['solve'] = float(l_s.detach())
    if bg_true is not None and w_bg > 0:
        l_bg = red.mean(((o['bgmap'] - bg_true)**2)/(bg_true + 1.))
        loss = loss + w_bg*l_bg; parts['bg'] = float(l_bg.detach())
    if w_frac > 0:
        Se = o['I'].sum(1, keepdim=True); St = Ig.sum(1, keepdim=True)
        k = (Se[:, 0] > 0.1*St[:, 0]) & (St[:, 0] > 0)
        if red.count(int(k.sum())) > 0:
            l_f = red.mean(((o['I'][k]/Se[k] - Ig[k]/St[k])**2).sum(1))
            loss = loss + w_frac*l_f; parts['frac'] = float(l_f.detach())
    st, sp = slope_term(o['I'], Ig, w_slope, slope_bins, slope_min, red=red)
    parts.update(sp)
    if st is not None:
        loss = loss + st
    if w_ve > 0 and 've_ratio' in o:
        l_ve = red.mean(torch.log1p(o['ve_ratio']))
        loss = loss + w_ve * l_ve; parts['ve'] = float(l_ve.detach())
    return loss, parts


def slope_term(I, Ig, w_slope, slope_bins=None, slope_min=20, red=None):
    """the modulation-slope term (conditional unbiasedness of the fractions: OLS slope est on true = 1) -> (term or None, parts):
    w_slope (slope - 1)^2 over all emitters, or with slope_bins the mean over the bins of the TRUE window photons (edges slope_bins,
    last bin open; bins with >= slope_min emitters) of (slope - 1)^2, x w_slope. Used by jsolve_loss and patch_int.pint_loss.
    red (ddp.Reducer): the emitter counts and the slopes over the emitters of all ranks."""
    parts = {}
    cnt = (lambda n: n) if red is None else red.count
    if not (w_slope > 0 and cnt(len(Ig)) > 10):
        return None, parts
    if not slope_bins:
        sl = fraction_slope_t(I, Ig, red=red); parts['slope'] = float(sl.detach())
        return w_slope*(sl - 1)**2, parts
    Nt = Ig.sum(1); e = list(slope_bins) + [float('inf')]; ls, n = 0., 0
    for lo, hi in zip(e[:-1], e[1:]):
        k = (Nt >= lo) & (Nt < hi)
        if cnt(int(k.sum())) >= slope_min:
            sl = fraction_slope_t(I[k], Ig[k], red=red); ls = ls + (sl - 1)**2; n += 1
            parts[f'slope_{lo:g}'] = float(sl.detach())
    return (w_slope*ls/n if n else None), parts


def a_bg_frames(A, out):
    """A's per-frame background maps [B, T, H, W] of a bg_frames = T > 1 base (out = patch_int.a_maps' A output; decode_rules.layout:
    the T maps follow p, mu, sigma), None for a window-bg base (bg_frames 1)."""
    n, Tb = A.gmm_params, A.bg_frames if A.bg_frames > 1 else 0
    return out[:, 0, 1 + 2*n:1 + 2*n + Tb] if Tb else None


def det_dict(r, sel=None):
    """A's rows (patch_int.a_rows) -> the det dict of the joint set (optionally the subset sel)."""
    keys = ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz', 'bg')
    if 'cov_xyz' in r:
        keys += ('cov_xyz',)
    return {k: (r[k] if sel is None else r[k][sel]) for k in keys}
