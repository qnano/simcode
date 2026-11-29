"""Joint multi-emitter per-frame intensity solve with LEARNED weights: the excess-variance joint intensity solve ('jsolve').

Network A (the frozen 6-frame detection network: detections by the offset-aware merge rule, x / y / z + sigmas, window N, window bg map)
gives the emitters of a window; this solve estimates their per-frame intensities I_{j,t} JOINTLY:

  model per window b and frame t:  y_t(q) ~ sum_j I_{j,t} g_{j,t}(q) + b0_t(q) + sum_k c_{t,k} P_k(q)

  * g_{j,t}: the PSF template at A's position (patch_int.PSFTemplate, detected-photon units, S x S stamp pasted at round(x), round(y),
    clipped to the FOV; 'mean' templates).
  * b0_t = A's window bg map (sanitised per FOV: sanitize_bgA, bg_sanitize) x f_t (the per-frame share of the FOV median levels), fixed;
    P_k the affine per-frame correction (bg_poly = 3: 1, x, y), fitted in pass 0 and kept fixed in the learned solve.
  * Pass 0 (no gradient): the fixed-weight joint fit (JointIntensityFit, n_irls0 IRLS iterations, Poisson weights, NNLS) -> mu0, I0.
  * Excess-variance net (full window, conv) on strictly frame-symmetric inputs (the frame mean, A's head and projected feature maps,
    the pass-0 model mean, the rms and mean of the pass-0 weighted residual, the mean b0): one map per window,
        var_extra = vbar x 20 tanh(softplus(raw)^2 / 20),  vbar = the frame mean of mu0 + rn^2,
    W_t(q) = h(q) / (mu0_t(q) + rn^2 + var_extra(q)), h = a frame-symmetric Huber weight on the window-mean excess residual (huber_tau);
    the output bias starts at -3, so step 0 is the exact Poisson-weighted solve.
  * Learned solve (differentiable): weighted LS  A u = r, A = G^T W G, r = G^T W (y - b0 - P c0) per window-frame (Cholesky;
    unconstrained, so negative trough frames are allowed: the pattern stage's allow_neg_trough); the sparse normal equations of
    sparse_gram for large windows.
  * Solve statistics per emitter and frame: the sandwich covariance of the weighted LS under Poisson + read noise + var_extra,
    A^-1 (G^T W^2 V G) A^-1, its marginal var_solve, the variance inflation vif = (A^-1)_jj A_jj, the neighbour overlap
    sum_{k != j} |A_jk| / A_jj, the weighted residual energy of the core 5 x 5 pixels.
  * Per-emitter head (PatchTrunk on P x P patches of: frames, A's head / projected features, the model image of the OTHER emitters, the
    weighted residual after the solve, the own template g, offset maps, valid mask; + scalars: the solve statistics, A's sigmas, p, N,
    z, offsets) -> I_t = exp(s_j) I_solve,t (one learned per-emitter factor: the per-frame FRACTIONS of the solve are kept exactly) and
    Sigma = diag(var_solve,t exp(2 a_t)) + r_j^2 I I^T + v v^T (I detached in the rank-1 term), L = cholesky(Sigma).

Loss (intensity_solve_loss): full-covariance Gaussian NLL of the true per-frame detected N_i (patch_int.nll_full) / 6 on the detections matched to
labels, + w_slope x (OLS slope of the estimated on the true per-frame fractions - 1)^2 (optional; slope_bins: per bin of the true window
photons), + w_ve x mean log(1 + var_extra / vbar) (the sparsity prior of the excess variance). Unmatched / split detections take part in
the solve as emitters but have no target.
The previous design's options (learned log-weights 'logw', a learned background, per-frame weights, the position refinements, soft
non-negativity re-solves, the scalar head, the additive dI, the solve anchor / bg / fraction loss terms) were removed
(docs/DESIGN_HISTORY.md); their keys in stored jsolve.json files are accepted only with the value of this design (RETIRED, INERT).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, extract_patches, norm_photons
from . import templates as PI
from . import irls as JI
from . import sparse_gram as SG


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


# stored kwargs (jsolve.json "model") of the previous design and the early excess-variance versions: accepted only with the value of this
# design (RETIRED) or where they have no effect in it (INERT: options of the removed learned background / log-weights / refinements);
# any other value is refused (docs/DESIGN_HISTORY.md)
RETIRED = dict(weight_mode='var_extra', w_frames='shared', learn_bg=False, head_mode='patch', dI_mode='scale', refine=False,
               pos_gn_iters=0, position_cov=False)
INERT = ('bg_frames', 'bg_coarse', 'bg_qmax', 'logw_clamp', 'logw_soft', 'logw_center', 'refine_max', 'pos_gn_max')


def check_retired(stored):
    """the retired kwargs of a stored model dict (RETIRED, INERT, nn_rho / nn_iter); raises ValueError for a value of a removed option"""
    bad = {k: v for k, v in stored.items() if k in RETIRED and v != RETIRED[k]}
    if float(stored.get('nn_rho', 0.)) > 0 and int(stored.get('nn_iter', 0)) > 0:
        bad['nn_rho / nn_iter'] = (stored['nn_rho'], stored['nn_iter'])      # the soft non-negativity re-solves
    unknown = sorted(set(stored) - set(RETIRED) - set(INERT) - {'nn_rho', 'nn_iter'})
    if unknown:
        raise TypeError(f'JointIntensitySolve: unknown arguments {unknown}')
    if bad:
        raise ValueError(f'JointIntensitySolve: {bad}: options of the previous design of the joint intensity solve, removed on 2026-11-29 '
                         f'(docs/DESIGN_HISTORY.md); only {RETIRED} (nn_rho 0) is accepted')


class JointIntensitySolve(nn.Module):
    """Widefield excess-variance joint intensity solve. forward(frames, head, feat, bgA, det, jf, rn2) with jf = make_fitter(...)."""
    NHEAD = 11

    def __init__(self, T=6, S=21, wch=48, wblk=4, ch=64, nblk=4, n_proj=16, hidden=192, n_feat=256, bg_poly=3, n_irls0=3,
                 ridge=1e-6, eps=1e-3, bf16=True, input_scale=0.01, input_offset=3., huber_tau=3.5, scale_free=True, P_head=None,
                 bg_sanitize=True, **stored):
        super().__init__()
        check_retired(stored)
        self.T, self.S, self.K, self.n_irls0 = T, int(S), int(bg_poly), int(n_irls0)
        self.P = int(S) if P_head is None else int(P_head)
        if self.P < 5 or self.P > self.S or (self.P % 2 == 0):
            raise ValueError(f'P_head={self.P} must be odd in [5, S={self.S}]')
        self.ridge, self.eps, self.bf16 = float(ridge), float(eps), bf16
        self.input_scale, self.input_offset = input_scale, input_offset
        self.register_buffer('head_mu', torch.zeros(self.NHEAD)); self.register_buffer('head_sd', torch.ones(self.NHEAD))
        self.register_buffer('feat_mu', torch.zeros(n_feat)); self.register_buffer('feat_sd', torch.ones(n_feat))
        self.register_buffer('stats_set', torch.zeros(()))
        self.huber_tau = float(huber_tau)
        self.scale_free = bool(scale_free)
        self.bg_sanitize = bool(bg_sanitize)
        self.proj = nn.Conv2d(n_feat, n_proj, 1)
        nA = T + self.NHEAD + n_proj                                  # frames (normalised), A's head, projected features
        # excess-variance net (full window): frame-symmetric inputs (A's head and features, 5 window means / rms), one map per window
        self.wcin = nn.Conv2d(self.NHEAD + n_proj + 5, wch, 3, padding=1)
        self.wblk = nn.Sequential(*[ResBlock(wch, (1, 2, 4, 1, 2, 1)[i % 6]) for i in range(wblk)])
        self.wout = nn.Conv2d(wch, 1, 1)
        nn.init.zeros_(self.wout.weight); nn.init.zeros_(self.wout.bias)
        with torch.no_grad():
            self.wout.bias.fill_(-3.0)       # softplus(-3)^2 ~ 0.0023 e^2: step 0 = exact Poisson WLS
        # per-emitter head
        cin_e = nA + 2*T + 4
        self.nsc = 6*T + 2 + 1 + 3 + 1 + 1 + 1
        self.head = PatchTrunk(cin_e, self.nsc, 1 + T + T + 1 + T, ch, nblk, hidden)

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

    # -------------------------------------------------------------- forward
    def forward(self, frames, head, feat, bgA, det, jf, rn2=0., extra=False):
        """frames [B, T, H, W] (photons), head / feat: A's maps (patch_int.a_maps), bgA [B, H, W] A's window bg map, det: dict b, x, y, z,
        p, N, sx, sy, sz [n] (A's detections of the joint set), jf: make_fitter(), rn2 read-noise variance map [B, H, W] or scalar.
        -> dict I [n, T], L [n, T, T], sig [n, T], I_solve, var_solve, vif, scale, bg_t [n, T] (per-frame bg per pixel at the detection),
        bgmap [B, T, H, W] (the background b0, without the affine terms), xyz (A's positions), var_extra, ve_ratio (+ extra: W, mu, V
        ... for the read-out of other detections with these fixed)."""
        Tn, K, eps = self.T, self.K, self.eps
        angle = None                                          # 'mean' templates
        Bn, Tf, H, W = frames.shape
        HW = H*W
        dev, dt = frames.device, torch.float32
        b = det['b'].long(); x, y, z = det['x'].float(), det['y'].float(), det['z'].float()
        n = len(b)
        yv = frames.to(dt).reshape(Bn, Tf, HW)
        rn2m = (rn2 if torch.is_tensor(rn2) else torch.tensor(float(rn2), device=dev)).to(dt)
        rn2v = rn2m.reshape(Bn, 1, HW) if rn2m.dim() >= 2 else rn2m
        if self.bg_sanitize:
            bgA = sanitize_bgA(bgA.to(dt))
        f = PI.frame_fractions(frames)
        b0 = (bgA.to(dt)[:, None]*f[:, :, None, None]).reshape(Bn, Tf, HW)
        Pk = JI.poly_basis(H, W, K, dev, dt)
        # ---- pass 0: fixed-weight joint fit (no gradient)
        with torch.no_grad():
            o0 = jf.fit(frames, bgA, b, x, y, z, rn2=rn2m, N_init=det['N'], angle=angle, cov=False, cond=False)
            mu0 = o0['mu'].reshape(Bn, Tf, HW)
            poly0 = torch.einsum('btk,kq->btq', o0['bg_coef'], Pk) if K else torch.zeros_like(mu0)
            model0 = mu0 - b0 - poly0
            wres0 = ((yv - mu0)/(mu0.clamp(min=eps) + rn2v).sqrt()).clamp(-8, 8)/2
            g, cx, cy = o0['stamps']                                     # [n, Tg, S, S]: pass 0's stamps (the same positions)
            I0 = o0['I']
        aI = self.a_inputs(frames, head, feat)
        rs = lambda v: v.reshape(Bn, Tf, H, W)
        # strictly frame-symmetric inputs: blind to per-frame Poisson noise & SIM modulation
        wres0_img = rs(wres0)
        xw = torch.cat([norm_photons(frames.float().mean(1, keepdim=True)), aI[:, Tf:],
                        norm_photons(rs(model0).mean(1, keepdim=True)),
                        wres0_img.pow(2).mean(1, keepdim=True).sqrt(),
                        wres0_img.mean(1, keepdim=True),
                        norm_photons(rs(b0).mean(1, keepdim=True))], 1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            hw = self.wblk(F.gelu(self.wcin(xw)))
        wo = self.wout(hw.float()).reshape(Bn, 1, HW)
        v_base = mu0.clamp(min=eps) + rn2v
        v_scale = v_base.mean(1, keepdim=True)
        raw_ve = F.softplus(wo).square()
        ve_ratio = 20.0 * torch.tanh(raw_ve / 20.0)
        var_extra = (v_scale * ve_ratio).expand(Bn, Tf, HW)
        V0 = v_base + var_extra
        if self.huber_tau > 0:
            # frame-symmetric Huber weight on the window-mean excess residual (protects against OOD persistent outliers)
            rmean = ((yv - mu0) / V0.detach().sqrt()).mean(1, keepdim=True).abs()
            whub = torch.where(rmean > self.huber_tau, self.huber_tau / rmean.clamp(min=1e-6), torch.ones_like(rmean))
            Wt = whub / V0
        else:
            Wt = 1.0 / V0
        m = -torch.log1p(var_extra / (mu0.clamp(min=eps) + rn2v))
        bl = b0
        xyz = torch.stack([x, y, z], 1)
        # ---- learned solve: the affine plane anchored to its pass-0 fit (Poisson weights over all background pixels), so the learned
        # variance map cannot unanchor it by down-weighting background pixels
        bl_solve = bl + poly0
        Pk_solve = Pk[:0]
        use_sparse = (H * W >= 4096 and H * W > 2 * self.S * self.S)
        if use_sparse:
            slot, N_raw = JI.pack(b, Bn)
            N = max(N_raw, 1)
            mask = torch.zeros(Bn, N, device=dev, dtype=dt)
            if n:
                mask[b, slot] = 1.
            geom = o0['geom'] if (o0.get('geom') is not None and jf.S == self.S) else None    # pass 0's geometry and overlap pairs
            if geom is None:
                geom = SG.geometry(g, b, cx, cy, Tf, H, W, dt, pairs=SG._overlap_pairs_s(b, cx, cy, self.S))
            pairs = (geom['pi'], geom['pj']) if n else None
            pad = (1 - mask)[:, None].expand(Bn, Tf, N)
            A, r = SG.sparse_gram(g, b, slot, cx, cy, Bn, N, Wt, yv - bl_solve, Pk_solve, H, W, pairs=pairs, geom=geom)
            Gf = Gw = None
        else:
            G, slot, mask = JI.design(g, b, cx, cy, Bn, H, W)                        # [B, Tg, N, HW]
            N = G.shape[2]
            Gf = G.expand(Bn, Tf, N, HW)
            pad = (1 - mask)[:, None].expand(Bn, Tf, N)
            Gw = Gf*Wt[:, :, None]
            A = torch.einsum('btiq,btjq->btij', Gw, Gf)
            r = torch.einsum('btiq,btq->bti', Gw, yv - bl_solve)
            pairs = geom = None
        keep = 1 - pad
        A = A*keep[..., :, None]*keep[..., None, :] + torch.diag_embed(pad)
        r = r*keep
        dA = A.diagonal(dim1=-2, dim2=-1)
        n_unconverged = o0['n_unconverged']
        u, Lf = spd_solve(A, r, self.ridge)
        I1 = u[b, :, slot]
        # ---- solve statistics (no gradient)
        with torch.no_grad():
            ud = u.detach()
            if use_sparse:
                bg_s = bl_solve.detach() + 0.
                mu1 = SG.scatter_add_stamps(bg_s, g.detach(), b, cx, cy, ud[b, :, slot], H, W) if n else bg_s
                V = mu1.clamp(min=eps) + rn2v + var_extra.detach()
                Ainv = torch.cholesky_inverse(Lf.detach())
                Wd = Wt.detach()
                Mm, _ = SG.sparse_gram(g.detach(), b, slot, cx, cy, Bn, N, Wd*Wd*V, None, Pk_solve, H, W, pairs=pairs, geom=geom)
            else:
                mu1 = bl_solve.detach() + torch.einsum('btj,btjq->btq', ud, Gf.detach())
                V = mu1.clamp(min=eps) + rn2v + var_extra.detach()
                Ainv = torch.cholesky_inverse(Lf.detach())
                Wd = Wt.detach()
                Mm = torch.einsum('btiq,btjq->btij', Gf.detach()*(Wd*Wd*V)[:, :, None], Gf.detach())
            C = Ainv @ Mm @ Ainv
            var = C.diagonal(dim1=-2, dim2=-1)[b, :, slot].clamp(min=1e-6)
            dAd = dA.detach()
            vif = (Ainv.diagonal(dim1=-2, dim2=-1)*dAd)[b, :, slot]
            Aoff = A.detach()[..., :N, :N].abs().sum(-1) - dAd[..., :N]
            ovl = (Aoff/dAd[..., :N].clamp(min=1e-30))[b, :, slot]
            polyc = poly0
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
            pin, valid = self._patch_inputs(aI, rs(model1), rs(wres1)/2, g.detach(), b, cx, cy, I1.detach())
            q = self.head(pin, sc, self.bf16)
        else:
            q = torch.zeros(0, 1 + 3*Tn + 1, device=dev)
        s = torch.tanh(q[:, 0]) if self.scale_free else torch.zeros_like(q[:, 0])
        scale = torch.exp(s)
        I = scale[:, None]*I1
        csc = var.mean(1).sqrt().clamp(min=1.)
        a = q[:, 1 + Tn:1 + 2*Tn].clamp(-3, 3)
        D = var*torch.exp(2*a)*scale.detach()[:, None]**2 + 1e-2
        rr = 0.03*torch.exp(q[:, 1 + 2*Tn].clamp(-4, 2.5))
        v = csc[:, None]*q[:, 2 + 2*Tn:2 + 3*Tn]
        L = chol_cov(D, rr, I.detach(), v)
        sig = (L*L).sum(-1).sqrt()
        out = dict(n_unconverged=n_unconverged, I=I, L=L, sig=sig, I_solve=I1, var_solve=var, vif=vif, overlap=ovl, scale=scale, rel_common=rr, bg_t=bg_t,
                   bgmap=rs(bl), xyz=xyz, I0=I0, logw=rs(m))
        out['var_extra'] = var_extra[:, :1].reshape(Bn, 1, H, W)
        out['ve_ratio'] = ve_ratio
        if extra:
            out.update(Wt=Wt.detach(), fitted_bg=rs(fitted_bg), mu=mu1, V=V, N=N, slot=slot)
        return out

    # -------------------------------------------------------------- read-out of detections outside the joint set
    @torch.no_grad()
    def own_readout(self, o, frames, b, x, y, z, jf, angle=None):
        """own per-frame intensity of extra detections (e.g. p below the joint set's threshold) with ALL joint-set emitters fixed at the
        solve (o = forward(..., extra=True)): I = <W g, y - mu> / <W g, g>, var = <W^2 V g^2> / <W g, g>^2 (sandwich) -> I, var [n, T]."""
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


def intensity_solve_loss(o, Ig, w_slope=0., slope_bins=None, slope_min=20, w_ve=0., red=None):
    """nll_full / T (+ the slope term, + w_ve x mean log(1 + ve_ratio)) -> loss, parts. red (simcode.detector.ddp.Reducer, data-parallel
    training; default None): every mean over the emitters of all ranks."""
    nll, _ = PI.nll_full(Ig, o['I'], o['L'])
    m = red.mean(nll) if red is not None else nll.mean()
    loss, parts = m / max(int(Ig.shape[1]), 1), dict(nll=float(m.detach()))
    st, sp = slope_term(o['I'], Ig, w_slope, slope_bins, slope_min, red=red)
    parts.update(sp)
    if st is not None:
        loss = loss + st
    if w_ve > 0 and 've_ratio' in o:
        l_ve = red.mean(torch.log1p(o['ve_ratio'])) if red is not None else torch.log1p(o['ve_ratio']).mean()
        loss = loss + w_ve * l_ve; parts['ve'] = float(l_ve.detach())
    return loss, parts


def slope_term(I, Ig, w_slope, slope_bins=None, slope_min=20, red=None):
    """the modulation-slope term (conditional unbiasedness of the fractions: OLS slope est on true = 1) -> (term or None, parts):
    w_slope (slope - 1)^2 over all emitters, or with slope_bins the mean over the bins of the TRUE window photons (edges slope_bins,
    last bin open; bins with >= slope_min emitters) of (slope - 1)^2, x w_slope. Used by intensity_solve_loss.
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


def det_dict(r, sel=None):
    """A's rows (patch_int.a_rows) -> the det dict of the joint set (optionally the subset sel)."""
    keys = ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz', 'bg')
    return {k: (r[k] if sel is None else r[k][sel]) for k in keys}
