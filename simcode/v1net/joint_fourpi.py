"""4Pi joint intensity solve with learned weights (DESIGN_4PI_v2 section 3): the SIMCODE joint intensity solve for the four 4Pi
interference channels, with an output interface that FourPiSolve (simcode/solve/fourpi.py) models exactly.

Per detection j (every detection of the window is a target; the detection network's positions are fixed) and channel c, on the native
P x P channel patch at the mapped centre ctr_jc (ChannelFront.patches geometry; the emitter sits at dxy_j + doff_jc from the patch
centre, z_j), per frame t, a local joint weighted least-squares fit:

    y_tc(q) - b~_tc(q) ~ sum_k a_tck B_jck(q) + sum_{i in nb(j)} sum_l e_tcil B_icl(q - s_ijc) + d_tc0 + d_tc1 u + d_tc2 v

  * target basis B_jc (basis, default ('inc', 'cr', 'ci', 'dx', 'dy', 'dz')): the incoherent 4Pi channel PSF, the two interference
    quadratures and the x, y, z derivatives of the incoherent PSF at the detection's position, from the 4Pi LUT exactly as FourPiSolve
    evaluates it; all divided by sum_patch inc, so a_tc,inc = the incoherent photons of the channel patch (v10's 'mf' scale: the
    pipeline's photon cut, pattern / phase-field seeds and kinetics starts read Y[..., 0]); 'dz' per 0.1 um.
  * neighbours: up to M other detections of the window with ch0 L_inf distance < P / 2 + 4 px, with the basis nb_basis
    (default inc, cr, ci) on their own grid, shifted by the integer centre difference s_ijc (nuisance columns).
  * affine background (1, u, v) on the patch; 'flat' in `export` = the constant term's coefficient (the local background, whose
    window sum is 1; the target rows are orthogonal to constants, Wsum = 0).
  Solution a = (G^T W G)^-1 G^T W (y - b~): the exported read-outs Y [n,T,C,K] are the rows of the target basis (+ flat), with their
  EFFECTIVE WINDOWS W_eff [n,T,C,K,P,P] (= rows of (G^T W G)^-1 G^T W; response to the own templates = identity for any weights),
  so E[Y] = W_eff . (true image) and FourPiSolve's window model (o['W'] per frame) is exact; the 24 (t, c) blocks are independent.
  Sandwich covariance S_tc = W_eff diag(mu1 + vread) W_eff^T (K x K), mu1 = the fitted model.

Per-angle PSFs (excitation-angle dependent 4Pi PSF, e.g. photoselection per SIM angle): luts_angle = [LUT angle 0, LUT angle 1] evaluates
the templates of every frame with its angle's PSF (7 templates per (frame, channel)); None (default): one LUT for all frames.
w_frames 'per_frame' (default, as the final widefield solve): per-frame log-weight / background maps -> per-frame effective windows
W [n,T,C,K,P,P]; 'shared' (the frame-symmetric principle of v10pol): one map per channel from frame-mean context -> the same window
for every frame, W [n,C,K,P,P] (FourPiSolve's frame-shared window path; with one PSF).
Learned parts (zero-initialised: step 0 = the Poisson-weighted solve):
  * pass 0 (no gradient): the same fit with W = 1 / (mu + vread), n_irls0 iterations from mu = b0 -> mu0 (patch), own-model field.
  * weight / background network on the native channel fields (channels as batch + channel one-hot; frames, b0, pass-0 own-model field,
    pass-0 weighted residual) -> per pixel, frame and channel: log-weight m (hard clamp +-logw_clamp, default 4 as jsolve_v4b; options
    logw_soft / logw_center) and background correction eta (learn_bg; option bg_qmax): W = exp(m) / (mu0 + vread), b~ = b0 + eta sqrt(b0 + 1).
  * background start b0 (bg_start): the final setup (jsolve_v4b, 2026-11-28) uses a bg_frames 1 detection network: its window bg map
    warped into each channel x f_tc, the (frame, channel) share of the crop medians (native_bg_start_window); a bg_frames 6 network's
    per-frame maps x the channel share (native_bg_start) stay available. The fitted affine plane per window / frame / channel absorbs
    the smooth start error, the learned correction the rest.
  * per-detection covariance head (patch trunk on the target's 24 patches: frames, weighted residual, model of the others; own
    template; scalars) -> Lb_tc = chol(D S_tc D + 1e-3 diag(S_tc)), D = diag(exp(a_t + a_ck)), a in [-1, 3]. The coefficients are NOT
    rescaled (their windows are what FourPiSolve models).
Loss (fourpi_jsolve_loss): r = Y - Y*, Y* = W_eff . mu* (the matched emitter's noiseless own image in its patches); NLL(r; Lb) / (T C K)
+ w_solve NLL(r; chol(S) detached) / (T C K) (the solve anchor) + w_bg mean (b~ - b_true)^2 / (b_true + 1) + w_slope x binned
(slope - 1)^2 of the SIM-frame fractions and of the interference-channel fractions of n_tc = sum_q (target-basis model).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, norm_photons
from simcode.psf import fourpi_component
from .joint_learned import spd_solve, PatchTrunk

BASIS = ('inc', 'cr', 'ci', 'dx', 'dy', 'dz')
EXPORT = BASIS + ('flat',)
VREAD = 1.14**2 + 0.2**2


# ------------------------------------------------------------------------------------------------ geometry
def gather_patches(field, b, ctr, P):
    """field [B, T, C, H, W], b [n], ctr [n, C, 2] (x, y, long) -> patches [n, T, C, P, P] (zero outside), valid [n, C, P, P]"""
    B, T, C, H, W = field.shape
    h = P//2; o = torch.arange(P, device=field.device) - h
    X = ctr[:, :, 0, None] + o[None, None]; Y = ctr[:, :, 1, None] + o[None, None]           # [n, C, P]
    vx = (X >= 0) & (X < W); vy = (Y >= 0) & (Y < H)
    valid = (vy[:, :, :, None] & vx[:, :, None, :])
    Xc, Yc = X.clamp(0, W - 1), Y.clamp(0, H - 1)
    n = len(b)
    ch = torch.arange(C, device=field.device)
    tt = torch.arange(T, device=field.device)
    out = field[b[:, None, None, None, None], tt[None, :, None, None, None], ch[None, None, :, None, None],
                Yc[:, None, :, :, None], Xc[:, None, :, None, :]]
    return out*valid[:, None].to(out.dtype), valid


def paint(field_shape, b, ctr, patches, dev):
    """sum of patches [n, T, C, P, P] at ctr into a field [B, T, C, H, W] (clipped)"""
    B, T, C, H, W = field_shape
    n, _, _, P, _ = patches.shape
    out = torch.zeros(field_shape, device=dev)
    if n == 0: return out
    h = P//2; o = torch.arange(P, device=dev) - h
    X = ctr[:, :, 0, None] + o[None, None]; Y = ctr[:, :, 1, None] + o[None, None]
    ok = ((Y >= 0) & (Y < H))[:, :, :, None] & ((X >= 0) & (X < W))[:, :, None, :]           # [n, C, P, P]
    bb = b[:, None, None, None, None].expand(n, T, C, P, P)
    tt = torch.arange(T, device=dev)[None, :, None, None, None].expand(n, T, C, P, P)
    cc = torch.arange(C, device=dev)[None, None, :, None, None].expand(n, T, C, P, P)
    yy = Y.clamp(0, H - 1)[:, None, :, :, None].expand(n, T, C, P, P); xx = X.clamp(0, W - 1)[:, None, :, None, :].expand(n, T, C, P, P)
    out.index_put_((bb.reshape(-1), tt.reshape(-1), cc.reshape(-1), yy.reshape(-1), xx.reshape(-1)),
                   (patches*ok[:, None]).reshape(-1), accumulate=True)
    return out


def neighbours(b, x, y, M=6, r=11.5):
    """up to M other detections of the same window with L_inf ch0 distance < r -> idx [n, M] (long, -1 = none)"""
    n = len(b)
    if n == 0 or M == 0:
        return torch.full((n, M), -1, dtype=torch.long, device=b.device)
    from scipy.spatial import cKDTree
    pts = np.stack([x.detach().cpu().numpy() + b.cpu().numpy()*100000.0, y.detach().cpu().numpy()], 1)
    d, q = cKDTree(pts).query(pts, k=min(M + 1, n), p=np.inf, distance_upper_bound=r)
    d = d.reshape(n, -1); q = q.reshape(n, -1)
    self_ = q == np.arange(n)[:, None]
    ok = np.isfinite(d) & ~self_
    out = np.full((n, M), -1, np.int64)
    for j in range(n):
        v = q[j][ok[j]][:M]; out[j, :len(v)] = v
    return torch.as_tensor(out, device=b.device)


def window_slots(b, B):
    """slot of every detection within its window (0 .. count - 1) [n] and the largest count of a window"""
    if len(b) == 0:
        return b.clone(), 0
    order = torch.argsort(b, stable=True)
    cnt = torch.bincount(b, minlength=B)
    start = torch.cumsum(cnt, 0) - cnt
    slot = torch.empty_like(b)
    slot[order] = torch.arange(len(b), device=b.device) - start[b[order]]
    return slot, int(cnt.max())


def field_pairs(b, ctr, P, margin=6):
    """ordered pairs (j, i), i != j, of detections of the same window whose P x P channel patches overlap in at least one channel
    -> pj, pi [np] (long), s [np, C, 2] = ctr_i - ctr_j (long). Candidate pairs from the ch0 centres (L_inf < P + margin), then the
    exact per-channel test."""
    dev = ctr.device
    n = len(b)
    if n < 2:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z, torch.zeros(0, ctr.shape[1], 2, dtype=torch.long, device=dev)
    from scipy.spatial import cKDTree
    c0 = ctr[:, 0].double().cpu().numpy()
    pts = np.stack([c0[:, 0] + b.cpu().numpy()*1e6, c0[:, 1]], 1)
    pr = cKDTree(pts).query_pairs(P - 1 + margin, p=np.inf, output_type='ndarray')
    if len(pr) == 0:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z, torch.zeros(0, ctr.shape[1], 2, dtype=torch.long, device=dev)
    pr = torch.as_tensor(pr, device=dev, dtype=torch.long)
    pj = torch.cat([pr[:, 0], pr[:, 1]]); pi = torch.cat([pr[:, 1], pr[:, 0]])
    s = ctr[pi].long() - ctr[pj].long()
    ok = (s.abs().amax(-1) < P).any(-1)
    o = torch.argsort(pj[ok]*n + pi[ok])
    return pj[ok][o], pi[ok][o], s[ok][o]


def shift_cols(Bsrc, s, P):
    """columns Bsrc [np, Tg, C, k, P*P] of detection i sampled on detection j's patch grid (s = ctr_i - ctr_j [np, C, 2]; zero outside
    i's patch) -> [np, Tg, C, k, P*P]"""
    npair, Tg, C, k, Q = Bsrc.shape
    o = torch.arange(P, device=Bsrc.device)
    sx = o[None, None, :] - s[..., 0, None]; sy = o[None, None, :] - s[..., 1, None]                 # [np, C, P]
    vx = (sx >= 0) & (sx < P); vy = (sy >= 0) & (sy < P)
    src = (sy.clamp(0, P - 1)[..., :, None]*P + sx.clamp(0, P - 1)[..., None, :]).reshape(npair, 1, C, 1, Q)
    m = (vy[..., :, None] & vx[..., None, :]).reshape(npair, 1, C, 1, Q)
    return torch.gather(Bsrc, 4, src.expand(-1, Tg, -1, k, -1))*m


def patch_poly(ctr, H, W, P):
    """the field affine basis (1, u, v) at the pixels of every channel patch -> [n, C, 3, P*P] (u, v in [-1, 1] over the crop)"""
    n, C, _ = ctr.shape; dev = ctr.device
    o = torch.arange(P, device=dev) - P//2
    X = (ctr[:, :, 0, None] + o).float(); Y = (ctr[:, :, 1, None] + o).float()
    u = (X - (W - 1)/2)/max((W - 1)/2, 1.); v = (Y - (H - 1)/2)/max((H - 1)/2, 1.)
    one = torch.ones(n, C, P, P, device=dev)
    return torch.stack([one, u[:, :, None, :].expand(n, C, P, P), v[:, :, :, None].expand(n, C, P, P)], 2).reshape(n, C, 3, P*P)


def field_poly(H, W, dev):
    """(1, u, v) over the crop [3, H*W]"""
    v, u = torch.meshgrid((torch.arange(H, device=dev, dtype=torch.float32) - (H - 1)/2)/max((H - 1)/2, 1.),
                          (torch.arange(W, device=dev, dtype=torch.float32) - (W - 1)/2)/max((W - 1)/2, 1.), indexing='ij')
    return torch.stack([torch.ones_like(u), u, v]).reshape(3, H*W)


def chol_robust(S):
    """Cholesky of covariance blocks S [..., K, K]; the blocks that fail get a relative diagonal jitter 1e-4, 1e-3, 1e-2 (others unchanged)"""
    L, info = torch.linalg.cholesky_ex(S)
    d = S.diagonal(dim1=-2, dim2=-1).abs().clamp(min=1e-12)
    for eps in (1e-4, 1e-3, 1e-2):
        bad = (info > 0) | ~torch.isfinite(L).flatten(-2).all(-1)
        if not bool(bad.any()):
            break
        L2, info2 = torch.linalg.cholesky_ex(S + eps*torch.diag_embed(d))
        L = torch.where(bad[..., None, None], L2, L); info = torch.where(bad, info2, info)
    return L


def _ckpt(f, *args):
    if torch.is_grad_enabled() and any(torch.is_tensor(a) and a.requires_grad for a in args):
        from torch.utils.checkpoint import checkpoint
        return checkpoint(f, *args, use_reentrant=False)
    return f(*args)


def _pair_gram(BV, Bs, pj):
    """cross blocks sum_q B_j(q) V(q) B_i(q - s) of the pairs [np, T, C, kd, kd] (recomputed in backward: no per-pair copies kept)"""
    return _ckpt(lambda BV_, Bs_: BV_[pj] @ Bs_.transpose(-1, -2), BV, Bs)


def _pair_window(Ap, bj, Rexp_j, R_i, Bs):
    """window parts sum_l Ainv[g_j, l_i] B_il(q - s) of the pairs on j's patch [np, T, C, K, Q]"""
    return _ckpt(lambda Ap_: Ap_[bj[:, None, None], Rexp_j[:, :, None], R_i[:, None, :]].permute(0, 3, 4, 1, 2) @ Bs, Ap)


def native_bg_start(bgreg, grids, frames, stacked=False):
    """registered per-frame background maps of the detection network bgreg [B, T, H, W] (sum; or [B, T*C, H, W] stacked) ->
    native per-channel start b0 [B, T, C, H, W]: bilinear at each native pixel's ch0 position (grids [B, C, H, W, 2], forward
    map), x the channel share s_tc = median(frame t, c) / sum_c median (stacked: the channel's own map, no share)."""
    B, T, C, H, W = frames.shape
    out = torch.zeros(B, T, C, H, W, device=frames.device)
    if stacked:
        bg = bgreg.reshape(B, T, C, *bgreg.shape[-2:])
        for c in range(C):
            out[:, :, c] = F.grid_sample(bg[:, :, c].float(), grids[:, c], mode='bilinear', padding_mode='border', align_corners=True)
        return out
    med = frames.reshape(B, T, C, -1).median(-1).values.clamp(min=1e-3)
    share = med/med.sum(2, keepdim=True)
    for c in range(C):
        out[:, :, c] = F.grid_sample(bgreg.float(), grids[:, c], mode='bilinear', padding_mode='border', align_corners=True)*share[:, :, c, None, None]
    return out


def frame_channel_fractions(frames):
    """per-(frame, channel) share f_tc [B, T, C] of the window background (sums to 1 over the T x C frame / channel crops): the median of
    each native frame / channel crop (photons) over the whole crop / tile, / its sum over the window's frames and channels. The 4Pi form
    of patch_int.frame_fractions (widefield jsolve_v4b start); non-positive levels -> clamped at 1e-3."""
    B, T, C = frames.shape[:3]
    lv = frames.float().reshape(B, T, C, -1).median(-1).values.clamp(min=1e-3)
    return lv/lv.sum((1, 2), keepdim=True)


def native_bg_start_window(bgA, grids, frames, sanitize=True):
    """window background map of the detection network bgA [B, H, W] (registered geometry; the window sum over frames (and channels:
    the registered channel sum, or the 24 stacked planes) of a bg_frames 1 network) -> native start b0 [B, T, C, H, W] =
    bilinear at each native pixel's ch0 position (grids [B, C, H, W, 2], forward map) x f_tc (frame_channel_fractions): the widefield
    jsolve_v4b start (A's window bg x the frame's share of the FOV median), per frame AND channel."""
    from .joint_learned import sanitize_bgA
    B, T, C, H, W = frames.shape
    bg_use = sanitize_bgA(bgA.float()) if sanitize else bgA.float()
    f = frame_channel_fractions(frames)
    out = torch.zeros(B, T, C, H, W, device=frames.device)
    for c in range(C):
        wc = F.grid_sample(bg_use[:, None], grids[:, c], mode='bilinear', padding_mode='border', align_corners=True)   # [B, 1, H, W]
        out[:, :, c] = wc*f[:, :, c, None, None]
    return out


BG_STARTS = ('auto', 'frames', 'window')


def bg_start(A, out, grids, frames, stacked=False, mode='auto'):
    """background start of the 4Pi joint intensity solve from the detection network A's output (out = A(frames_registered)):
    mode 'auto' (default): A's per-frame maps x the channel share (native_bg_start) for a bg_frames > 1 network, else A's window
    bg map x f_tc (native_bg_start_window; the jsolve_v4b start, the final setup's bg_frames 1 network); 'frames': the per-frame path
    (requires a bg_frames > 1 network); 'window': A's window bg map x f_tc for any network (a bg_frames > 1 network's window map is the
    sum of its per-frame maps)."""
    from .joint_learned import a_bg_frames
    if mode not in BG_STARTS:
        raise ValueError(f'bg_start {mode!r}: one of {BG_STARTS}')
    bgreg = a_bg_frames(A, out)
    if mode == 'frames' and bgreg is None:
        raise ValueError("bg_start 'frames': the detection network has no per-frame background maps (bg_frames 1)")
    if bgreg is not None and mode in ('auto', 'frames'):
        return native_bg_start(bgreg, grids, frames, stacked=stacked)
    bgA = bgreg.sum(1) if bgreg is not None else out[:, 0, 4]
    return native_bg_start_window(bgA, grids, frames)


def model_image(a, G):
    """sum_k a_k G_k: a [n, T, C, k], G [n, Tg, C, k, Q] (Tg = 1 or T) -> [n, T, C, Q]"""
    return (a[..., None]*G).sum(3)


# ------------------------------------------------------------------------------------------------ module
class JointFourPi(nn.Module):
    def __init__(self, T=6, C=4, P=15, basis=BASIS, export_flat=True, nb_basis=('inc', 'cr', 'ci'), M=6, nb_r=11.5, n_irls0=3,
                 wch=48, wblk=4, ch=64, nblk=4, hidden=192, logw_clamp=4.0, learn_bg=True, ridge=1e-6, eps=1e-3, vread=VREAD,
                 bf16=True, a_range=(-1.0, 3.0), w_frames='per_frame', solve='field', logw_soft=False, logw_center=False, bg_qmax=0.0,
                 weight_mode='logw', huber_tau=0.0):
        super().__init__()
        if w_frames not in ('per_frame', 'shared'):
            raise ValueError(f"w_frames {w_frames!r}: 'per_frame' or 'shared'")
        if solve not in ('local', 'field'):
            raise ValueError(f"solve {solve!r}: 'local' or 'field'")
        self.w_frames, self.solve_mode = w_frames, solve
        for k in tuple(basis) + tuple(nb_basis):
            if k not in BASIS: raise ValueError(f'basis {k!r}: one of {BASIS}')
        if basis[0] != 'inc': raise ValueError("basis[0] must be 'inc' (the photon read-out Y[..., 0])")
        self.T, self.C, self.P, self.M, self.nb_r, self.n_irls0 = T, C, P, int(M), float(nb_r), int(n_irls0)
        self.basis, self.nb_basis, self.export_flat = tuple(basis), tuple(nb_basis), bool(export_flat)
        self.Kt, self.Kn = len(self.basis), len(self.nb_basis)
        self.K = self.Kt + (1 if self.export_flat else 0)
        self.ncol = self.Kt + self.M*self.Kn + 3
        self.logw_clamp, self.learn_bg, self.ridge, self.eps, self.vread, self.bf16 = float(logw_clamp), bool(learn_bg), ridge, eps, float(vread), bf16
        self.a_range = tuple(a_range)
        # log-weight bound (2026-11-28): logw_clamp default 4 = the widefield jsolve_v4b bound (hard clamp; was 1.5, the m1809 final-run
        # stabiliser, which every config / jsolve4pi.json written before states explicitly). logw_soft: m = c tanh(raw / c) (keeps the
        # gradient beyond the bound); logw_center: raw minus its pixel mean per (window, frame, channel) map before the bound (a common
        # offset of a map is irrelevant to its (t, c) WLS block: the null direction along which the m25 / m1809 weights drifted into the
        # clamp). bg_qmax > 0: soft bound of the learned bg correction, eta = qmax tanh(eta_raw / qmax). All off by default
        # (joint_learned's options of the same names).
        if weight_mode not in ('logw', 'var_extra'):
            raise ValueError(f"weight_mode {weight_mode!r}: 'logw' or 'var_extra'")
        self.weight_mode, self.huber_tau = weight_mode, float(huber_tau)
        if self.huber_tau < 0: raise ValueError('huber_tau must be >= 0')
        self.logw_soft, self.logw_center, self.bg_qmax = bool(logw_soft), bool(logw_center), float(bg_qmax)
        if self.bg_qmax < 0: raise ValueError('bg_qmax must be >= 0')
        self.nw = T if w_frames == 'per_frame' else 1          # 'shared': frame-symmetric input, one weight / bg map for all frames
        self.w_shared_sym = (self.weight_mode == 'var_extra' and self.nw == 1)
        cin = (5 + C) if self.w_shared_sym else (4*self.nw + C)
        self.wcin = nn.Conv2d(cin, wch, 3, padding=1)
        self.wblk = nn.Sequential(*[ResBlock(wch, (1, 2, 4, 1, 2, 1)[i % 6]) for i in range(wblk)])
        self.wout = nn.Conv2d(wch, self.nw*(2 if self.learn_bg else 1), 1)
        nn.init.zeros_(self.wout.weight); nn.init.zeros_(self.wout.bias)
        if self.weight_mode == 'var_extra':
            with torch.no_grad():
                self.wout.bias[:self.nw].fill_(-3.0)           # softplus(-3)^2 ~= 0.0024 -> starts near plain Poisson WLS
        cin_e = 3*T*C + C + 2
        self.nsc = T*C + 7
        self.head = PatchTrunk(cin_e, self.nsc, T + C*self.K, ch, nblk, hidden)
        self.lut = None             # the 4Pi LUT (simcode.psf.fourpi_spline), set by the caller
        self.luts_angle = None      # optional per-angle LUTs [angle0, angle1] (excitation-angle dependent PSF); None = self.lut for every frame
        self.ang = (0, 0, 0, 1, 1, 1)[:T] if T == 6 else (0,)*T

    def kwargs(self):
        return dict(T=self.T, C=self.C, P=self.P, w_frames=self.w_frames, solve=self.solve_mode, basis=list(self.basis), export_flat=self.export_flat, nb_basis=list(self.nb_basis), M=self.M,
                    nb_r=self.nb_r, n_irls0=self.n_irls0, logw_clamp=self.logw_clamp, learn_bg=self.learn_bg, vread=self.vread, a_range=list(self.a_range),
                    logw_soft=self.logw_soft, logw_center=self.logw_center, bg_qmax=self.bg_qmax,
                    weight_mode=self.weight_mode, huber_tau=self.huber_tau)

    # -------------------------------------------------------------- templates and design
    def frame_luts(self):
        """the LUT of every template group: [lut] (one PSF for all frames) or the per-frame LUTs of the per-angle PSFs"""
        if self.luts_angle is None:
            return [self.lut]
        return [self.luts_angle[a] for a in self.ang]

    @torch.no_grad()
    def templates(self, dxy, z, doff, which):
        """[n, Tg, C, len(which), P, P]: the basis functions at (dxy + doff_c, z), / sum_patch inc (dz per 0.1 um); Tg = 1 (one PSF)
        or T (per-angle PSFs: every frame its excitation angle's LUT)"""
        n = len(z); C, P = self.C, self.P
        luts = self.frame_luts()
        out = torch.zeros(n, len(luts), C, len(which), P, P, device=z.device)
        if n == 0: return out
        zc = z.clamp(-0.58, 0.58)
        done = {}
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):     # exact spline values (TF32 convolutions: ~1e-3 errors)
            self._templates_into(out, luts, done, dxy, zc, doff, which)
        return out

    def _templates_into(self, out, luts, done, dxy, zc, doff, which):
        C = self.C
        for g, lut in enumerate(luts):
            if id(lut) in done:
                out[:, g] = out[:, done[id(lut)]]; continue
            done[id(lut)] = g
            for c in range(C):
                pos = torch.stack([dxy[:, 0] + doff[:, c, 0], dxy[:, 1] + doff[:, c, 1], zc], 1)
                v, gx, gy, gz = fourpi_component(lut, 0, c, pos, True)
                s = v.sum((-1, -2), keepdim=True).clamp(min=1e-6)
                cols = {'inc': v, 'dx': gx, 'dy': gy, 'dz': 0.1*gz}
                if 'cr' in which: cols['cr'] = fourpi_component(lut, 1, c, pos)
                if 'ci' in which: cols['ci'] = fourpi_component(lut, 2, c, pos)
                out[:, g, c] = torch.stack([cols[k]/s for k in which], 1)

    @torch.no_grad()
    def design(self, det, nbr):
        """G [n, Tg, C, ncol, P*P] (target basis | M neighbours x nb_basis | 1, u, v) and the target basis Bt [n, Tg, C, Kt, P, P]
        (Tg = 1, or T with per-angle PSFs)"""
        n = len(det['z']); C, P, M = self.C, self.P, self.M
        dev = det['z'].device
        Bt = self.templates(det['dxy'], det['z'], det['doff'], self.basis)
        Tg = Bt.shape[1]
        cols = [Bt.reshape(n, Tg, C, self.Kt, P*P)]
        if M:
            ii = nbr.clamp(min=0)
            have = (nbr >= 0)
            if 'nb_tmpl' in det:     # neighbours given explicitly (pipeline subsets): their templates [n, M, Tg, C, Kn, P, P]
                Bn_src = det['nb_tmpl']
            else:
                Bn_own = Bt[:, :, :, [self.basis.index(k) for k in self.nb_basis]] if set(self.nb_basis) <= set(self.basis) else \
                    self.templates(det['dxy'], det['z'], det['doff'], self.nb_basis)
                Bn_src = Bn_own[ii]                                                    # [n, M, Tg, C, Kn, P, P]
            s = (det['nb_ctr'] if 'nb_ctr' in det else det['ctr'][ii]) - det['ctr'][:, None]   # [n, M, C, 2] integer shift
            o = torch.arange(P, device=dev)
            sx = o[None, None, None, :] - s[..., 0, None]; sy = o[None, None, None, :] - s[..., 1, None]   # source index [n, M, C, P]
            vx = (sx >= 0) & (sx < P); vy = (sy >= 0) & (sy < P)
            src = (sy.clamp(0, P - 1)[..., :, None]*P + sx.clamp(0, P - 1)[..., None, :]).reshape(n, M, 1, C, 1, P*P)
            m = (vy[..., :, None] & vx[..., None, :]).reshape(n, M, 1, C, 1, P*P) & have[:, :, None, None, None, None]
            Bs = torch.gather(Bn_src.reshape(n, M, Tg, C, self.Kn, P*P), 5, src.expand(-1, -1, Tg, -1, self.Kn, -1))*m
            cols.append(Bs.permute(0, 2, 3, 1, 4, 5).reshape(n, Tg, C, M*self.Kn, P*P))
        u = (torch.arange(P, device=dev, dtype=torch.float32) - P//2)/(P//2)
        vv, uu = torch.meshgrid(u, u, indexing='ij')
        poly = torch.stack([torch.ones_like(uu), uu, vv]).reshape(1, 1, 1, 3, P*P).expand(n, Tg, C, 3, P*P)
        cols.append(poly)
        return torch.cat(cols, 3), Bt

    def ls(self, G, y, bt, Wp):
        """per (n, t, c): a = (G W G^T)^-1 G W (y - bt); G [n, Tg, C, ncol, Q], y / bt / Wp [n, T, C, Q] -> a [n, T, C, ncol], L, GW"""
        G = G.expand(-1, Wp.shape[1], -1, -1, -1)
        Gw = G*Wp[:, :, :, None, :]                                                    # [n, T, C, ncol, Q]
        A = torch.einsum('ntckq,ntcjq->ntckj', Gw, G)
        r = torch.einsum('ntckq,ntcq->ntck', Gw, y - bt)
        # unused neighbour slots (all-zero columns): identity rows
        dA = A.diagonal(dim1=-2, dim2=-1)
        empty = (dA <= 1e-12*dA.amax(-1, keepdim=True).clamp(min=1e-30)).to(A.dtype)
        A = A + torch.diag_embed(empty*dA.amax(-1, keepdim=True).clamp(min=1e-12))
        a, L = spd_solve(A, r, self.ridge)
        return a, L, Gw

    def rows(self):
        """indices of the exported rows in the design (target basis, + the constant background column)"""
        r = list(range(self.Kt))
        if self.export_flat: r.append(self.ncol - 3)
        return r

    # -------------------------------------------------------------- forward pieces
    @torch.no_grad()
    def pass0(self, G, y, b0, valid):
        """fixed-weight fit (n_irls0 IRLS iterations from mu = b0) -> mu0 [n, T, C, Q], a0 [n, T, C, ncol]"""
        mu = b0.clamp(min=self.eps)
        for _ in range(max(1, self.n_irls0)):
            Wp = valid/(mu.clamp(min=self.eps) + self.vread)
            a, _, _ = self.ls(G, y, b0, Wp)
            mu = b0 + model_image(a, G)
        return mu, a

    def _field_maps_raw(self, frames, b0, own0, mu0f):
        """weight / bg CNN on native fields [B, T, C, H, W] -> raw weight output mr [B, nw, C, H, W], eta [B, T, C, H, W]"""
        B, T, C, H, W = frames.shape
        wres = ((frames - mu0f)/(mu0f.clamp(min=self.eps) + self.vread).sqrt()).clamp(-8, 8)/2
        if self.w_shared_sym: # strictly frame-permutation-invariant context (widefield Scheme A v4 parity)
            x = torch.cat([norm_photons(frames.mean(1, keepdim=True)), norm_photons(b0.mean(1, keepdim=True)),
                           norm_photons(own0.mean(1, keepdim=True)), wres.pow(2).mean(1, keepdim=True).sqrt(),
                           wres.mean(1, keepdim=True)], 1)
        elif self.nw == 1:    # frame-symmetric context (frame means, residual rms)
            x = torch.cat([norm_photons(frames.mean(1, keepdim=True)), norm_photons(b0.mean(1, keepdim=True)),
                           norm_photons(own0.mean(1, keepdim=True)), wres.pow(2).mean(1, keepdim=True).sqrt()], 1)
        else:
            x = torch.cat([norm_photons(frames), norm_photons(b0), norm_photons(own0), wres], 1)    # [B, 4T, C, H, W]
        x = x.permute(0, 2, 1, 3, 4).reshape(B*C, x.shape[1], H, W)
        oh = torch.eye(C, device=frames.device)[None].expand(B, C, C).reshape(B*C, C, 1, 1).expand(-1, -1, H, W)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and frames.is_cuda):
            h = self.wblk(F.gelu(self.wcin(torch.cat([x, oh], 1))))
        o = self.wout(h.float()).reshape(B, C, -1, H, W).permute(0, 2, 1, 3, 4)               # [B, nw or 2 nw, C, H, W]
        nw = self.nw
        mr = o[:, :nw]
        eta = o[:, nw:] if self.learn_bg else torch.zeros_like(mr)
        if self.learn_bg and self.bg_qmax > 0:
            eta = self.bg_qmax*torch.tanh(eta/self.bg_qmax)
        return mr, eta.expand(B, T, C, H, W)

    def _weights_from_raw(self, mr, frames, mu0f):
        """raw weight output mr [B, nw, C, H, W] -> (Vf, m, var_extra, ve_ratio); var_extra/ve_ratio are None in logw mode"""
        B, T, C, H, W = frames.shape
        mu0w = mu0f.mean(1, keepdim=True).expand_as(mu0f) if self.nw == 1 else mu0f
        v_base = mu0w.clamp(min=self.eps) + self.vread
        if self.weight_mode == 'var_extra':
            v_scale = v_base[:, :self.nw]
            raw_ve = F.softplus(mr).square()
            ve_ratio = 20.0*torch.tanh(raw_ve/20.0)
            var_extra = (v_scale*ve_ratio).expand(B, T, C, H, W)
            V0 = v_base + var_extra
            if self.huber_tau > 0:
                rmean = ((frames - mu0f)/V0.detach().sqrt()).mean(1, keepdim=True).abs()
                whub = torch.where(rmean > self.huber_tau, self.huber_tau/rmean.clamp(min=1e-6), torch.ones_like(rmean))
                Vf = whub/V0
            else:
                Vf = 1.0/V0
            m = -torch.log1p(var_extra/v_base)
            return Vf, m, var_extra, ve_ratio
        if self.logw_center:
            mr = mr - mr.mean((-1, -2), keepdim=True)
        m = (self.logw_clamp*torch.tanh(mr/self.logw_clamp) if self.logw_soft else mr.clamp(-self.logw_clamp, self.logw_clamp)).expand(B, T, C, H, W)
        return torch.exp(m)/v_base, m, None, None

    def field_maps(self, frames, b0, own0, mu0f):
        """weight / bg network on the native fields [B, T, C, H, W] -> m, eta [B, T, C, H, W] (eta = 0 without learn_bg)"""
        mr, eta = self._field_maps_raw(frames, b0, own0, mu0f)
        _, m, _, _ = self._weights_from_raw(mr, frames, mu0f)
        return m, eta

    def solve(self, det, nbr, y, b0p, valid, m_p, eta_p, mu0p, a_head=None, Wp_override=None, ve_p=None):
        """the learned local solve from patches: y / b0p / mu0p / m_p / eta_p [n, T, C, P, P], valid [n, C, P, P] -> dict
        (Y, W, Wsum, S, L0, Lb, a, mu1, Bt, ...); a_head [n, T + C K] (stored head output) skips the head."""
        n, T, C, P, _ = y.shape
        Q = P*P
        G, Bt = self.design(det, nbr)
        vf = valid[:, None].float().reshape(n, 1, C, Q)
        if Wp_override is not None:
            Wp = Wp_override.reshape(n, T, C, Q)*vf
        else:
            mu0w = mu0p.reshape(n, T, C, Q)
            if self.nw == 1:      # frame-shared weights: the frame mean of the pass-0 model
                mu0w = mu0w.mean(1, keepdim=True).expand(n, T, C, Q)
            Wp = torch.exp(m_p.reshape(n, T, C, Q))/(mu0w.clamp(min=self.eps) + self.vread)*vf
        bt = b0p.reshape(n, T, C, Q) + eta_p.reshape(n, T, C, Q)*(b0p.reshape(n, T, C, Q).clamp(min=0) + 1).sqrt()
        veq = ve_p.reshape(n, T, C, Q) if ve_p is not None else None
        return self.solve_core(det, nbr, y.reshape(n, T, C, Q).float(), bt, Wp, a_head, G, Bt, veq)

    def solve_core(self, det, nbr, yq, bt, Wp, a_head=None, G=None, Bt=None, veq=None):
        """the local solve from the data, background and weight patches yq / bt / Wp [n, T, C, P*P] (pipeline: stored patches)"""
        n, T, C, Q = yq.shape; P = self.P
        if G is None:
            G, Bt = self.design(det, nbr)
        a, L, Gw = self.ls(G, yq, bt, Wp)
        rows = self.rows()
        Ainv = torch.cholesky_inverse(L)
        Weff = torch.einsum('ntckj,ntcjq->ntckq', Ainv[..., rows, :], Gw)                  # [n, T, C, K, Q]
        Y = a[..., rows]
        with torch.no_grad():
            mu1 = bt + model_image(a, G)
            V = mu1.clamp(min=self.eps) + self.vread + (veq.detach() if veq is not None else 0.0)
            Wd = Weff.detach()
            S = torch.einsum('ntckq,ntcjq->ntckj', Wd*V[:, :, :, None], Wd)
            S = S + 1e-6*torch.diag_embed(S.diagonal(dim1=-2, dim2=-1))          # per-entry relative jitter (the rows differ by 1e6 in scale)
            L0 = torch.linalg.cholesky_ex(S)[0]
            own = model_image(a[..., :self.Kt], G[:, :, :, :self.Kt])
        Wx, Wsx = Weff.reshape(n, T, C, self.K, P, P), Weff.sum(-1)
        if self.nw == 1 and G.shape[1] == 1:   # frame-shared weights and one PSF: the same window for every frame (FourPiSolve's [n,4,K,P,P])
            Wx, Wsx = Wx[:, 0], Wsx[:, 0]
        out = dict(Y=Y, W=Wx, Wsum=Wsx, S=S, L0=L0, a_all=a, mu1=mu1, bt=bt, Wp=Wp,
                   Bt=Bt, own=own, G=G)
        if a_head is None:
            a_head = self.cov_head(det, nbr, yq, mu1, V, own, Bt, S) if n else torch.zeros(0, T + C*self.K, device=yq.device)
        out['a_head'] = a_head
        out['Lb'] = self.chol_learned(S, a_head)
        return out

    def cov_head(self, det, nbr, yq, mu1, V, own, Bt, S):
        n, T, C, Q = yq.shape; P = self.P
        wres = ((yq - mu1)/V.sqrt()).clamp(-8, 8)/2
        others = (mu1 - own).detach()
        g = Bt[:, 0, :, 0]/Bt[:, 0, :, 0].amax((-1, -2), keepdim=True).clamp(min=1e-9)
        of = torch.arange(P, device=yq.device, dtype=torch.float32) - P//2
        ox = (of[None, None, :].expand(n, P, P)/(P//2))[:, None]; oy = (of[None, :, None].expand(n, P, P)/(P//2))[:, None]
        x = torch.cat([norm_photons(yq).reshape(n, T*C, P, P), wres.reshape(n, T*C, P, P), norm_photons(others).reshape(n, T*C, P, P),
                       g, ox, oy], 1)
        dS = S.diagonal(dim1=-2, dim2=-1)[..., 0].clamp(min=1e-6).log().reshape(n, T*C)
        nn_ = (nbr >= 0).float().sum(1, keepdim=True)/max(self.M, 1)
        sc = torch.cat([dS/5, det['z'][:, None], torch.stack([det['sx'], det['sy'], det['sz']], 1).float().clamp(min=1e-4).log(),
                        det['p'].float()[:, None], norm_photons(det['N'].float())[:, None]/5, nn_], 1)
        return self.head(x, sc, self.bf16)

    def chol_learned(self, S, a_head):
        n, T, C, K, _ = S.shape
        at = a_head[:, :T]; ack = a_head[:, T:].reshape(n, C, K)
        a = (at[:, :, None, None] + ack[:, None]).clamp(*self.a_range)
        D = torch.exp(a)
        Sl = D[..., :, None]*S*D[..., None, :] + 1e-3*torch.diag_embed(S.diagonal(dim1=-2, dim2=-1))
        L, info = torch.linalg.cholesky_ex(Sl)
        if bool((info > 0).any()):
            L, _ = torch.linalg.cholesky_ex(Sl + 1e-2*torch.diag_embed(S.diagonal(dim1=-2, dim2=-1)))
        return L

    def forward(self, frames, b0, det, nbr=None):
        """frames / b0 [B, T, C, H, W] (native channel crops, e), det: b, dxy [n, 2], z, ctr [n, C, 2] (long), doff [n, C, 2], p, N, sx,
        sy, sz (+ x, y ch0 for the neighbour search) -> solve() dict + m, eta fields, patches (y, b0p, mu0p, m_p, eta_p, valid), nbr.
        solve 'field': forward_field (one joint system per window, frame and channel)."""
        if self.solve_mode == 'field':
            return self.forward_field(frames, b0, det)
        b = det['b'].long()
        if nbr is None:
            nbr = neighbours(b, det['x'], det['y'], self.M, self.nb_r)
        P = self.P
        y, valid = gather_patches(frames.float(), b, det['ctr'], P)
        b0p, _ = gather_patches(b0.float(), b, det['ctr'], P)
        n, T, C = y.shape[:3]
        Q = P*P
        G, Bt = self.design(det, nbr)
        mu0, a0 = self.pass0(G, y.reshape(n, T, C, Q), b0p.reshape(n, T, C, Q), valid[:, None].float().reshape(n, 1, C, Q))
        with torch.no_grad():
            own0 = model_image(a0[..., :self.Kt], G[:, :, :, :self.Kt]).reshape(n, T, C, P, P)
            ownf = paint(frames.shape, b, det['ctr'], own0, frames.device)
            mu0f = b0 + ownf
        mr, eta = self._field_maps_raw(frames.float(), b0.float(), ownf, mu0f)
        Vf, m, var_extra, ve_ratio = self._weights_from_raw(mr, frames.float(), mu0f)
        m_p, _ = gather_patches(m, b, det['ctr'], P); eta_p, _ = gather_patches(eta, b, det['ctr'], P)
        if var_extra is not None:
            Vf_p, _ = gather_patches(Vf, b, det['ctr'], P)
            ve_p, _ = gather_patches(var_extra, b, det['ctr'], P)
            o = self.solve(det, nbr, y, b0p, valid, m_p, eta_p, mu0.reshape(n, T, C, P, P), Wp_override=Vf_p, ve_p=ve_p)
        else:
            o = self.solve(det, nbr, y, b0p, valid, m_p, eta_p, mu0.reshape(n, T, C, P, P))
        bgmap = b0 + eta*(b0.clamp(min=0) + 1).sqrt()
        o.update(m=m, eta=eta, bgmap=bgmap, nbr=nbr, Y0=a0[..., :1], patches=dict(y=y, b0p=b0p, mu0p=mu0.reshape(n, T, C, P, P), m_p=m_p,
                                                                                     eta_p=eta_p, valid=valid))
        if var_extra is not None:
            o['var_extra'] = var_extra[:, :self.nw]
            o['ve_ratio'] = ve_ratio
        return o

    # -------------------------------------------------------------- field-wide variant (solve 'field')
    # Per window b, frame t and channel c ONE joint weighted LS over all detections of the window: every detection j has kd = Kt (+ 1)
    # columns on its native P x P patch (its target basis Bt, + the patch indicator 'flat' with export_flat), plus an affine background
    # (1, u, v) over the whole native channel crop; unknowns U = D_max kd + 3 (D_max = most detections of a window in the batch; unused
    # slots are identity rows). A = G^T V G is assembled from the patches (own blocks, the blocks of all overlapping pairs, the affine
    # rows), solved densely (Jacobi-scaled Cholesky). The effective window of an exported row g of detection j is
    # W_g(q) = V(q) sum_l Ainv[g, l] G_l(q); on j's patch it is evaluated exactly (own columns, the shifted columns of every overlapping
    # detection, the affine rows) and exported as W [n, T, C, K, P, P]. FourPiSolve's model image of j lives on that patch, so the
    # patch restriction is exact for the model (E[Y_j] = W_patch . own_j); what the restriction drops is the response to the TRUE own
    # image outside the 15 x 15 patch (PSF tails), see field_response / analysis/fourpi_final/field_vs_local.py.
    # Covariance: the full-field sandwich S_j = Ainv[g, :] (G^T V^2 (mu1 + vread) G) Ainv[:, g] (not truncated).
    def field_geometry(self, det, B, H, W):
        """per-batch geometry of the field-wide solve: columns Bj [n, Tg, C, kd, Q], window slots, overlapping pairs and their shifted
        columns Bs [np, Tg, C, kd, Q] (i's columns on j's patch grid), patch / field affine bases"""
        n = len(det['z']); C, P = self.C, self.P; Q = P*P; dev = det['z'].device
        b = det['b'].long(); ctr = det['ctr'].long()
        Bt = self.templates(det['dxy'], det['z'], det['doff'], self.basis)
        Tg = Bt.shape[1]
        cols = [Bt.reshape(n, Tg, C, self.Kt, Q)]
        if self.export_flat:
            cols.append(torch.ones(n, Tg, C, 1, Q, device=dev))
        Bj = torch.cat(cols, 3)
        kd = Bj.shape[3]
        slot, Dmax = window_slots(b, B)
        U = Dmax*kd + 3
        R = slot[:, None]*kd + torch.arange(kd, device=dev)[None]                         # [n, kd] rows of j's columns
        rows_loc = torch.as_tensor(self.rows_field(), device=dev)
        pj, pi, s = field_pairs(b, ctr, P)
        Bs = shift_cols(Bj[pi], s, P) if len(pj) else Bj.new_zeros(0, Tg, C, kd, Q)
        return dict(n=n, B=B, H=H, W=W, b=b, ctr=ctr, Bj=Bj, Bt=Bt, kd=kd, slot=slot, Dmax=Dmax, U=U, R=R, Rexp=slot[:, None]*kd + rows_loc[None],
                    Pi=torch.arange(U - 3, U, device=dev), pj=pj, pi=pi, s=s, Bs=Bs, pp=patch_poly(ctr, H, W, P), fp=field_poly(H, W, dev))

    def rows_field(self):
        """exported rows within a detection's kd columns (target basis, + the patch indicator)"""
        return list(range(self.Kt)) + ([self.Kt] if self.export_flat else [])

    def field_system(self, g, Vf, Rf=None, chunk=1024):
        """normal matrix A [B, T, C, U, U] of the field-wide fit with pixel weights Vf [B, T, C, H, W] (and the right side r [B, T, C, U]
        of the weighted data Rf = Vf (y - b~))"""
        B, T, C, H, W = Vf.shape
        n, kd, U, P = g['n'], g['kd'], g['U'], self.P; Q = P*P
        b, R, Pi = g['b'], g['R'], g['Pi']
        Bj = g['Bj'].expand(n, T, C, kd, Q)
        Vp = gather_patches(Vf, b, g['ctr'], P)[0].reshape(n, T, C, Q)
        BV = Bj*Vp[:, :, :, None]
        A = Vf.new_zeros(B, U, U, T, C)
        p3 = lambda X: X.permute(0, 3, 4, 1, 2)
        if n:
            A.index_put_((b[:, None, None], R[:, :, None], R[:, None, :]), p3(BV @ Bj.transpose(-1, -2)), accumulate=True)
            Ajp = BV @ g['pp'][:, None].transpose(-1, -2)                                     # [n, T, C, kd, 3]
            A.index_put_((b[:, None, None], R[:, :, None], Pi[None, None, :]), p3(Ajp), accumulate=True)
            A.index_put_((b[:, None, None], Pi[None, :, None], R[:, None, :]), p3(Ajp.transpose(-1, -2)), accumulate=True)
            pj, pi = g['pj'], g['pi']
            for k0 in range(0, len(pj), chunk):
                sl = slice(k0, k0 + chunk)
                Ac = _pair_gram(BV, g['Bs'][sl], pj[sl])
                A.index_put_((b[pj[sl]][:, None, None], R[pj[sl]][:, :, None], R[pi[sl]][:, None, :]), p3(Ac), accumulate=True)
        fp = g['fp']
        App = torch.einsum('btcq,pq,rq->bprtc', Vf.reshape(B, T, C, H*W), fp, fp)
        A.index_put_((torch.arange(B, device=Vf.device)[:, None, None], Pi[None, :, None], Pi[None, None, :]), App, accumulate=True)
        A = A.permute(0, 3, 4, 1, 2)
        if Rf is None:
            return A
        Rp = gather_patches(Rf, b, g['ctr'], P)[0].reshape(n, T, C, Q)
        r = Vf.new_zeros(B, U, T, C)
        if n:
            r.index_put_((b[:, None], R), (Bj @ Rp[..., None])[..., 0].permute(0, 3, 1, 2), accumulate=True)
        r.index_put_((torch.arange(B, device=Vf.device)[:, None], Pi[None, :]), torch.einsum('btcq,pq->bptc', Rf.reshape(B, T, C, H*W), fp),
                        accumulate=True)
        return A, r.permute(0, 2, 3, 1)

    def field_ls(self, A, r, inverse=True):
        """Jacobi-scaled Cholesky solve of the field systems (unused slots: identity rows) -> u [B, T, C, U], Ainv (or None)"""
        d = A.diagonal(dim1=-2, dim2=-1)
        empty = d <= 1e-12*d.amax(-1, keepdim=True).clamp(min=1e-30)
        A = A + torch.diag_embed(empty.to(A.dtype))
        s = torch.where(empty, torch.ones_like(d), d).clamp(min=1e-30).rsqrt()
        As = s[..., :, None]*A*s[..., None, :]
        us, L = spd_solve(As, r*s, self.ridge)
        Ainv = s[..., :, None]*torch.cholesky_inverse(L)*s[..., None, :] if inverse else None
        return us*s, Ainv

    def field_model(self, g, u, shape, own_only=False):
        """model field [B, T, C, H, W] of the coefficients u [B, T, C, U] (all columns + the affine terms; own_only: the target basis of
        every detection only) and the per-detection patch models [n, T, C, P, P] (target basis only)"""
        B, T, C, H, W = shape
        n, kd, P = g['n'], g['kd'], self.P
        up = u.permute(0, 3, 1, 2)                                                            # [B, U, T, C]
        a = up[g['b'][:, None], g['R']].permute(0, 2, 3, 1)                                  # [n, T, C, kd]
        Bj = g['Bj'].expand(n, T, C, kd, P*P)
        own = (a[..., :self.Kt, None]*Bj[..., :self.Kt, :]).sum(3).reshape(n, T, C, P, P)
        allp = (a[..., None]*Bj).sum(3).reshape(n, T, C, P, P)
        f = paint(shape, g['b'], g['ctr'], own if own_only else allp, u.device)
        if not own_only:
            f = f + torch.einsum('btcp,pq->btcq', u[..., g['Pi']], g['fp']).reshape(B, T, C, H, W)
        return f, own

    @torch.no_grad()
    def field_pass0(self, g, y, b0):
        mu = b0.clamp(min=self.eps)
        for _ in range(max(1, self.n_irls0)):
            Vf = 1/(mu.clamp(min=self.eps) + self.vread)
            A, r = self.field_system(g, Vf, Vf*(y - b0))
            u, _ = self.field_ls(A, r, inverse=False)
            model, own = self.field_model(g, u, y.shape)
            mu = b0 + model
        return mu, u, own

    def field_windows(self, g, Ainv, Vf, chunk=1024):
        """effective windows of the exported rows on each detection's own patch -> W [n, T, C, K, Q]"""
        B, T, C, H, W = Vf.shape
        n, P = g['n'], self.P; Q = P*P
        b, R, Rexp, Pi = g['b'], g['R'], g['Rexp'], g['Pi']
        Ap = Ainv.permute(0, 3, 4, 1, 2)                                                      # [B, U, U, T, C]
        p5 = lambda X: X.permute(0, 3, 4, 1, 2)
        h = p5(Ap[b[:, None, None], Rexp[:, :, None], R[:, None, :]]) @ g['Bj']               # [n, T, C, K, Q]
        h = h + p5(Ap[b[:, None, None], Rexp[:, :, None], Pi[None, None, :]]) @ g['pp'][:, None]
        pj, pi = g['pj'], g['pi']
        for k0 in range(0, len(pj), chunk):
            sl = slice(k0, k0 + chunk)
            hc = _pair_window(Ap, b[pj[sl]], Rexp[pj[sl]], R[pi[sl]], g['Bs'][sl])
            h = h.index_add(0, pj[sl], hc)
        Vp = gather_patches(Vf, b, g['ctr'], P)[0].reshape(n, T, C, Q)
        return h*Vp[:, :, :, None]

    def field_rows(self, g, M):
        """M [B, T, C, U, U] -> the (exported row x exported row) blocks of every detection [n, T, C, K, K]"""
        Mp = M.permute(0, 3, 4, 1, 2)
        return Mp[g['b'][:, None, None], g['Rexp'][:, :, None], g['Rexp'][:, None, :]].permute(0, 3, 4, 1, 2)

    def field_gram(self, g, Ainv, M):
        """the blocks of Ainv M Ainv of every detection's exported rows [n, T, C, K, K] in Gram form X^T X with X = chol(M)^T Ainv
        (positive semi-definite by construction: the plain product loses the small rows to cancellation when Ainv is large, e.g. for
        nearly coincident detections)"""
        d = M.diagonal(dim1=-2, dim2=-1)
        empty = d <= 1e-12*d.amax(-1, keepdim=True).clamp(min=1e-30)
        M = M + torch.diag_embed(empty.to(M.dtype))
        sc = torch.where(empty, torch.ones_like(d), d).clamp(min=1e-30).sqrt()
        Ms = M/(sc[..., :, None]*sc[..., None, :])
        I = torch.eye(M.shape[-1], device=M.device)
        Ls, info = torch.linalg.cholesky_ex(Ms + 1e-7*I)
        for eps in (1e-6, 1e-5, 1e-4, 1e-3):      # nearly coincident detections: M is numerically singular (jitter on those systems only)
            bad = (info > 0) | ~torch.isfinite(Ls).flatten(-2).all(-1)
            if not bool(bad.any()): break
            L2, i2 = torch.linalg.cholesky_ex(Ms + eps*I)
            Ls = torch.where(bad[..., None, None], L2, Ls); info = torch.where(bad, i2, info)
        X = Ls.transpose(-1, -2) @ (sc[..., :, None]*Ainv)                                    # [B, T, C, U, U]
        return self.field_rows(g, X.transpose(-1, -2) @ X)

    def field_response(self, o, X):
        """read-outs of an image X [B, T, C, H, W] through the FULL-field effective windows of every detection (not truncated to the
        patch) -> [n, T, C, K]: rows of Ainv (G^T V X)"""
        g = o['geo']
        _, r = self.field_system(g, o['Vf'], o['Vf']*X)
        u = (o['Ainv'] @ r[..., None])[..., 0]
        return u.permute(0, 3, 1, 2)[g['b'][:, None], g['Rexp']].permute(0, 2, 3, 1)

    def forward_field(self, frames, b0, det):
        """solve 'field': frames / b0 [B, T, C, H, W], det as forward() -> the solve dict of forward() (Y, W [n, T, C, K, P, P] on the
        patches, Wsum, S, L0, Lb, a_head, Bt, own, bgmap, m, eta, nbr (the overlapping detections, for the head's count feature), patches)
        + geo, Ainv, Vf (field-wide window parts), trunc_l2 [n, T, C, K] (with self.field_diag: the fraction of each window's L2 energy
        outside its patch)"""
        frames, b0 = frames.float(), b0.float()
        B = frames.shape[0]
        chunks = self.field_chunks(det['b'].long(), B)
        if len(chunks) == 1:
            return self._forward_field(frames, b0, det)
        # windows in chunks (memory: the dense systems are U^2 per window, frame and channel); the weight / background network
        # sees the whole batch, as without chunks
        dets, pre = [], []
        mu0f = torch.zeros_like(frames); ownf = torch.zeros_like(frames)
        for ch in chunks:
            chv = torch.as_tensor(ch, device=frames.device)
            remap = torch.full((B,), -1, dtype=torch.long, device=frames.device); remap[chv] = torch.arange(len(ch), device=frames.device)
            sel = torch.nonzero(remap[det['b'].long()] >= 0)[:, 0]
            dc = {k: (v[sel] if torch.is_tensor(v) and v.dim() and len(v) == len(det['b']) else v) for k, v in det.items()}
            dc['b'] = remap[det['b'].long()[sel]]
            fr_c = frames[chv]
            g = self.field_geometry(dc, len(ch), *frames.shape[-2:])
            m0, u0, own0 = self.field_pass0(g, fr_c, b0[chv])
            with torch.no_grad():
                mu0f[chv] = m0; ownf[chv] = paint(fr_c.shape, g['b'], g['ctr'], own0, frames.device)
            dets.append((chv, sel, dc)); pre.append(dict(g=g, u0=u0, own0=own0))
        mr, eta = self._field_maps_raw(frames, b0, ownf, mu0f)
        Vf_all, m, var_extra, ve_ratio = self._weights_from_raw(mr, frames, mu0f)
        outs = [self._forward_field(frames[chv], b0[chv], dc, dict(pr, mu0f=mu0f[chv], Vf=Vf_all[chv], m=m[chv], eta=eta[chv],
                                                                   var_extra=None if var_extra is None else var_extra[chv],
                                                                   ve_ratio=None if ve_ratio is None else ve_ratio[chv]))
                for (chv, sel, dc), pr in zip(dets, pre)]
        n = len(det['b']); order = torch.cat([sel for _, sel, _ in dets])
        inv = torch.empty_like(order); inv[order] = torch.arange(n, device=order.device)
        out = {}
        for k, v in outs[0].items():
            if k in ('m', 'eta', 'bgmap', 'var_extra', 've_ratio'):
                out[k] = torch.zeros(B, *v.shape[1:], device=v.device, dtype=v.dtype)
                for (chv, _, _), o in zip(dets, outs): out[k][chv] = o[k]
            elif k == 'patches':
                out[k] = {kk: torch.cat([o[k][kk] for o in outs])[inv] for kk in v}
            elif torch.is_tensor(v) and v.dim() and k not in ('Ainv', 'Vf'):
                out[k] = torch.cat([o[k] for o in outs])[inv]
            elif k in ('n_unknowns',):
                out[k] = max(o[k] for o in outs)
            elif k == 'n_pairs':
                out[k] = sum(o[k] for o in outs)
        out['chunks'] = [dict(windows=chv, geo=o['geo'], Ainv=o['Ainv'], Vf=o['Vf']) for (chv, _, _), o in zip(dets, outs)]
        return out

    def field_chunks(self, b, B):
        """windows grouped so that the dense systems of a group stay below field_mem_gb (about 12 U^2 floats per window, frame and
        channel incl. the solve's temporaries); one group when everything fits"""
        budget = float(getattr(self, 'field_mem_gb', 4.0))*1e9
        kd = self.Kt + (1 if self.export_flat else 0)
        cnt = torch.bincount(b, minlength=B).cpu().numpy() if len(b) else np.zeros(B, int)
        cost = 12*4*self.T*self.C*(cnt*kd + 3.0)**2
        if cost.sum() <= budget or B == 1:
            return [list(range(B))]
        out, cur, acc = [], [], 0.0
        for w in range(B):
            if cur and acc + cost[w] > budget:
                out.append(cur); cur, acc = [], 0.0
            cur.append(w); acc += cost[w]
        out.append(cur)
        return out

    def _forward_field(self, frames, b0, det, pre=None):
        B, T, C, H, W = frames.shape
        P = self.P; Q = P*P
        if pre is None:
            g = self.field_geometry(det, B, H, W)
            mu0f, u0, own0 = self.field_pass0(g, frames, b0)
            with torch.no_grad():
                ownf = paint(frames.shape, g['b'], g['ctr'], own0, frames.device)
            mr, eta = self._field_maps_raw(frames, b0, ownf, mu0f)
            Vf, m, var_extra, ve_ratio = self._weights_from_raw(mr, frames, mu0f)
        else:
            g, mu0f, u0, own0, m, eta = pre['g'], pre['mu0f'], pre['u0'], pre['own0'], pre['m'], pre['eta']
            Vf, var_extra, ve_ratio = pre['Vf'], pre['var_extra'], pre['ve_ratio']
        n = g['n']
        bt = b0 + eta*(b0.clamp(min=0) + 1).sqrt()
        A, r = self.field_system(g, Vf, Vf*(frames - bt))
        u, Ainv = self.field_ls(A, r)
        up = u.permute(0, 3, 1, 2)
        Y = up[g['b'][:, None], g['Rexp']].permute(0, 2, 3, 1)                              # [n, T, C, K]
        Weff = self.field_windows(g, Ainv, Vf)
        with torch.no_grad():
            model1, own = self.field_model(g, u.detach(), frames.shape)
            mu1f = bt.detach() + model1
            Vd = Vf.detach()
            Ad = Ainv.detach()
            Vf_var = mu1f.clamp(min=self.eps) + self.vread + (var_extra.detach() if var_extra is not None else 0.0)
            S = self.field_gram(g, Ad, self.field_system(g, Vd*Vd*Vf_var))
            S = S + 1e-6*torch.diag_embed(S.diagonal(dim1=-2, dim2=-1))
            L0 = chol_robust(S)          # near-coincident detections (nearly collinear columns): round-off can make S indefinite
            trunc = None
            if getattr(self, 'field_diag', False):
                E = self.field_gram(g, Ad, self.field_system(g, Vd*Vd)).diagonal(dim1=-2, dim2=-1)
                trunc = (1 - Weff.detach().pow(2).sum(-1)/E.clamp(min=1e-30)).clamp(min=0)
            yq, valid = gather_patches(frames, g['b'], g['ctr'], P)
            mu1 = gather_patches(mu1f, g['b'], g['ctr'], P)[0].reshape(n, T, C, Q)
            btp = gather_patches(bt.detach(), g['b'], g['ctr'], P)[0].reshape(n, T, C, Q)
            Vp = gather_patches(Vd, g['b'], g['ctr'], P)[0].reshape(n, T, C, Q)
            cnt = torch.bincount(g['pj'], minlength=n) if len(g['pj']) else torch.zeros(n, dtype=torch.long, device=frames.device)
            nbr = torch.where(torch.arange(self.M, device=frames.device)[None] < cnt[:, None].clamp(max=self.M), 0, -1) if self.M else \
                torch.full((n, 0), -1, dtype=torch.long, device=frames.device)
            ownq = own.reshape(n, T, C, Q)
        Wx, Wsx = Weff.reshape(n, T, C, self.K, P, P), Weff.sum(-1)
        if self.nw == 1 and g['Bt'].shape[1] == 1:
            Wx, Wsx = Wx[:, 0], Wsx[:, 0]
        ve_p = gather_patches(var_extra.detach(), g['b'], g['ctr'], P)[0].reshape(n, T, C, Q) if var_extra is not None else 0.0
        V = mu1.clamp(min=self.eps) + self.vread + ve_p
        a_head = self.cov_head(det, nbr, yq.reshape(n, T, C, Q), mu1, V, ownq, g['Bt'], S) if n else \
            torch.zeros(0, T + C*self.K, device=frames.device)
        out = dict(Y=Y, W=Wx, Wsum=Wsx, S=S, L0=L0, Lb=self.chol_learned(S, a_head), a_head=a_head, Bt=g['Bt'], own=ownq, mu1=mu1, bt=btp, Wp=Vp,
                   m=m, eta=eta, bgmap=bt, nbr=nbr, Y0=u0.permute(0, 3, 1, 2)[g['b'][:, None], g['R'][:, :1]].permute(0, 2, 3, 1),
                   patches=dict(y=yq, valid=valid), geo=g, Ainv=Ainv, Vf=Vf, n_unknowns=g['U'], n_pairs=len(g['pj']))
        if var_extra is not None:
            out['var_extra'] = var_extra[:, :self.nw]
            out['ve_ratio'] = ve_ratio
        if trunc is not None:
            out['trunc_l2'] = trunc
        return out


# ------------------------------------------------------------------------------------------------ loss
def project(W, img):
    """read-outs of images img [n, T, C, P, P] through windows W [n, T, C, K, P, P] (per frame) or [n, C, K, P, P] (shared)"""
    if W.dim() == 5:
        return torch.einsum('nckuv,ntcuv->ntck', W, img)
    return torch.einsum('ntckuv,ntcuv->ntck', W, img)


def block_nll(r, L):
    """sum over the (t, c) blocks of the Gaussian NLL of r [n, T, C, K] under the Cholesky factors L [n, T, C, K, K] -> [n]"""
    z = torch.linalg.solve_triangular(L, r[..., None], upper=False)[..., 0]
    return (0.5*z.pow(2).sum(-1) + L.diagonal(dim1=-2, dim2=-1).abs().clamp(min=1e-9).log().sum(-1)).sum((1, 2)), z


def fraction_slope(fe, ft, red=None):
    """OLS slope of fe on ft; red (ddp.Reducer, data-parallel training): over the entries of all ranks from the global sums n, sum fe,
    sum ft, sum fe ft, sum ft^2 (float64)"""
    if red is not None:
        fe, ft = fe.double(), ft.double()
        n = max(red.count(fe.numel()), 1.)
        sx, sy, sxy, syy = red.sum(fe), red.sum(ft), red.sum(fe*ft), red.sum(ft*ft)
        return ((sxy - sx*sy/n)/(syy - sy*sy/n).clamp(min=1e-12)).float()
    ftc = ft - ft.mean()
    return ((fe - fe.mean())*ftc).sum()/(ftc*ftc).sum().clamp(min=1e-12)


def slope_terms(nh, ns, bins, slope_min=20, chan='fraction', red=None):
    """binned slopes of the SIM-frame fractions and of the interference-channel fractions; nh / ns [n, T, C] estimated / true
    per-(frame, channel) photons of the target-basis model -> (mean of (slope - 1)^2 over bins and families or None, parts).
    chan: 'fraction' = n_tc / sum_c n_tc (estimated denominators: a ratio of noisy sums, unstable when sum_c n_tc is poorly determined,
    e.g. the field-wide solve on close pairs at step 0); 'linear' = (n_tc - mean_c n_tc) / sum_c n*_tc (true denominators: linear in
    the estimate, so read-out noise does not bias the slope; the same contrast-compression measure).
    red (ddp.Reducer): bin counts and slopes over the emitters of all ranks (the single-process value of the global batch)."""
    if chan not in ('fraction', 'linear'):
        raise ValueError(f"slope chan {chan!r}: 'fraction' or 'linear'")
    parts, terms = {}, []
    Ntot = ns.sum((1, 2))
    e = list(bins) + [float('inf')]
    for lo, hi in zip(e[:-1], e[1:]):
        k = (Ntot >= lo) & (Ntot < hi) & (nh.sum((1, 2)) > 0.1*Ntot)
        if (int(k.sum()) if red is None else red.count(int(k.sum()))) < slope_min: continue
        fe = nh[k].sum(2)/nh[k].sum((1, 2))[:, None]; ft = ns[k].sum(2)/ns[k].sum((1, 2))[:, None]
        s1 = fraction_slope(fe.ravel(), ft.ravel(), red)
        if chan == 'fraction':
            ce = nh[k]/nh[k].sum(2, keepdim=True).clamp(min=1e-3); ct = ns[k]/ns[k].sum(2, keepdim=True).clamp(min=1e-3)
        else:
            den = ns[k].sum(2, keepdim=True).clamp(min=1e-3)
            ce = (nh[k] - nh[k].mean(2, keepdim=True))/den; ct = (ns[k] - ns[k].mean(2, keepdim=True))/den
        ok = (ns[k].sum(2) > 0.05*Ntot[k][:, None])[..., None].expand_as(ct)
        s2 = fraction_slope(ce[ok], ct[ok], red)
        terms += [(s1 - 1)**2, (s2 - 1)**2]
        parts[f'slope_frame_{lo:g}'] = float(s1.detach()); parts[f'slope_chan_{lo:g}'] = float(s2.detach())
    return (sum(terms)/len(terms) if terms else None), parts


def target_photons(Yc, Bt):
    """per-(frame, channel) photons of the target-basis model: sum_q sum_k Y_k B_k (Yc [n, T, C, >= Kt], Bt [n, Tg, C, Kt, P, P])"""
    s = Bt.sum((-1, -2))                                                                  # [n, Tg, C, Kt]
    return (Yc[..., :Bt.shape[3]]*s).sum(-1)


def fourpi_jsolve_loss(o, ie, mu_star, bg_true=None, w_bg=0.1, w_solve=1.0, w_slope=10.0, slope_bins=(150, 400, 700, 1000, 1500, 2500, 4000),
                       learn_bg=True, slope_chan='fraction', w_ve=0.0, red=None):
    """o = JointFourPi.forward output, ie [m] matched target indices, mu_star [m, T, C, P, P] their true own images -> loss, parts.
    red (simcode.v1net.ddp.Reducer, data-parallel training; default None = unchanged): every mean over emitters / background pixels and
    the slope terms from global sums over the ranks (loss value = the single-process loss of the global batch; the local gradients sum
    to its gradient)."""
    mean = (lambda x: x.mean()) if red is None else red.mean
    n, T, C, K = o['Y'][ie].shape
    Ys = project(o['W'][ie], mu_star)
    r = o['Y'][ie] - Ys
    nobs = T*C*K
    nll, z = block_nll(r, o['Lb'][ie])
    loss = mean(nll)/nobs
    parts = dict(nll=float(loss.detach()), zsd=float(z.detach().std()))
    if w_solve > 0:
        ns_, _ = block_nll(r, o['L0'][ie].detach())
        ls_ = mean(ns_)/nobs
        loss = loss + w_solve*ls_; parts['solve'] = float(ls_.detach())
    if bg_true is not None and w_bg > 0 and learn_bg:
        lb = mean(((o['bgmap'] - bg_true)**2)/(bg_true + 1.))
        loss = loss + w_bg*lb; parts['bg'] = float(lb.detach())
    if w_slope > 0:
        nh = target_photons(o['Y'][ie], o['Bt'][ie]); ns = target_photons(Ys, o['Bt'][ie])
        st, sp = slope_terms(nh, ns.detach(), slope_bins, chan=slope_chan, red=red)
        parts.update(sp)
        if st is not None:
            loss = loss + w_slope*st
    if w_ve > 0 and 've_ratio' in o:
        l_ve = mean(torch.log1p(o['ve_ratio']))
        loss = loss + w_ve*l_ve; parts['ve'] = float(l_ve.detach())
    return loss, parts


@torch.no_grad()
def collapse_monitors(o, det, ie, b0, logw_clamp, ring=(4.0, 6.0)):
    """validation monitors of the two collapse routes of the widefield final runs (m25_collapse / gmmcov RESULT.md), on the matched
    detections ie: (1) the learned bg correction forming emitter-shaped bumps: q = b~ - b0 (photons / px, mean over frames and
    channels) at the detection's patch-centre pixel vs the mean over the ring 4-6 px around it -> q_core / q_ring medians and the share
    with q_core - q_ring > 1 photon / px; (2) the log-weights drifting into the hard clamp: median of m over all pixels and the share of
    pixels with |m| >= 0.999 logw_clamp (1 = frozen plain Poisson weights). The low-signal share (sum Y0 < 0.3 sum Y0*) is the
    trainer's."""
    res = {}
    m = o['m']
    res['logw_median'] = float(m.median())
    res['logw_at_bound'] = float((m.abs() >= 0.999*logw_clamp).float().mean())
    if 've_ratio' in o:
        ve = o['ve_ratio'].float()
        res['ve_median'] = float(ve.median())
        res['ve_p95'] = float(ve.quantile(0.95))
        res['ve_at_bound'] = float((ve >= 19.9).float().mean())
    if len(ie):
        P = 15
        q = (o['bgmap'] - b0).float()
        qp, _ = gather_patches(q, det['b'][ie].long(), det['ctr'][ie], P)                  # [m, T, C, P, P]
        qp = qp.mean((1, 2))
        h = P//2
        yy, xx = torch.meshgrid(torch.arange(P, device=q.device) - h, torch.arange(P, device=q.device) - h, indexing='ij')
        rr = (xx**2 + yy**2).float().sqrt()
        rm = (rr >= ring[0]) & (rr <= ring[1])
        core, rng = qp[:, h, h], qp[:, rm].mean(1)
        res.update(q_core=float(core.median()), q_ring=float(rng.median()), q_bump_share=float(((core - rng) > 1.0).float().mean()))
    return res


# ------------------------------------------------------------------------------------------------ pipeline: re-solve from stored patches
def neighbour_record(det, nbr):
    """per detection the geometry of its neighbours (for a later re-solve without the other detections): nb_dxy [n, M, 2], nb_z [n, M],
    nb_doff [n, M, C, 2], nb_shift [n, M, C, 2] (integer centre difference), nb_have [n, M] (bool)"""
    ii = nbr.clamp(min=0); have = nbr >= 0
    return dict(nb_dxy=det['dxy'][ii], nb_z=det['z'][ii], nb_doff=det['doff'][ii], nb_shift=(det['ctr'][ii] - det['ctr'][:, None]).to(torch.int16),
                nb_have=have)


def stored_det(J, dxy, z, doff, rec):
    """the det dict / nbr of JointFourPi.solve_core for a subset of stored detections: centres relative (ctr 0, nb_ctr = shift), the
    neighbours' templates evaluated from their stored geometry"""
    n, M = rec['nb_have'].shape
    C = doff.shape[1]
    det = dict(dxy=dxy, z=z, doff=doff, ctr=torch.zeros(n, C, 2, dtype=torch.long, device=z.device))
    nbr = torch.where(rec['nb_have'], torch.zeros_like(rec['nb_have'], dtype=torch.long), torch.full_like(rec['nb_have'], -1, dtype=torch.long))
    if M:
        Tn = J.templates(rec['nb_dxy'].reshape(n*M, 2), rec['nb_z'].reshape(n*M), rec['nb_doff'].reshape(n*M, C, 2), J.nb_basis)
        det['nb_tmpl'] = Tn.reshape(n, M, *Tn.shape[1:])
        det['nb_ctr'] = rec['nb_shift'].long()
    return det, nbr
