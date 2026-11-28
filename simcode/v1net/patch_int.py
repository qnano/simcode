"""PatchIntNet ('pint', network B): per-detection intensity read-out on patches of the frozen V1Net base (network A).

Alternative to the dense intensity U-Net of V1NetI (stage 2). A = the trained 6-frame V1Net (stage 'base'; p, x, y, z, bg, N per pixel)
stays frozen in eval mode; B works on A's detections (offset-aware merging, decode_rules 'merge' = the pipeline default rule).

Per detection (patch PP x PP = 21 x 21, centred on round(x_A), round(y_A)), inputs of B:
  * the 6 raw frames normalised as A's input ((y - input_offset) * input_scale),
  * A's 11 output-head channels after A's own activations (sigmoid / tanh / clip) but without the physical output scaling and without
    the global coordinates (unit range: the pre-activation values reach |x| ~ 1e4) -> 'head' channels, standardised per channel,
  * A's combiner output (the 256-channel feature map that feeds A's head), standardised and reduced by a learned 1 x 1 conv to n_proj
    channels on the full map before cropping (= that 1 x 1 layer on the patch; avoids gathering 256 x 21 x 21 per detection),
  * the PSF template g (channel g / max g), the pixel offsets to A's position (2 coordinate maps), the valid-pixel mask (inside the FOV);
  * pass 2 (illum=True, not trained yet): 2T illumination patch channels through the zero-initialised conv cin_il.
Per-channel standardisation constants of the A channels: buffers set once from the first training batch (set_input_stats).

PSF template (PSFTemplate, config 'psf_template': 'mean' | 'per_angle' = one template per frame, the PSF of its pattern angle; the read-out
takes [n, P, P] or [n, T, P, P] and enforces w_t . g_t = 1 per frame): the calibration spline (simcode.psf.calib_psf, the training scenes' PSF, mean over the pattern angles) on the
simulator's 41 x 41 render support at A's sub-pixel offset and height (z clamped to the render range), divided by its sum on that support
(= the 'detected' photon labels of sim6: N_i = model photons x psf_sum), cropped to the patch. An isolated emitter of N_t detected photons
puts N_t g into the patch (up to the simulator's PSF-bank variations, which the learned corrections absorb).

Read-out (as simcode.emitter.model.EmitterNet; g masked to the valid pixels):
  w0 = g / sum g^2,  w = w0 exp(m) / (w0 exp(m) . g)  (so w . g = 1),  w_t = w + D_t with the g-component of D_t projected out (w_t . g = 1),
  bg_t = bg0_t + q_bg,t sqrt(|bg0_t| + 1), a per-frame background: A has only the window-sum bg, so the start is bg0_t = bg_A f_t with
  f_t = the per-frame share of the window's FOV median levels (frame_fractions; captures per-angle / per-frame background changes), the
  learned per-frame correction q_bg,t (from the patch: frames, A's channels) on top. (A bg_frames = T base: its per-frame bg maps, below.)
  I_t = sum_q w_t,q (y_t,q - bg_t) + c dI_t,   full 6 x 6 covariance L L^T (Cholesky, scale c as EmitterNet).
Loss (pint_loss): nll_full / 6 + 0.1 x the bg term of the emitter trainer ((bg_t - bg_true,t)^2 / (bg_true,t + 1)).

B v2 options (2026-11-26, both off by default; an old checkpoint builds and runs exactly as before):
  joint=True       the joint covariance of A's position error and the per-frame intensities, as EmitterNet (simcode.emitter.model):
                   an extra zero-initialised linear output (out_j) gives the coupling block C [n, T, 2] (scale c as L), A's log sx, sy and p
                   are extra scalar inputs. Joint Gaussian of (x, y, I_1..I_T) around (prior position, I):
                   L_J = [[diag(sx, sy), 0], [C, L]], i.e. I_true = I + C z_p + L e, z_p = (xy_true - xy_prior) / (sx, sy) per axis;
                   L = the Cholesky of the intensity covariance GIVEN the position error (the solve's Sig), the marginal one is
                   L L^T + C C^T (output 'sig' = its marginal sds). Loss: the joint NLL (pint_loss with pos=...).
                   The prior is A's position and A's RAW sigmas (sxy), or with
  pos_refine=True  a bounded position refinement as the old prior: xy_prior = xy_A + dxy_max tanh(.), log s = log s_A + ls_max tanh(.)
                   (zero init: exactly A's prior); its 2-D Gaussian NLL is part of the joint loss.

Per-frame background of a bg_frames = T base (2026-11-26; PatchIntNet(bg_frames=T), default 1 = the window-bg path above, unchanged):
A's T per-frame background maps bg_t (joint_learned.a_bg_frames; photoelectrons / px / frame) are (a) T extra patch channels,
standardised per channel like the head channels (buffers bgt_mu / bgt_sd, set_input_stats), and (b) the background start
bg0_t = the PSF-weighted mean of A's bg_t map over the patch, sum_q g_t,q bg_t,q / sum_q g_t,q (g = the valid-masked template; the
weighting of the read-out, less noisy than the centre pixel and equal to it on a locally flat map), instead of bg_A f_t; the learned
per-frame correction q_bg,t stays on top. maps(..., bgt=[B, T, H, W]) is then required.

Neighbour locations (2026-11-26; PatchIntNet(nb_map=True), default off): 3 extra patch channels marking the OTHER detections of the
window at their sub-pixel positions, a bilinear splat (4 pixels, weights summing to 1, pixel centres = integers) of every detection of
the window's merged detection list (the pipeline's rows, p >= V1_CAND_PMIN; training: A's rows at the same p_min) carrying
(a) its p, (b) log1p(N) / NB_LOGN (N = A's window photons), (c) z / NB_Z, the detection itself excluded (its own splat subtracted
from its patch: nb_inputs). Not a PSF image: the network sees where the neighbours are and how bright, not a rendered model.

Shared per-frame features (2026-11-26; PatchIntNet(shared_proj=k), default 0 = off): A's shared per-frame U-Net output (n_shared = 48
channels per frame, a_maps(..., shared=True)), standardised per channel (buffers sh_mu / sh_sd, the same constants for every frame) and
reduced by ONE 1 x 1 conv (n_shared -> k) shared across the frames, on the full map before cropping -> T x k frame-resolved channels
(frame t's features at frame t's pixels), placed after the combiner projections. maps(..., sh=[B, T, n_shared, H, W]) is then required.
(The combiner projection width is the existing n_proj, default 16.)

Fixed per-frame background (2026-11-26; PatchIntNet(learn_bg=False), default True = the learned correction above): bg_t = bg0_t, the
background start itself (for a bg_frames = T base the PSF-weighted patch mean of A's per-frame bg maps), no learned correction q_bg,t
(its output columns stay in the layer, unused); the trainer then leaves the bg loss term out (w_bg -> 0, the bg error is still logged).

Correlated lateral prior (2026-11-26; PatchIntNet(prior_cov=True), joint nets only, default False): for a full-covariance base (V1Net
cov='full_xyz') the prior of the joint Gaussian is A's correlated xy prior: z_p = L_xy^-1 (xy_true - xy_A), L_xy = the Cholesky of the
xy block of A's RAW 3 x 3 position covariance (= the leading 2 x 2 block of the 3 x 3 Cholesky; z is marginalised into L), prior NLL
0.5 |z_p|^2 + log det L_xy; A's xy correlation rho_xy is an extra scalar input (after log sx, sy, p; sx, sy = A's marginal sds).
gather(..., lxy=[n, 2, 2]) is then required. Not with pos_refine (its refined prior is per-axis). The solve consumes C in units of the
rows' (calibrated) prior: C_rows = C L_xy^-1 L_xy,rows (processing/v1net_alt_front.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, extract_patches, norm_photons

PP = 21          # patch size (px)
NB_CH, NB_LOGN, NB_Z = 3, 10., 0.7   # neighbour channels: p, log1p(N) / NB_LOGN, z / NB_Z
RENDER = 41      # the simulator's PSF render support (sim6 'detected' labels: psf_sum on 41 x 41)
T = 6


# ------------------------------------------------------------------------------------------------ A's maps
@torch.no_grad()
def a_maps(A, frames, shared=False):
    """frozen V1Net A on frames [B, 6, H, W] -> (out [B, 1, 11, H, W] = A(frames) exactly, head [B, 11, H, W] (activated, unit scale),
    feat [B, 256, H, W] (combiner output = the input of A's head)) [, shared: A's shared per-frame U-Net output [B, 6, C, H, W]].
    A must be in eval mode."""
    b, f, h, w = frames.shape
    x = A.prepare_input(frames).reshape(b*f, 1, h, w)
    shf = A.unet_shared(x)
    feat = A.unet_combiner(shf.reshape(b, -1, h, w))
    raw = A.head(feat)
    act = A.apply_output_scaling(raw)                       # activations x output_scale
    out = A.to_global_coords(act)
    nh = 1 + 2*A.gmm_params                                 # the 11 p / mu / sigma channels (a bg_frames > 1 A: bg mu = window sum, sigma 0)
    head = (act[:, :, :nh]/A.output_scale[None, None, :nh, None, None])[:, 0]
    if shared:
        return out, head, feat, shf.reshape(b, f, -1, h, w)
    return out, head, feat


def a_rows(out, p_min=0.3, rule=None, model=None):
    """A's detections (simcode.v1net.infer.window_rows: the pipeline's default rule) -> dict b, x, y, z, bg (window sum), N, p, sx, sy, sz."""
    from .infer import window_rows
    return window_rows(out.detach().float(), p_min=p_min, rule=rule, model=model)


def calibrated_rows(out, model, p_min, calibration):
    if calibration is None:
        return a_rows(out, p_min, model=model)
    from simcode.processing.v1net_front import V1_CAND_PMIN
    from .sigma_scale import apply
    rows = apply(calibration, a_rows(out, min(p_min, V1_CAND_PMIN), model=model))
    keep = rows['p'] >= p_min
    return {k: v[keep] if v is not None else None for k, v in rows.items()}


def match_rows(r, lab, dxy=1., dz=0.5):
    """Hungarian match of detection rows r (a_rows) to the labels (Sim6.labels) per scene, sqrt((d_xy / 1 px)^2 + (d_z / 0.5 um)^2) <= 1,
    exactly the rule of tb.match -> (ie, ig) index arrays (numpy) into the rows / labels."""
    from .tb import match_positions
    xyz = torch.stack([r[k] for k in 'xyz'], 1).detach().float().cpu().numpy()
    return match_positions(xyz, r['b'].cpu().numpy(), lab, dxy, dz)


def patch_centres(x, y, H, W):
    """patch centre pixel (round of A's position, clamped into the image) and the offset of A's position from it."""
    cx = torch.round(x).long().clamp(0, W - 1); cy = torch.round(y).long().clamp(0, H - 1)
    return cx, cy, torch.stack([x - cx.float(), y - cy.float()], 1)


# ------------------------------------------------------------------------------------------------ per-frame background start
def frame_fractions(frames):
    """per-frame share of the window background f [B, T] (sums to 1 over the T frames): the median of each raw frame (photons) over the
    whole FOV / tile, / its sum over the window's frames. The median (not a low percentile: at ~1 photon / px the quantiles of the
    discrete Poisson + read-noise distribution are not proportional to the level) follows the true per-frame share with slope 1.0 on
    the training scenes. Non-positive levels -> the uniform 1 / T."""
    lv = frames.float().flatten(2).median(2).values.clamp(min=1e-3)
    return lv/lv.sum(1, keepdim=True)


# ------------------------------------------------------------------------------------------------ neighbour locations
def nb_values(p, N, z):
    """the NB_CH splat values of detections [n, NB_CH]: p, log1p(N) / NB_LOGN, z / NB_Z."""
    return torch.stack([p.float(), torch.log1p(N.float().clamp(min=0))/NB_LOGN, z.float()/NB_Z], 1)


def _bilinear(x, y):
    """the 4 bilinear corners (integer pixel coords, pixel centres = integers) and weights of positions x, y [n] -> ix, iy, w [n, 4]."""
    x0, y0 = torch.floor(x.float()), torch.floor(y.float())
    fx, fy = x.float() - x0, y.float() - y0
    ix = torch.stack([x0, x0 + 1, x0, x0 + 1], 1).long(); iy = torch.stack([y0, y0, y0 + 1, y0 + 1], 1).long()
    w = torch.stack([(1 - fx)*(1 - fy), fx*(1 - fy), (1 - fx)*fy, fx*fy], 1)
    return ix, iy, w


def neighbour_maps(b, x, y, v, Bn, H, W):
    """bilinear splat of detections (window b, position x, y, values v [n, C]) -> [Bn, C, H, W]; corners outside the image dropped."""
    C = v.shape[1]
    M = torch.zeros(Bn, C, H*W, device=v.device, dtype=torch.float32)
    if len(b):
        ix, iy, w = _bilinear(x, y)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        idx = (iy.clamp(0, H - 1)*W + ix.clamp(0, W - 1))                                  # [n, 4]
        val = (w*ok)[:, None, :]*v.float()[:, :, None]                                     # [n, C, 4]
        flat = (b.long()[:, None]*H*W + idx).reshape(-1)                                     # [n * 4]
        M = M.permute(1, 0, 2).reshape(C, -1)
        M.index_add_(1, flat, val.permute(1, 0, 2).reshape(C, -1))
        M = M.reshape(C, Bn, H*W).permute(1, 0, 2)
    return M.reshape(Bn, C, H, W).contiguous()


def own_splat(x, y, v, cx, cy, H, W, P=PP):
    """the splat of each detection's own entry (x, y, v [n, C]) in its patch (centre cx, cy) -> [n, C, P, P] (the same corners and
    weights as neighbour_maps, corners outside the image dropped)."""
    n, C = v.shape
    out = torch.zeros(n, C, P*P, device=v.device, dtype=torch.float32)
    if n:
        ix, iy, w = _bilinear(x, y)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        px, py = ix - cx[:, None] + P//2, iy - cy[:, None] + P//2
        ok = ok & (px >= 0) & (px < P) & (py >= 0) & (py < P)
        idx = (py.clamp(0, P - 1)*P + px.clamp(0, P - 1))
        val = (w*ok)[:, None, :]*v.float()[:, :, None]
        out.scatter_add_(2, idx[:, None, :].expand(n, C, 4), val)
    return out.reshape(n, C, P, P)


def match_self(rows, nb, tol=1e-4):
    """index of each row (b, x, y) in the neighbour list nb (same window, |dx|, |dy| < tol px), -1 where none."""
    n = len(rows['b'])
    j = torch.full((n,), -1, dtype=torch.long, device=rows['x'].device)
    if n == 0 or len(nb['b']) == 0:
        return j
    for bb in torch.unique(rows['b']).tolist():
        i = torch.nonzero(rows['b'] == bb)[:, 0]; k = torch.nonzero(nb['b'] == bb)[:, 0]
        if len(k) == 0:
            continue
        dd = torch.maximum((rows['x'][i, None].float() - nb['x'][None, k].float()).abs(), (rows['y'][i, None].float() - nb['y'][None, k].float()).abs())
        m, a = dd.min(1)
        j[i[m < tol]] = k[a[m < tol]]
    return j


def nb_inputs(nb, rows, Bn, H, W, self_idx=None):
    """neighbour inputs of a nb_map net: nb = the window's merged detection list (dict b, x, y, z, p, N), rows = the detections B reads
    out (dict b, x, y); self_idx [n] = each row's index in nb (None: match_self) -> (nbm [Bn, NB_CH, H, W], nb_own for gather)."""
    v = nb_values(nb['p'], nb['N'], nb['z'])
    nbm = neighbour_maps(nb['b'], nb['x'], nb['y'], v, Bn, H, W)
    j = match_self(rows, nb) if self_idx is None else self_idx
    has = (j >= 0).float()[:, None]; jj = j.clamp(min=0)
    if len(v) == 0:
        return nbm, (rows['x'], rows['y'], torch.zeros(len(j), NB_CH, device=nbm.device))
    return nbm, (nb['x'][jj], nb['y'][jj], v[jj]*has)


# ------------------------------------------------------------------------------------------------ PSF template
class PSFTemplate:
    """PSF templates in detected-photon units (module doc): calib_psf(calib, 41) at (offset, z), / its 41 x 41 sum, central P x P crop.
    mode 'mean' (default): the mean over the pattern angles, one template per detection -> [n, P, P] (broadcast over the frames by the
    network). mode 'per_angle': one template per frame, the PSF of the frame's pattern angle (angle [n, T] = pattern step // 3, as the
    simulator's per-angle PSFs) -> [n, T, P, P]; a calibration without per-angle terms gives identical per-frame templates."""
    def __init__(self, calib, P=PP, R=RENDER, z_range=(0., 0.7), device='cuda', mode='mean'):
        from simcode import psf as spsf
        if mode not in ('mean', 'per_angle'):
            raise ValueError(f"psf_template {mode!r}: 'mean' or 'per_angle'")
        self.mode, self.P, self.R, self.zr = mode, P, R, z_range
        self.psf = spsf.calib_psf(calib, R, device=device, z_range=z_range)
        self.psf_angle = ([spsf.calib_psf(calib, R, angle=a, device=device, z_range=z_range) for a in (0, 1)] if mode == 'per_angle' else None)

    def render(self, psf, pos, chunk=4096):
        g = torch.cat([psf.render(pos[i:i + chunk]).float() for i in range(0, len(pos), chunk)])
        g = g/g.sum((1, 2), keepdim=True).clamp(min=1e-12)
        c, h = self.R//2, self.P//2
        return g[:, c - h:c + h + 1, c - h:c + h + 1].contiguous()

    def render_grad(self, psf, pos, chunk=4096):
        """Analytic PSF and (dx, dy, dz) derivatives in detected-photon units (quotient rule on the R x R sum), cropped to P x P."""
        vs, gxs, gys, gzs = [], [], [], []
        for i in range(0, len(pos), chunk):
            v, gx, gy, gz = psf.render(pos[i:i + chunk], grad=True)
            v, gx, gy, gz = v.float(), gx.float(), gy.float(), gz.float()
            sv = v.sum((1, 2), keepdim=True).clamp(min=1e-12)
            vn = v / sv
            # Quotient rule: d(v/S)/dk = (dv/dk - (v/S) * dS/dk) / S
            gxn = (gx - vn * gx.sum((1, 2), keepdim=True)) / sv
            gyn = (gy - vn * gy.sum((1, 2), keepdim=True)) / sv
            gzn = (gz - vn * gz.sum((1, 2), keepdim=True)) / sv
            c, h = self.R//2, self.P//2
            sl = slice(c - h, c + h + 1)
            vs.append(vn[:, sl, sl]); gxs.append(gxn[:, sl, sl]); gys.append(gyn[:, sl, sl]); gzs.append(gzn[:, sl, sl])
        return (torch.cat(vs).contiguous(), torch.cat(gxs).contiguous(),
                torch.cat(gys).contiguous(), torch.cat(gzs).contiguous())

    @torch.no_grad()
    def call_with_grad(self, off, z, angle=None):
        """-> (g, gx, gy, gz), each [n, P, P] (mean) or [n, T, P, P] (per_angle)."""
        pos = torch.cat([off.float(), z.float().clamp(*self.zr)[:, None]], 1)
        if self.mode == 'mean':
            if len(pos) == 0:
                z0 = torch.zeros(0, self.P, self.P, device=pos.device)
                return z0, z0, z0, z0
            return self.render_grad(self.psf, pos)
        if angle is None:
            raise ValueError("psf_template 'per_angle' needs the pattern angle of every frame (angle [n, T])")
        if len(pos) == 0:
            z0 = torch.zeros(0, angle.shape[1], self.P, self.P, device=pos.device)
            return z0, z0, z0, z0
        outs = [self.render_grad(pf, pos) for pf in self.psf_angle]
        idx = torch.arange(len(pos), device=pos.device)[:, None]
        ang = angle.long().clamp(0, 1)
        return tuple(torch.stack([outs[0][k], outs[1][k]], 1)[idx, ang] for k in range(4))

    @torch.no_grad()
    def __call__(self, off, z, angle=None):
        pos = torch.cat([off.float(), z.float().clamp(*self.zr)[:, None]], 1)
        if self.mode == 'mean':
            if len(pos) == 0:
                return torch.zeros(0, self.P, self.P, device=pos.device)
            return self.render(self.psf, pos)
        if angle is None:
            raise ValueError("psf_template 'per_angle' needs the pattern angle of every frame (angle [n, T])")
        if len(pos) == 0:
            return torch.zeros(0, angle.shape[1], self.P, self.P, device=pos.device)
        ga = torch.stack([self.render(p, pos) for p in self.psf_angle], 1)            # [n, 2, P, P]
        return ga[torch.arange(len(pos), device=pos.device)[:, None], angle.long().clamp(0, 1)]        # [n, T, P, P]


# ------------------------------------------------------------------------------------------------ network
class PatchIntNet(nn.Module):
    """Network B (module doc). forward(batch) with batch = PatchIntNet.gather(...) output."""
    NHEAD = 11

    def __init__(self, T=T, P=PP, ch=64, nblk=4, n_proj=16, n_feat=256, hidden=192, bf16=True, illum=False,
                 input_scale=0.01, input_offset=3., joint=False, pos_refine=False, dxy_max=0.5, ls_max=1.0, bg_frames=1, nb_map=False,
                 shared_proj=0, n_shared=48, learn_bg=True, prior_cov=False):
        super().__init__()
        if pos_refine and not joint:
            raise ValueError('PatchIntNet: pos_refine needs joint=True (the refined prior is the mean of the joint Gaussian)')
        if prior_cov and (not joint or pos_refine):
            raise ValueError('PatchIntNet: prior_cov needs joint=True and pos_refine=False (the refined prior is per-axis)')
        self.learn_bg, self.prior_cov = bool(learn_bg), bool(prior_cov)
        self.T, self.P, self.ch, self.bf16, self.illum = T, P, ch, bf16, bool(illum)
        self.joint, self.pos_refine, self.dxy_max, self.ls_max = bool(joint), bool(pos_refine), float(dxy_max), float(ls_max)
        self.input_scale, self.input_offset = input_scale, input_offset
        self.bg_frames = int(bg_frames)
        if self.bg_frames not in (1, T):
            raise ValueError(f'PatchIntNet: bg_frames {bg_frames}: 1 (window bg of A) or T = {T} (A\'s per-frame bg maps)')
        self.nbg = T if self.bg_frames > 1 else 0                    # A's per-frame bg channels (standardised) in the patch
        self.nb_map = bool(nb_map); self.nnb = NB_CH if self.nb_map else 0      # neighbour-location channels
        self.shared_proj = int(shared_proj); self.nsh = T*self.shared_proj             # frame-resolved shared-feature channels
        self.register_buffer('head_mu', torch.zeros(self.NHEAD)); self.register_buffer('head_sd', torch.ones(self.NHEAD))
        self.register_buffer('feat_mu', torch.zeros(n_feat)); self.register_buffer('feat_sd', torch.ones(n_feat))
        self.register_buffer('stats_set', torch.zeros(()))
        if self.nsh:
            self.register_buffer('sh_mu', torch.zeros(n_shared)); self.register_buffer('sh_sd', torch.ones(n_shared))
        if self.nbg:
            self.register_buffer('bgt_mu', torch.zeros(self.nbg)); self.register_buffer('bgt_sd', torch.ones(self.nbg))
        self.proj = nn.Conv2d(n_feat, n_proj, 1)
        if self.nsh:     # only with shared_proj > 0: a default net consumes the RNG exactly as before
            self.proj_sh = nn.Conv2d(n_shared, self.shared_proj, 1)
        self.n_map = T + self.NHEAD + n_proj + self.nsh + self.nbg + self.nnb   # channels gathered from the full maps (besides the raw frames)
        cin = self.n_map + 4                                         # + g, cx, cy, valid
        self.cin = nn.Conv2d(cin, ch, 3, padding=1)
        self.blk = nn.Sequential(*[ResBlock(ch, 1 + (i % 2)) for i in range(nblk)])
        self.wmap = nn.Sequential(nn.Conv2d(ch, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))
        self.dmap = nn.Sequential(nn.Conv2d(ch, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, T, 1))
        for m in (self.wmap[-1], self.dmap[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.down = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(),
                                  nn.AdaptiveAvgPool2d(4))
        nsc = 2*T + 3 + (3 if self.joint else 0) + (1 if self.prior_cov else 0)   # norm bg0_t, norm I_lin0_t, offset x / y, z (+ log sx, sy, p of A) (+ rho_xy)
        self.mlp = nn.Sequential(nn.Linear(ch*16 + nsc, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.nt = T*(T + 1)//2
        self.out = nn.Linear(hidden, T + self.nt + T)                # dI | log diag L, off-diag L | dbg
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer('tril', torch.tril_indices(T, T, -1), persistent=False)
        if illum:      # pass 2: illumination patches, zero-initialised (a pass-2 net starts exactly at its pass-1 net)
            self.cin_il = nn.Conv2d(2*T, ch, 3, padding=1, bias=False)
            nn.init.zeros_(self.cin_il.weight)
        if self.joint:  # B v2: coupling block C (T x 2) | dxy, d log s (pos_refine)
            self.out_j = nn.Linear(hidden, 2*T + (4 if self.pos_refine else 0))
            nn.init.zeros_(self.out_j.weight); nn.init.zeros_(self.out_j.bias)

    def load_pass1(self, sd):
        """pass-2 net (illum=True) from a pass-1 state dict: all weights copied, cin_il stays zero (step-0 output = the pass-1 net's)."""
        r = self.load_state_dict(sd, strict=False)
        if r.unexpected_keys or set(r.missing_keys) - {'cin_il.weight'}:
            raise ValueError(f'load_pass1: unexpected {r.unexpected_keys}, missing {r.missing_keys}')
        return r

    # -------------------------------------------------------------- inputs
    @torch.no_grad()
    def set_input_stats(self, head, feat, bgt=None, sh=None):
        """per-channel mean / sd of A's head and feature maps (and per-frame bg maps bgt of a bg_frames > 1 net; all pixels of a batch)
        -> the standardisation buffers (once)."""
        self.head_mu.copy_(head.mean((0, 2, 3))); self.head_sd.copy_(head.std((0, 2, 3)).clamp(min=1e-4))
        self.feat_mu.copy_(feat.mean((0, 2, 3))); self.feat_sd.copy_(feat.std((0, 2, 3)).clamp(min=1e-4))
        if self.nbg:
            self._need_bgt(bgt)
            self.bgt_mu.copy_(bgt.float().mean((0, 2, 3))); self.bgt_sd.copy_(bgt.float().std((0, 2, 3)).clamp(min=1e-4))
        if self.nsh:
            self._need_sh(sh)
            self.sh_mu.copy_(sh.float().mean((0, 1, 3, 4))); self.sh_sd.copy_(sh.float().std((0, 1, 3, 4)).clamp(min=1e-4))
        self.stats_set.fill_(1.)

    def _need_sh(self, sh):
        if sh is None or sh.dim() != 5 or sh.shape[1] != self.T or sh.shape[2] != self.sh_mu.numel():
            raise ValueError(f'PatchIntNet(shared_proj={self.shared_proj}) needs A\'s shared per-frame features sh [B, {self.T}, '
                             f'{self.sh_mu.numel()}, H, W] (a_maps(..., shared=True))')

    def _need_bgt(self, bgt):
        if bgt is None or bgt.shape[1] != self.nbg:
            raise ValueError(f'PatchIntNet(bg_frames={self.bg_frames}) needs A\'s {self.nbg} per-frame bg maps bgt [B, {self.nbg}, H, W] '
                             '(joint_learned.a_bg_frames)')

    def maps(self, frames, head, feat, bgt=None, nbm=None, sh=None):
        """full-resolution map [B, 6 + 6 + 11 + n_proj, H, W]: raw frames (photons, for the read-out), normalised frames, standardised head,
        projected standardised features (gradient flows into proj). bg_frames > 1: + A's T per-frame bg maps bgt, standardised (patch
        channels) and raw (photons / px / frame, for the background start): [B, 6 + 6 + 11 + n_proj + T + T, H, W]. nb_map: + the
        neighbour maps nbm [B, NB_CH, H, W] (nb_inputs; all detections, the own one is subtracted per patch in gather) before the raw bg.
        shared_proj > 0: + the T x shared_proj frame-resolved shared-feature projections (sh [B, T, n_shared, H, W]) after nf."""
        nh = (head - self.head_mu[None, :, None, None])/self.head_sd[None, :, None, None]
        nf = self.proj((feat - self.feat_mu[None, :, None, None])/self.feat_sd[None, :, None, None])
        parts = [frames.float(), (frames.float() - self.input_offset)*self.input_scale, nh, nf]
        if self.nsh:
            self._need_sh(sh)
            b_, t_, c_, h_, w_ = sh.shape
            z = (sh.float() - self.sh_mu[None, None, :, None, None])/self.sh_sd[None, None, :, None, None]
            parts.append(self.proj_sh(z.reshape(b_*t_, c_, h_, w_)).reshape(b_, t_*self.shared_proj, h_, w_))
        if self.nbg:
            self._need_bgt(bgt)
            parts.append((bgt.float() - self.bgt_mu[None, :, None, None])/self.bgt_sd[None, :, None, None])
        if self.nnb:
            if nbm is None or nbm.shape[1] != self.nnb:
                raise ValueError(f'PatchIntNet(nb_map=True) needs the neighbour maps nbm [B, {self.nnb}, H, W] (patch_int.nb_inputs)')
            parts.append(nbm.float())
        if self.nbg:
            parts.append(bgt.float())
        return torch.cat(parts, 1)

    def gather(self, M, b, x, y, z, bgA, tmpl, illum=None, angle=None, sxy=None, p=None, nb_own=None, lxy=None):
        """patches of the map M (maps()) at A's detections (b, x, y, z, window bg bgA) -> batch dict for forward. tmpl: PSFTemplate
        (angle [n, T]: the pattern angle of every frame, for a 'per_angle' template; ignored by 'mean'). joint nets: sxy [n, 2] = A's raw
        lateral sigmas (px), p [n] = A's p. nb_map nets: nb_own = (x, y, values [n, NB_CH]) of each detection's own entry in the
        neighbour maps (nb_inputs; values 0 where it has none), subtracted from its patch. prior_cov nets: lxy [n, 2, 2] = the Cholesky
        of the xy block of A's raw position covariance (lower triangular, px)."""
        H, W = M.shape[-2:]
        cx, cy, off = patch_centres(x.float(), y.float(), H, W)
        q = extract_patches(M, b, cy, cx, self.P)
        if self.nnb:
            if nb_own is None:
                raise ValueError('PatchIntNet(nb_map=True).gather needs nb_own (patch_int.nb_inputs)')
            j = 2*self.T + self.NHEAD + self.proj.out_channels + self.nsh + self.nbg      # the neighbour channels in q
            q = torch.cat([q[:, :j], q[:, j:j + self.nnb] - own_splat(*nb_own, cx, cy, H, W, self.P), q[:, j + self.nnb:]], 1)
        o = torch.arange(self.P, device=M.device) - self.P//2
        vy = ((cy[:, None] + o[None]) >= 0) & ((cy[:, None] + o[None]) < H)
        vx = ((cx[:, None] + o[None]) >= 0) & ((cx[:, None] + o[None]) < W)
        valid = (vy[:, :, None] & vx[:, None, :]).float()
        g = tmpl(off, z, angle)
        d = dict(pt=q[:, :self.T], feat=q[:, self.T:self.T + self.n_map], off=off, z=z.float(), bgA=bgA.float(), valid=valid,
                 f=frame_fractions(M[:, :self.T])[b],
                 g=g*(valid if g.dim() == 3 else valid[:, None]), cx=cx, cy=cy)
        if self.nbg:
            d['bgp'] = q[:, self.T + self.n_map:]                              # A's raw per-frame bg patches [n, T, P, P]
        if self.illum and illum is not None:
            d['illp'] = extract_patches(illum.float(), b, cy, cx, self.P)
        if self.joint:
            if sxy is None or p is None:
                raise ValueError('PatchIntNet(joint=True).gather needs sxy (A\'s raw sx, sy) and p')
            d['sxy'] = sxy.float(); d['p'] = p.float()
        if self.prior_cov:
            if lxy is None:
                raise ValueError('PatchIntNet(prior_cov=True).gather needs lxy (the Cholesky of the xy block of A\'s raw position covariance)')
            d['lxy'] = lxy.float()
        return d

    # -------------------------------------------------------------- forward
    def bg_start(self, d):
        """per-frame background start bg0_t [n, T], B's learned per-frame correction comes on top. Window-bg A (bg_frames 1): bg_A f_t,
        A's window-sum bg split over the frames by the window's per-frame median levels f_t (frame_fractions, d['f']). bg_frames > 1:
        the PSF-weighted mean of A's per-frame bg map over the patch, sum g_t bg_t / sum g_t (d['bgp'], d['g'] valid-masked)."""
        if self.nbg:
            g = d['g'] if d['g'].dim() == 4 else d['g'][:, None]
            return (g*d['bgp']).sum((2, 3))/g.sum((2, 3)).clamp(min=1e-12)
        return d['bgA'][:, None]*d['f']

    def forward(self, d):
        """d['g']: one template per detection [n, P, P] or one per frame [n, T, P, P] (zero outside the valid pixels); the read-out
        constraint holds per frame: w_t . g_t = 1 (D_t projected against g_t). A [n, P, P] template is broadcast to the T frames, so
        identical per-frame templates give exactly the single-template result."""
        pt, feat, off, valid = d['pt'], d['feat'], d['off'], d['valid']
        n, T, P, _ = pt.shape
        g = (d['g'] if d['g'].dim() == 4 else d['g'][:, None].expand(n, T, P, P)).contiguous()      # one memory layout for both
        dev = pt.device
        o = torch.arange(P, device=dev, dtype=torch.float32) - P//2
        dx = (o[None, None, :] - off[:, 0, None, None]).expand(n, P, P); dy = (o[None, :, None] - off[:, 1, None, None]).expand(n, P, P)
        gg = (g*g).sum((2, 3), keepdim=True).clamp(min=1e-12)                 # [n, T, 1, 1]
        w0 = g/gg
        bg0 = self.bg_start(d)
        I0 = (w0*(pt - bg0[..., None, None])).sum((2, 3))                     # plain PSF-weighted read-out at A's bg (scalar input)
        gm = g.mean(1)
        gn = gm/gm.amax((1, 2), keepdim=True).clamp(min=1e-12)                 # template channel (mean over the frames)
        x = torch.cat([feat, gn[:, None], dx[:, None]/(P//2), dy[:, None]/(P//2), valid[:, None]], 1)
        sc = torch.cat([norm_photons(bg0), norm_photons(I0), off, d['z'][:, None]], 1)
        if self.joint:
            sc = torch.cat([sc, d['sxy'].clamp(min=1e-4).log(), d['p'][:, None]], 1)
        if self.prior_cov:
            sc = torch.cat([sc, lxy_rho(d['lxy'])[:, None]], 1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            h0 = self.cin(x)
            if self.illum and d.get('illp') is not None:
                h0 = h0 + self.cin_il(d['illp'])
            hmap = self.blk(F.gelu(h0))
            m1 = F.gelu(self.wmap[0](hmap)); d1 = F.gelu(self.dmap[0](hmap))
            hm = self.mlp(torch.cat([self.down(hmap).flatten(1), sc], 1))
        m = self.wmap[2](m1.float())[:, 0]; D = self.dmap[2](d1.float())
        q = self.out(hm.float())
        w = w0*torch.exp(m.clamp(-5, 5))[:, None]
        w = w/(w*g).sum((2, 3), keepdim=True).clamp(min=1e-12)                 # [n, T, P, P], w_t . g_t = 1
        D = D*w0.amax((2, 3), keepdim=True)*valid[:, None]
        D = D - ((D*g).sum((2, 3), keepdim=True)/gg)*g
        wt = w + D                                                             # wt_t . g_t = 1
        nt = self.nt
        if self.learn_bg:
            bg = bg0 + q[:, T + nt:T + nt + T]*(bg0.abs() + 1).sqrt()      # per-frame bg: start + learned per-frame correction
        else:
            bg = bg0                                                           # the start itself (learn_bg=False)
        Ilin = (wt*(pt - bg[..., None, None])).sum((2, 3))
        c = (Ilin.clamp(min=0).sum(1, keepdim=True)/T + bg.clamp(min=0).mean(1, keepdim=True)*9).sqrt().clamp(min=3.0)
        L = torch.zeros(n, T, T, device=dev)
        ar = torch.arange(T, device=dev)
        L[:, ar, ar] = c*torch.exp(q[:, T:2*T].clamp(-4, 4))*1.5
        L[:, self.tril[0], self.tril[1]] = c*q[:, 2*T:T + nt]
        I = Ilin + c*q[:, :T]
        sig = torch.sqrt((L*L).sum(-1))                                        # marginal sd of I_t = sqrt(diag L L^T)
        o = dict(I=I, L=L, sig=sig, bg=bg, I_lin=Ilin, I0=I0, w=w, wt=wt)
        if self.joint:
            qj = self.out_j(hm.float())
            C = c[:, :, None]*qj[:, :2*T].reshape(n, T, 2)
            o.update(C=C, sig=torch.sqrt((L*L).sum(-1) + (C*C).sum(-1)))        # marginal sd: diag(L L^T + C C^T)
            ls = d['sxy'].clamp(min=1e-4).log()
            if self.pos_refine:
                o['dxy'] = self.dxy_max*torch.tanh(qj[:, 2*T:2*T + 2])
                ls = ls + self.ls_max*torch.tanh(qj[:, 2*T + 2:2*T + 4])
            else:
                o['dxy'] = torch.zeros_like(ls)
            o['lsxy'] = ls                                                       # log prior sd (px): A's, or refined
            if self.prior_cov:
                o['lxy'] = d['lxy']                                              # A's correlated xy prior (Cholesky)
        return o


def forward_subst(L, e):
    """z = L^-1 e for lower-triangular L [n, T, T], e [n, T] (explicit forward substitution; = torch.linalg.solve_triangular, whose
    backward uses a triton kernel that needs ptxas on PATH)."""
    z = []
    for t in range(L.shape[1]):
        s = e[:, t]
        if t:
            s = s - (L[:, t, :t]*torch.stack(z, 1)).sum(1)
        z.append(s/L[:, t, t])
    return torch.stack(z, 1)


def nll_full(Ig, I, L):
    """full-covariance Gaussian NLL of the per-frame intensities (simcode.emitter.model.nll_full, same constant term)."""
    z = forward_subst(L, Ig - I)
    nll = (0.5*(z**2).sum(1) + torch.log(L.diagonal(dim1=1, dim2=2).abs().clamp(min=1e-6)).sum(1)
           - torch.log((Ig.clamp(min=0).sum(1)/6 + 30).sqrt())*6)
    return nll, z


def lxy_rho(lxy):
    """xy correlation of a 2 x 2 lower Cholesky factor [n, 2, 2]."""
    return lxy[:, 1, 0]/(lxy[:, 1, 0]**2 + lxy[:, 1, 1]**2).sqrt().clamp(min=1e-12)


def whiten_xy(lxy, e):
    """L^-1 e for lower-triangular 2 x 2 factors lxy [n, 2, 2], e [n, 2] (explicit substitution)."""
    z0 = e[:, 0]/lxy[:, 0, 0]
    return torch.stack([z0, (e[:, 1] - lxy[:, 1, 0]*z0)/lxy[:, 1, 1]], 1)


def prior_z(o, txy, xy):
    """standardised prior error z_p = (xy_true - xy_prior) / s [n, 2] of a joint net's output o (xy [n, 2] = A's position); a prior_cov
    net: z_p = L_xy^-1 (xy_true - xy_A)."""
    if 'lxy' in o:
        return whiten_xy(o['lxy'], txy - (xy + o['dxy']))
    return (txy - (xy + o['dxy']))/o['lsxy'].exp()


def nll_joint(Ig, I, L, C, zp):
    """conditional part of the joint (x, y, I) NLL (= simcode.emitter.model.nll_joint): the intensity NLL given the standardised prior
    error zp [n, 2]; the same constant term as nll_full -> per target [n], whitened residual [n, T]."""
    z = forward_subst(L, Ig - I - (C*zp[:, None, :]).sum(-1))
    nll = (0.5*(z**2).sum(1) + torch.log(L.diagonal(dim1=1, dim2=2).abs().clamp(min=1e-6)).sum(1)
           - torch.log((Ig.clamp(min=0).sum(1)/6 + 30).sqrt())*6)
    return nll, z


def nll_prior(o, zp):
    """2-D Gaussian NLL of the true position under the prior (constant 0.5 log 2 pi left out, as the emitter trainer) [n]."""
    if 'lxy' in o:
        return (0.5*zp**2).sum(1) + o['lxy'].diagonal(dim1=1, dim2=2).abs().clamp(min=1e-6).log().sum(1)
    return (0.5*zp**2 + o['lsxy']).sum(1)


def marginal_chol(o):
    """Cholesky of the marginal intensity covariance L L^T + C C^T of a joint net's output (= L for a plain one)."""
    if 'C' not in o:
        return o['L']
    S = o['L'] @ o['L'].transpose(1, 2) + o['C'] @ o['C'].transpose(1, 2)
    return torch.linalg.cholesky(S + 1e-6*torch.eye(S.shape[-1], device=S.device))


def pint_loss(o, Ig, bgt, w_bg=0.1, pos=None, w_slope=0., slope_bins=None, slope_min=20, red=None):
    """nll_full / 6 + w_bg x mean (bg_t - bg_true,t)^2 / (bg_true,t + 1) (the emitter trainer's terms) -> loss, parts.
    Joint nets (o has 'C'): pos = (txy [n, 2] true positions, xy [n, 2] A's positions); the intensity term is the conditional NLL given
    the prior error (nll_joint), plus the prior's 2-D NLL (constant in B without pos_refine): the joint NLL of (x, y, I_1..I_T), as
    simcode.training.losses.loss_terms (nll_I / T + nll_p).
    w_slope > 0 (default 0: the loss above exactly): + the modulation-slope term of the joint intensity solve (joint_learned.slope_term:
    w_slope x (OLS slope of the estimated on the true per-frame fractions - 1)^2, per bin of the true window photons slope_bins).
    red (simcode.v1net.ddp.Reducer, data-parallel training; default None = the code below unchanged): every emitter mean is the mean
    over the emitters of all ranks (the loss of the global batch), the slope term from global sums."""
    if red is not None:
        return _pint_loss_global(o, Ig, bgt, w_bg, pos, w_slope, slope_bins, slope_min, red)
    if w_slope > 0:
        from .joint_learned import slope_term
        loss, parts = pint_loss(o, Ig, bgt, w_bg, pos)
        st, sp = slope_term(o['I'], Ig, w_slope, slope_bins, slope_min)
        parts.update(sp)
        return (loss if st is None else loss + st), parts
    l_bg = (((o['bg'] - bgt)**2)/(bgt + 1.)).mean()
    t_bg = w_bg*l_bg if w_bg else 0.        # w_bg = 0 (learn_bg=False): no bg term at all
    if 'C' not in o:
        nll, _ = nll_full(Ig, o['I'], o['L'])
        return nll.mean()/6 + t_bg, dict(nll=float(nll.mean().detach()), bg=float(l_bg.detach()))
    if pos is None:
        raise ValueError('pint_loss: a joint net needs pos = (true xy, A xy)')
    zp = prior_z(o, *pos)
    nll, _ = nll_joint(Ig, o['I'], o['L'], o['C'], zp)
    nlp = nll_prior(o, zp)
    return (nll.mean()/6 + nlp.mean() + t_bg,
            dict(nll=float(nll.mean().detach()), nll_p=float(nlp.mean().detach()), bg=float(l_bg.detach()),
                 C_rms=float(o['C'].detach().pow(2).mean().sqrt()), zp_rms=float(zp.detach().pow(2).mean().sqrt())))


def _pint_loss_global(o, Ig, bgt, w_bg, pos, w_slope, slope_bins, slope_min, red):
    """pint_loss over the emitters of all ranks (red = ddp.Reducer): the same terms, means = global sums / global counts."""
    l_bg = red.mean(((o['bg'] - bgt)**2)/(bgt + 1.))
    t_bg = w_bg*l_bg if w_bg else 0.
    if 'C' not in o:
        nll, _ = nll_full(Ig, o['I'], o['L'])
        m = red.mean(nll)
        loss, parts = m/6 + t_bg, dict(nll=float(m.detach()), bg=float(l_bg.detach()))
    else:
        if pos is None:
            raise ValueError('pint_loss: a joint net needs pos = (true xy, A xy)')
        zp = prior_z(o, *pos)
        nll, _ = nll_joint(Ig, o['I'], o['L'], o['C'], zp)
        nlp = nll_prior(o, zp)
        m, mp = red.mean(nll), red.mean(nlp)
        loss, parts = m/6 + mp + t_bg, dict(nll=float(m.detach()), nll_p=float(mp.detach()), bg=float(l_bg.detach()))
    if w_slope > 0:
        from .joint_learned import slope_term
        st, sp = slope_term(o['I'], Ig, w_slope, slope_bins, slope_min, red=red)
        parts.update(sp)
        if st is not None:
            loss = loss + st
    return loss, parts


# ------------------------------------------------------------------------------------------------ pipeline helper
def raw_lxy(r):
    """Cholesky of the xy block of the rows' position covariance r['cov_xyz'] (a full-covariance base) [n, 2, 2]."""
    if r.get('cov_xyz') is None:
        raise ValueError('PatchIntNet(prior_cov=True) needs the rows of a full-covariance base (cov_xyz)')
    return torch.linalg.cholesky(r['cov_xyz'][:, :2, :2].float())


def a_bg_frames(A, out):
    """A's per-frame background maps [B, T, H, W] of a bg_frames = T > 1 base, None for a window-bg base (= joint_learned.a_bg_frames)."""
    from .joint_learned import a_bg_frames as f
    return f(A, out)


@torch.no_grad()
def apply(A, B, tmpl, frames, p_min=0.3, rule=None, illum=None, angle=None):
    """A + B on windows frames [B, 6, H, W] (photons) -> (A's detection rows r, B's outputs on them, A's out). angle [B, 6]: the pattern
    angle of every frame of every window ('per_angle' templates)."""
    out, head, feat, sh = a_maps(A, frames, shared=True)
    r = a_rows(out, p_min, rule, model=A)
    jk = dict(sxy=torch.stack([r['sx'], r['sy']], 1), p=r['p']) if B.joint else {}
    if B.prior_cov:
        jk['lxy'] = raw_lxy(r)
    nbm = None
    if B.nnb:
        nbm, jk['nb_own'] = nb_inputs(r, r, frames.shape[0], *frames.shape[-2:], self_idx=torch.arange(len(r['b']), device=frames.device))
    d = B.gather(B.maps(frames, head, feat, a_bg_frames(A, out) if B.nbg else None, nbm, sh if B.nsh else None), r['b'], r['x'], r['y'], r['z'], r['bg'], tmpl, illum, None if angle is None else angle[r['b']], **jk)
    return r, B(d), out
