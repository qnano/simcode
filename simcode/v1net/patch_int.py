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
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, extract_patches, norm_photons

PP = 21          # patch size (px)
RENDER = 41      # the simulator's PSF render support (sim6 'detected' labels: psf_sum on 41 x 41)
T = 6


# ------------------------------------------------------------------------------------------------ A's maps
@torch.no_grad()
def a_maps(A, frames):
    """frozen V1Net A on frames [B, 6, H, W] -> (out [B, 1, 11, H, W] = A(frames) exactly, head [B, 11, H, W] (activated, unit scale),
    feat [B, 256, H, W] (combiner output = the input of A's head)). A must be in eval mode."""
    b, f, h, w = frames.shape
    x = A.prepare_input(frames).reshape(b*f, 1, h, w)
    feat = A.unet_combiner(A.unet_shared(x).reshape(b, -1, h, w))
    raw = A.head(feat)
    act = A.apply_output_scaling(raw)                       # activations x output_scale
    out = A.to_global_coords(act)
    nh = 1 + 2*A.gmm_params                                 # the 11 p / mu / sigma channels (a bg_frames > 1 A: bg mu = window sum, sigma 0)
    head = (act[:, :, :nh]/A.output_scale[None, None, :nh, None, None])[:, 0]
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
                 input_scale=0.01, input_offset=3., joint=False, pos_refine=False, dxy_max=0.5, ls_max=1.0, bg_frames=1):
        super().__init__()
        if pos_refine and not joint:
            raise ValueError('PatchIntNet: pos_refine needs joint=True (the refined prior is the mean of the joint Gaussian)')
        self.T, self.P, self.ch, self.bf16, self.illum = T, P, ch, bf16, bool(illum)
        self.joint, self.pos_refine, self.dxy_max, self.ls_max = bool(joint), bool(pos_refine), float(dxy_max), float(ls_max)
        self.input_scale, self.input_offset = input_scale, input_offset
        self.bg_frames = int(bg_frames)
        if self.bg_frames not in (1, T):
            raise ValueError(f'PatchIntNet: bg_frames {bg_frames}: 1 (window bg of A) or T = {T} (A\'s per-frame bg maps)')
        self.nbg = T if self.bg_frames > 1 else 0                    # A's per-frame bg channels (standardised) in the patch
        self.register_buffer('head_mu', torch.zeros(self.NHEAD)); self.register_buffer('head_sd', torch.ones(self.NHEAD))
        self.register_buffer('feat_mu', torch.zeros(n_feat)); self.register_buffer('feat_sd', torch.ones(n_feat))
        self.register_buffer('stats_set', torch.zeros(()))
        if self.nbg:
            self.register_buffer('bgt_mu', torch.zeros(self.nbg)); self.register_buffer('bgt_sd', torch.ones(self.nbg))
        self.proj = nn.Conv2d(n_feat, n_proj, 1)
        self.n_map = T + self.NHEAD + n_proj + self.nbg              # channels gathered from the full maps (besides the raw frames)
        cin = self.n_map + 4                                         # + g, cx, cy, valid
        self.cin = nn.Conv2d(cin, ch, 3, padding=1)
        self.blk = nn.Sequential(*[ResBlock(ch, 1 + (i % 2)) for i in range(nblk)])
        self.wmap = nn.Sequential(nn.Conv2d(ch, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))
        self.dmap = nn.Sequential(nn.Conv2d(ch, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, T, 1))
        for m in (self.wmap[-1], self.dmap[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.down = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(),
                                  nn.AdaptiveAvgPool2d(4))
        nsc = 2*T + 3 + (3 if self.joint else 0)                     # norm bg0_t, norm I_lin0_t, offset x / y, z (+ log sx, sy, p of A)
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
    def set_input_stats(self, head, feat, bgt=None):
        """per-channel mean / sd of A's head and feature maps (and per-frame bg maps bgt of a bg_frames > 1 net; all pixels of a batch)
        -> the standardisation buffers (once)."""
        self.head_mu.copy_(head.mean((0, 2, 3))); self.head_sd.copy_(head.std((0, 2, 3)).clamp(min=1e-4))
        self.feat_mu.copy_(feat.mean((0, 2, 3))); self.feat_sd.copy_(feat.std((0, 2, 3)).clamp(min=1e-4))
        if self.nbg:
            self._need_bgt(bgt)
            self.bgt_mu.copy_(bgt.float().mean((0, 2, 3))); self.bgt_sd.copy_(bgt.float().std((0, 2, 3)).clamp(min=1e-4))
        self.stats_set.fill_(1.)

    def _need_bgt(self, bgt):
        if bgt is None or bgt.shape[1] != self.nbg:
            raise ValueError(f'PatchIntNet(bg_frames={self.bg_frames}) needs A\'s {self.nbg} per-frame bg maps bgt [B, {self.nbg}, H, W] '
                             '(joint_learned.a_bg_frames)')

    def maps(self, frames, head, feat, bgt=None):
        """full-resolution map [B, 6 + 6 + 11 + n_proj, H, W]: raw frames (photons, for the read-out), normalised frames, standardised head,
        projected standardised features (gradient flows into proj). bg_frames > 1: + A's T per-frame bg maps bgt, standardised (patch
        channels) and raw (photons / px / frame, for the background start): [B, 6 + 6 + 11 + n_proj + T + T, H, W]."""
        nh = (head - self.head_mu[None, :, None, None])/self.head_sd[None, :, None, None]
        nf = self.proj((feat - self.feat_mu[None, :, None, None])/self.feat_sd[None, :, None, None])
        parts = [frames.float(), (frames.float() - self.input_offset)*self.input_scale, nh, nf]
        if self.nbg:
            self._need_bgt(bgt)
            parts += [(bgt.float() - self.bgt_mu[None, :, None, None])/self.bgt_sd[None, :, None, None], bgt.float()]
        return torch.cat(parts, 1)

    def gather(self, M, b, x, y, z, bgA, tmpl, illum=None, angle=None, sxy=None, p=None):
        """patches of the map M (maps()) at A's detections (b, x, y, z, window bg bgA) -> batch dict for forward. tmpl: PSFTemplate
        (angle [n, T]: the pattern angle of every frame, for a 'per_angle' template; ignored by 'mean'). joint nets: sxy [n, 2] = A's raw
        lateral sigmas (px), p [n] = A's p."""
        H, W = M.shape[-2:]
        cx, cy, off = patch_centres(x.float(), y.float(), H, W)
        q = extract_patches(M, b, cy, cx, self.P)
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
        bg = bg0 + q[:, T + nt:T + nt + T]*(bg0.abs() + 1).sqrt()          # per-frame bg: start + learned per-frame correction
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


def prior_z(o, txy, xy):
    """standardised prior error z_p = (xy_true - xy_prior) / s [n, 2] of a joint net's output o (xy [n, 2] = A's position)."""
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
    return (0.5*zp**2 + o['lsxy']).sum(1)


def marginal_chol(o):
    """Cholesky of the marginal intensity covariance L L^T + C C^T of a joint net's output (= L for a plain one)."""
    if 'C' not in o:
        return o['L']
    S = o['L'] @ o['L'].transpose(1, 2) + o['C'] @ o['C'].transpose(1, 2)
    return torch.linalg.cholesky(S + 1e-6*torch.eye(S.shape[-1], device=S.device))


def pint_loss(o, Ig, bgt, w_bg=0.1, pos=None):
    """nll_full / 6 + w_bg x mean (bg_t - bg_true,t)^2 / (bg_true,t + 1) (the emitter trainer's terms) -> loss, parts.
    Joint nets (o has 'C'): pos = (txy [n, 2] true positions, xy [n, 2] A's positions); the intensity term is the conditional NLL given
    the prior error (nll_joint), plus the prior's 2-D NLL (constant in B without pos_refine): the joint NLL of (x, y, I_1..I_T), as
    simcode.training.losses.loss_terms (nll_I / T + nll_p)."""
    l_bg = (((o['bg'] - bgt)**2)/(bgt + 1.)).mean()
    if 'C' not in o:
        nll, _ = nll_full(Ig, o['I'], o['L'])
        return nll.mean()/6 + w_bg*l_bg, dict(nll=float(nll.mean().detach()), bg=float(l_bg.detach()))
    if pos is None:
        raise ValueError('pint_loss: a joint net needs pos = (true xy, A xy)')
    zp = prior_z(o, *pos)
    nll, _ = nll_joint(Ig, o['I'], o['L'], o['C'], zp)
    nlp = nll_prior(o, zp)
    return (nll.mean()/6 + nlp.mean() + w_bg*l_bg,
            dict(nll=float(nll.mean().detach()), nll_p=float(nlp.mean().detach()), bg=float(l_bg.detach()),
                 C_rms=float(o['C'].detach().pow(2).mean().sqrt()), zp_rms=float(zp.detach().pow(2).mean().sqrt())))


# ------------------------------------------------------------------------------------------------ pipeline helper
def a_bg_frames(A, out):
    """A's per-frame background maps [B, T, H, W] of a bg_frames = T > 1 base, None for a window-bg base (= joint_learned.a_bg_frames)."""
    from .joint_learned import a_bg_frames as f
    return f(A, out)


@torch.no_grad()
def apply(A, B, tmpl, frames, p_min=0.3, rule=None, illum=None, angle=None):
    """A + B on windows frames [B, 6, H, W] (photons) -> (A's detection rows r, B's outputs on them, A's out). angle [B, 6]: the pattern
    angle of every frame of every window ('per_angle' templates)."""
    out, head, feat = a_maps(A, frames)
    r = a_rows(out, p_min, rule, model=A)
    jk = dict(sxy=torch.stack([r['sx'], r['sy']], 1), p=r['p']) if B.joint else {}
    d = B.gather(B.maps(frames, head, feat, a_bg_frames(A, out) if B.nbg else None), r['b'], r['x'], r['y'], r['z'], r['bg'], tmpl, illum, None if angle is None else angle[r['b']], **jk)
    return r, B(d), out
