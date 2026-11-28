"""Pass-1 front-end of a V1NetI model with ANOTHER per-frame intensity read-out at the same detections (comparison of the intensity
methods for the final SIMCODE localizations, v1cmp 2026-11-25). Everything else is V1Front: the V1NetI network gives the detections
(its frozen base = network A, offset-aware merge rule), positions and position sigmas (with the per-photon-bin sigma_z rescale); only
the per-frame intensities I_t, their covariance L and the per-frame bg of the pass-1 rows come from the read-out selected by `mode`:

  'pint'       network B (simcode.v1net.patch_int.PatchIntNet) on A's detections: I_t, full 6 x 6 covariance L L^T (B's Cholesky),
               per-frame bg_t.
  'jfit'       joint pure-intensity fit per window at A's fixed positions (simcode.v1net.joint_intensity.JointIntensityFit): the
               detections with p >= jfit p_min (default 0.5) are fitted jointly (IRLS Poisson-weighted NNLS, affine per-frame bg
               correction), with the position-uncertainty correction kappa (A's RAW sigmas x pos_scale, default 0.92 / 0.95 / 2.12 =
               the calibration of A's sigmas in v1net_m1809/jfit/RESULT.md): I = I_pc, var = sig_pc^2 (Fisher + position term),
               L = diag. Detections below p_min (stored down to V1_CAND_PMIN, they never reach the final selection but take part in
               the pattern estimation's isolation test): their own intensity with all others fixed at the joint fit (the fixed-neighbour
               mode, low-p detections at 0), Fisher sd.
  'jfit_pint'  the jfit per-frame fractions f_t = I_t / sum I times B's window total N_B = sum_t I_B,t. Covariance (independence of B's
               total and jfit's fractions assumed): Sigma = Var(N_B) f f^T + N_B^2 Cov(f), Var(N_B) = 1^T Sigma_B 1, Cov(f) = J diag(var_jfit)
               J^T with J_ts = (delta_ts - f_t) / S (delta method, S = sum_t I_jfit,t). Detections with S < s_min photons: B's I and L.

  'jsolve'     model C (simcode.v1net.joint_learned.JointLearnedNet, the joint solve with learned weights): the detections with
               p >= the model's p_joint jointly (I_t, full 6 x 6 covariance L, per-frame bg_t at the detection); detections below p_joint:
               their own read-out with the learned weights and all joint-set emitters fixed at the solve (JointLearnedNet.own_readout),
               L = diag(sandwich sd). Config key "jsolve": the jsolve.pt (jsolve.json next to it); optional "solve": 'soft' (default,
               as trained) | 'nnls'. 'mean' templates only (the pass-1 front has no per-frame pattern angle).

Config (run_uncalibrated --v1net_int <json>, model.json key v1net_int): {"mode", "base" (A's v1net.pt, = the V1NetI's frozen base: checked),
"pint" (B's pint.pt, pint.json next to it), "psf" (the calibration of the PSF templates), "jfit": {p_min, bg_poly, n_irls, S, pos_scale, s_min}}.

B v2 (2026-11-26; a plain B is unchanged): a joint B (PatchIntNet joint=True) also gives the coupling block C [n, 6, 2] of the intensities
with the prior position error (the rows' C, consumed by the pattern solve as the joint prior / intensity covariance, Cj) and L = the
covariance GIVEN the position error; C is in units of B's training prior sd (A's raw sigmas) and is rescaled to the rows' (sigma_scale-
calibrated) sx, sy (C k, k = s_calibrated / s_raw per axis: the same I = I + C (xy - xy0) / s). With pos_refine, the rows' prior x, y,
sx, sy become B's refined ones (sigmas x the same factor k). A pass-2 B (illum=True) needs "illum_pattern": a pattern_est.pt (the
pattern estimated from the pass-1 run): its per-frame illumination maps (processing.common.pattern_frames + illum_maps, as the v1
pass-2 network) are B's extra input. The chain pass 1 -> pattern -> pass 2 -> re-estimated pattern -> solve is two runs: the pass-1 run,
then a run with this config whose own pattern stage re-estimates the pattern from the pass-2 intensities.
A B on a bg_frames = 6 base (PatchIntNet bg_frames 6) gets A's per-frame bg maps of the window (patch_int.a_bg_frames), as the jsolve start.
A shared_proj B gets A's shared per-frame U-Net features of the window (a_maps(..., shared=True)).
A joint B on a full-covariance A (rows with cov_xyz, 2026-11-26): the solve standardises the prior error with the Cholesky L_xy of the
xy block of the rows' (calibrated) 3 x 3 covariance (solve.solve_inputs), so the rows' C = C_B S_B^-1 L_xy, S_B = B's training prior:
L_xy of A's raw covariance for a prior_cov B (trained on A's correlated prior), diag(A's raw sx, sy) otherwise. (Without cov_xyz the
per-axis rescale above, unchanged.) A pos_refine B is refused there.
A nb_map B gets the neighbour-location channels of the rows it reads out (all candidates of the window, p >= V1_CAND_PMIN; patch_int.nb_inputs).

Pass 2 with a pattern-aware detection network (2026-11-28; run_uncalibrated --v1net_det_pass2, model.json key v1net_det_pass2; default
off): V1AltFront(<the p2det network's weights>, <the model's v1net_int>, pass2=True, det_prior=..., base_sigma_scale=...). The pattern-
aware network (stage p2det, simcode.v1net.model_d2) fed the estimated pattern gives the detections (positions, z, sigmas, p); the
intensity read-out (mode 'jsolve' only) runs on A's maps of the same window (A = the model's base, unchanged) at the pass-2 positions.
The position prior of the rows (the solve's prior) is det_prior:
  'net'   the pass-2 network's own x, y, z and sigmas (its sigma_scale): the prior already uses the pattern, the solve uses it again;
  'base'  pattern-free: A's own detection of the same emitter (A's rows of the window, the pass-1 rule, linked one-to-one within 1 px,
          solve.z_conditioning.link_pass1) with A's sigmas x base_sigma_scale (the model's v1net_sigma_scale); a pass-2 detection
          without an A partner ('pass-2-only') takes A's head at its own pixel (same sigma rescale).
The rows carry p2_only (1 = no A partner in the window) in both modes.
"""
import json, os
import numpy as np, torch

from simcode.processing.v1net_front import V1Front, T, V1_CAND_PMIN

JFIT_DEFAULT = dict(p_min=0.5, bg_poly=3, n_irls=4, S=41, pos_scale=[0.92, 0.95, 2.12], s_min=5.0)


def read_paths(filename, keys):
    """Preserve existing cwd-relative paths and resolve other paths beside the declaring JSON."""
    from pathlib import Path
    source = Path(filename)
    cfg = json.loads(source.read_text())
    for key in keys:
        if cfg.get(key):
            path = Path(cfg[key])
            local = source.parent / path
            cfg[key] = str((path if path.exists() else local).resolve())
    return cfg


def alt_config(filename):
    return read_paths(filename, ('base', 'pint', 'jsolve', 'psf', 'illum_pattern'))


def coupling_to_rows(C, d, d_raw, prior_cov):
    """B's coupling block C [n, T, 2] (per unit of B's standardised prior error z_B = S_B^-1 dxy) -> per unit of the rows' standardised
    error z = L_xy^-1 dxy (solve.solve_inputs: L_xy = cholesky(cov_xyz[:2, :2]) of the rows, else diag(sx, sy)): C S_B^-1 L_xy, S_B =
    cholesky of the xy block of A's raw covariance (prior_cov B) or diag(A's raw sx, sy) (module doc)."""
    def factor(r, full):
        if full:
            return torch.linalg.cholesky(r['cov_xyz'][:, :2, :2].float())
        return torch.diag_embed(torch.stack([r['sx'], r['sy']], 1).float().clamp(min=1e-6))
    SB = factor(d_raw, prior_cov)
    Lr = factor(d, 'cov_xyz' in d)
    M = torch.linalg.solve_triangular(SB, Lr, upper=False)              # S_B^-1 L_xy (lower triangular)
    return C @ M


class V1AltFront(V1Front):
    ALLOW_BASE = True       # the model folder's v1net may be A itself (stage 'base'): the read-out gives the per-frame intensities

    def __init__(self, weights, int_cfg, meta=None, dev='cuda', det_prior=None, base_sigma_scale=None, **kw):
        super().__init__(weights, meta, dev=dev, **kw)
        if self.pass2:
            if self.meta.get('stage') != 'p2det':
                raise ValueError(f'{weights}: pass 2 of V1AltFront needs a pattern-aware detection network (stage p2det)')
            if det_prior not in ('net', 'base'):
                raise ValueError(f"det_prior {det_prior!r}: 'net' or 'base'")
        elif det_prior is not None or base_sigma_scale is not None:
            raise ValueError('det_prior / base_sigma_scale: pass 2 only')
        self.det_prior = det_prior
        self.sscaleA = self.SS.load(base_sigma_scale) if base_sigma_scale else None
        from simcode.v1net import patch_int as PI
        from simcode.v1net.train_pint import load_base
        C = alt_config(int_cfg) if isinstance(int_cfg, (str, os.PathLike)) else dict(int_cfg)
        self.cfg = C; self.mode = C['mode']; self.PI = PI
        if self.mode not in ('pint', 'jfit', 'jfit_pint', 'jsolve'):
            raise ValueError(f"v1net_int mode {self.mode!r}: 'pint', 'jfit', 'jfit_pint' or 'jsolve'")
        self.A, _ = load_base(C['base'], dev)
        # the V1NetI's base must be A (frozen base: same detections, positions, bg map); pass 2: the pattern-aware network differs
        sa, sn = self.A.state_dict(), self.net.state_dict()
        if self.pass2 and self.mode != 'jsolve':
            raise ValueError("pass 2 with a pattern-aware detection network: v1net_int mode 'jsolve' only")
        for k in (() if self.pass2 else sa):
            if k.split('.')[0] in self.A.present_base_modules():
                if not torch.equal(sa[k].float(), sn[k].float()):
                    raise ValueError(f'v1net_int: base {C["base"]} differs from the V1NetI base at {k}')
        if self.mode in ('pint', 'jfit_pint'):
            M = json.load(open(os.path.join(os.path.dirname(C['pint']), 'pint.json')))
            self.B = PI.PatchIntNet(**M['model'], bf16=False).to(dev)
            self.B.load_state_dict(torch.load(C['pint'], map_location=dev)); self.B.eval()
            if self.B.nbg and self.A.bg_frames != self.B.bg_frames:
                raise ValueError(f"v1net_int: B reads {self.B.bg_frames} per-frame bg maps, its base has bg_frames {self.A.bg_frames}")
            self.tmplB = PI.PSFTemplate(C['psf'], self.B.P, device=dev, mode=M.get('psf_template', 'mean'))
            self.illum_P = None
            if self.B.illum:
                if not C.get('illum_pattern'):
                    raise ValueError("v1net_int: a pass-2 B (illum) needs 'illum_pattern' (the pass-1 run's pattern_est.pt)")
                self.illum_P = torch.load(C['illum_pattern'], weights_only=False)      # the pipeline's own pattern_est.pt
            if self.B.pos_refine and self.mode != 'pint':
                raise ValueError("v1net_int: a pos_refine B only in mode 'pint'")
        if self.mode in ('jfit', 'jfit_pint'):
            from simcode.v1net import joint_intensity as JI
            self.J = {**JFIT_DEFAULT, **C.get('jfit', {})}
            self.JF = JI.JointIntensityFit(C['psf'], S=int(self.J['S']), bg_poly=int(self.J['bg_poly']), n_irls=int(self.J['n_irls']), device=dev)
            self.JI = JI
        if self.mode == 'jsolve':
            from simcode.v1net import joint_learned as JL
            M = read_paths(os.path.join(os.path.dirname(C['jsolve']), 'jsolve.json'), ('base', 'calib'))
            if M.get('psf_template', 'mean') != 'mean':
                raise ValueError("v1net_int 'jsolve': only 'mean' PSF templates in pass 1")
            if os.path.abspath(M['base']) != os.path.abspath(C['base']):
                raise ValueError(f"v1net_int 'jsolve': the model's base {M['base']} is not {C['base']}")
            self.C = JL.JointLearnedNet(**M['model']).to(dev)
            if self.C.position_cov and self.sscale is None:
                self.sscale = M.get('sigma_scale')
            self.C.load_state_dict(torch.load(C['jsolve'], map_location=dev)); self.C.eval()
            self.JFc = self.C.make_fitter(M['calib'], S=self.C.S, bg_poly=self.C.K, n_irls0=self.C.n_irls0, device=dev)
            self.p_joint = float(C.get('p_joint', M['p_joint'])); self.jsolve_mode = C.get('solve', 'soft')
            self.JL = JL
        self.stats = dict(n_unconverged=0, n=0, n_lowp=0, n_fallback=0, kappa_sum=0.0, kappa_n=0, n_checked=0)
        # Avoid running the identical base detection network twice per batch when pass2 is off.
        if not self.pass2 and self.A.present_base_modules() == self.net.present_base_modules() and type(self.A) is type(self.net):
            self._cache_a_maps = True
            self._cache_a_shared = self.mode in ('pint', 'jfit_pint') and self.B.nsh > 0

    # ------------------------------------------------------------------------------------------------ read-outs
    def _illum(self, frames, ctx):
        """illumination maps [B, 12, S, S] of the batch's windows from the pattern of 'illum_pattern' (as V1Front.run_chunk's pass 2)."""
        from simcode.processing.common import pattern_frames
        from simcode.pattern import illumination as IL
        nb, Tf, H, W = frames.shape
        fa = (ctx['wstart'][:, None] + torch.arange(Tf, device=frames.device)[None]).reshape(-1)
        PF = pattern_frames(self.illum_P, fa.cpu().numpy(), ctx['X0'], ctx['Y0'], frames.device).reshape(nb, Tf, -1)
        return IL.illum_maps(PF, H, W)

    def _pint(self, frames, head, feat, d, d_raw=None, ctx=None, full=False):
        B = self.B
        jk = {}
        if B.joint:
            jk = dict(sxy=torch.stack([d_raw['sx'], d_raw['sy']], 1), p=d_raw['p'])
            if B.prior_cov:
                jk['lxy'] = self.PI.raw_lxy(d_raw)
        il = self._illum(frames, ctx) if B.illum else None
        nbm = None
        if B.nnb:      # neighbour locations: the window's own candidate list (these rows, p >= V1_CAND_PMIN), each row itself excluded
            nbm, jk['nb_own'] = self.PI.nb_inputs(d, d, frames.shape[0], *frames.shape[-2:], self_idx=torch.arange(len(d['b']), device=d['x'].device))
        o = B(B.gather(B.maps(frames, head, feat, self._bg_t0 if B.nbg else None, nbm, self._sh if B.nsh else None), d['b'], d['x'], d['y'], d['z'], d['bg'], self.tmplB, illum=il, **jk))
        if full:
            return o
        return o['I'].float(), o['L'].float(), o['bg'].float()

    def _jfit(self, frames, bgA, d, d_raw, rn2):
        J, JF = self.J, self.JF
        n = len(d['b']); dev = frames.device
        hi = d['p'] >= J['p_min']
        ih = torch.nonzero(hi)[:, 0]; il = torch.nonzero(~hi)[:, 0]
        I = torch.zeros(n, T, device=dev); var = torch.zeros(n, T, device=dev)
        rn2b = rn2[None].expand(frames.shape[0], *rn2.shape)
        fits = []
        if len(ih):
            sxyz = torch.stack([d_raw['sx'], d_raw['sy'], d_raw['sz']], 1)[ih].float()
            o = JF.fit(frames, bgA, d['b'][ih], d['x'][ih], d['y'][ih], d['z'][ih], rn2=rn2b, N_init=d_raw['N'][ih], sxyz=sxyz,
                       pos_scale=torch.tensor(J['pos_scale'], device=dev, dtype=torch.float32), cond=False)
            self.stats['n_unconverged'] += o['n_unconverged']
            I[ih] = o['I_pc']; var[ih] = o['sig_pc']**2
            fits.append((ih, o['bg_coef']))
            self.stats['kappa_sum'] += float(o['kappa'].sum()); self.stats['kappa_n'] += int(o['kappa'].numel())
        if len(il):          # low-p detections: own intensity, all others fixed (the jointly fitted high-p ones, the low-p ones at 0)
            m = I.clone(); m[il] = 0
            o2 = JF.fit(frames, bgA, d['b'], d['x'], d['y'], d['z'], rn2=rn2b, neighbour_fixed=m, cond=False)
            I[il] = o2['I'][il]; var[il] = o2['sig'][il]**2
            fits.append((il, o2['bg_coef']))
        self.stats['n_lowp'] += int(len(il))
        # per-frame bg per pixel at the detection: b0_t (A's map x f_t) + the affine correction at the centre pixel
        Bn, _, H, W = frames.shape
        cx = torch.round(d['x'].float()).long().clamp(0, W - 1); cy = torch.round(d['y'].float()).long().clamp(0, H - 1)
        f = self.PI.frame_fractions(frames)
        bg_t = bgA[d['b'], cy, cx][:, None]*f[d['b']]
        for idx, coef in fits:
            if coef.shape[-1]:
                basis = self.JI.poly_basis(H, W, coef.shape[-1], dev)
                pixel = cy[idx] * W + cx[idx]
                bg_t[idx] += (coef[d['b'][idx]] * basis[:, pixel].T[:, None, :]).sum(-1)
        return I, var, bg_t

    def _jsolve(self, frames, head, feat, bgA, d, d_raw, rn2):
        n = len(d['b']); dev = frames.device
        hi = d['p'] >= self.p_joint
        ih = torch.nonzero(hi)[:, 0]; il = torch.nonzero(~hi)[:, 0]
        I = torch.zeros(n, T, device=dev); L = torch.zeros(n, T, T, device=dev); bg_t = torch.zeros(n, T, device=dev)
        rn2b = rn2[None].expand(frames.shape[0], *rn2.shape)
        # Legacy C uses raw SDs. Covariance-aware C sees the same prior as the downstream solve.
        det = {k: d_raw[k][ih] for k in ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz')}
        if getattr(self.C, 'position_cov', False):
            det.update({k: d[k][ih] for k in ('cov_xyz', 'sx', 'sy', 'sz')})
        o = self.C(frames, head, feat, bgA, det, self.JFc, rn2b, solve=self.jsolve_mode, extra=True, bg_t0=self._bg_t0)
        self.stats['n_unconverged'] += o['n_unconverged']
        I[ih] = o['I'].float(); L[ih] = o['L'].float(); bg_t[ih] = o['bg_t'].float()
        if self.cfg.get('use_refined_z') and 'xyz' in o:
            d['z'] = d['z'].clone()
            d['z'][ih] = o['xyz'][:, 2].to(d['z'].dtype)
        if 'C' in o:
            d['C'] = L.new_zeros(n, T, 2)
            d['C'][ih] = o['C']
            L[ih] = o['L_cond']
        if len(il):
            args = (o, frames, d['b'][il], d['x'][il], d['y'][il], d['z'][il], self.JFc)
            if 'C' in o:
                I[il], L[il], d['C'][il] = self.C.own_readout(*args, cov_xyz=d['cov_xyz'][il])
            else:
                Io, vo = self.C.own_readout(*args)
                I[il] = Io; L[il] = torch.diag_embed(vo.clamp(min=1e-6).sqrt())
            Bn, _, H, W = frames.shape
            cx = torch.round(d['x'][il].float()).long().clamp(0, W - 1); cy = torch.round(d['y'][il].float()).long().clamp(0, H - 1)
            bg_t[il] = o['fitted_bg'][d['b'][il], :, cy, cx].float()
        self.stats['n_lowp'] += int(len(il))
        return I, L, bg_t

    @torch.no_grad()
    def intensities(self, frames, d, d_raw, ctx):
        PI = self.PI
        shared = self.mode in ('pint', 'jfit_pint') and self.B.nsh > 0
        cached = ctx.pop('_a_maps', None) if isinstance(ctx, dict) else None
        if cached is not None:
            out, head, feat, self._sh = cached
        else:
            out, head, feat, *sh = PI.a_maps(self.A, frames, shared=shared)
            self._sh = sh[0] if shared else None     # A's shared per-frame features (shared_proj B)
        if not self.pass2 and self.stats['n_checked'] < 4:          # A's detections = the V1NetI's rows (same rule, p_min)
            rA = self.infer.window_rows(out, self.raw_th, V1_CAND_PMIN, self.rule, self.rule_kw, model=self.A)
            if len(rA['b']) != len(d['b']) or float((rA['x'] - d['x']).abs().max()) > 1e-3:
                raise RuntimeError('v1net_int: A\'s detections differ from the V1NetI rows')
            self.stats['n_checked'] += 1
        bgA = out[:, 0, 4]                       # A's window-sum background map
        self._bg_t0 = self.PI.a_bg_frames(self.A, out)     # A's per-frame bg maps (bg_frames 6 base) or None: jsolve start, pint input
        n = len(d['b']); self.stats['n'] += n
        d = dict(d)
        if self.mode == 'pint':
            o = self._pint(frames, head, feat, d, d_raw, ctx, full=True)
            I, L, bg_t = o['I'].float(), o['L'].float(), o['bg'].float()
            if 'C' in o and ('cov_xyz' in d or self.B.prior_cov):
                if self.B.pos_refine:
                    raise NotImplementedError('v1net_int: a pos_refine B with a full-covariance (cov_xyz) A')
                d['C'] = coupling_to_rows(o['C'].float(), d, d_raw, self.B.prior_cov)
            elif 'C' in o:
                # k = calibrated / raw sigma per axis: C in units of the rows' sigmas (module doc)
                k = torch.stack([d['sx']/d_raw['sx'].clamp(min=1e-6), d['sy']/d_raw['sy'].clamp(min=1e-6)], 1).float()
                d['C'] = o['C'].float()*k[:, None, :]
                if self.B.pos_refine:
                    s = o['lsxy'].exp()*k
                    d['x'] = d['x'] + o['dxy'][:, 0]; d['y'] = d['y'] + o['dxy'][:, 1]
                    d['sx'] = s[:, 0]; d['sy'] = s[:, 1]
        elif self.mode == 'jsolve':
            I, L, bg_t = self._jsolve(frames, head, feat, bgA, d, d_raw, ctx['rn2'])
        else:
            Ij, var, bg_t = self._jfit(frames, bgA, d, d_raw, ctx['rn2'])
            if self.mode == 'jfit':
                I = Ij; L = torch.diag_embed(var.clamp(min=1e-6).sqrt())
            else:
                IB, LB, _ = self._pint(frames, head, feat, d)
                SB = LB @ LB.transpose(1, 2)
                NB = IB.sum(1); varNB = SB.sum((1, 2))
                S = Ij.sum(1)
                ok = S >= self.J['s_min']
                Sc = S.clamp(min=1e-3)
                f = Ij/Sc[:, None]
                Jm = (torch.eye(T, device=Ij.device)[None] - f[:, :, None])/Sc[:, None, None]       # J_ts = (delta_ts - f_t) / S
                Cf = Jm @ torch.diag_embed(var) @ Jm.transpose(1, 2)
                Sig = varNB[:, None, None]*f[:, :, None]*f[:, None, :] + NB.pow(2)[:, None, None]*Cf
                Sig = Sig + torch.eye(T, device=Sig.device)[None]*(1e-4*Sig.diagonal(dim1=1, dim2=2).mean(1).clamp(min=1.)[:, None, None])
                Lc, info = torch.linalg.cholesky_ex(Sig)
                ok = ok & (info == 0)
                I = torch.where(ok[:, None], f*NB[:, None], IB)
                L = torch.where(ok[:, None, None], Lc, LB)
                self.stats['n_fallback'] += int((~ok).sum())
        d['Ni'] = I; d['L'] = L
        d['sNi'] = (L*L).sum(-1).sqrt()
        d['bg_t'] = bg_t
        if self.pass2:
            d = self._pass2_prior(out, d)
        return d

    def _pass2_prior(self, outA, d):
        """pass 2 (module doc): p2_only flag and, with det_prior 'base', A's pattern-free prior (x, y, z, sx, sy, sz) of every row"""
        from simcode.solve.z_conditioning import link_pass1
        from simcode.v1net import decode_rules as DR
        rA = self.infer.window_rows(outA, self.raw_th, V1_CAND_PMIN, self.rule, self.rule_kw, model=self.A)
        if self.sscaleA is not None and len(rA['b']):
            rA = self.SS.apply(self.sscaleA, rA)
        j = link_pass1(rA['b'], rA['x'], rA['y'], d['b'], d['x'], d['y'], r=1.0)
        j = torch.as_tensor(j, device=d['x'].device)
        hit = j >= 0
        d['p2_only'] = (~hit).float()
        self.stats['n_p2_only'] = self.stats.get('n_p2_only', 0) + int((~hit).sum())
        if self.det_prior == 'net':
            return d
        if 'cov_xyz' in d or 'C' in d:
            raise NotImplementedError("det_prior 'base' with a full-covariance network / a coupling block")
        d['x_det'], d['y_det'] = d['x'], d['y']        # the pass-2 detection itself (the rows' x_det, y_det)
        G = DR.grid_from_v1net(outA, model=self.A)
        own = {k: G[k][d['b'], d['iy'], d['ix']] for k in ('x', 'y', 'z', 'sx', 'sy', 'sz', 'N')}
        if self.sscaleA is not None:      # the rescale's bins are A's own window photons
            own = self.SS.apply(self.sscaleA, dict(own, b=d['b']))
        jj = j.clamp(min=0)
        for k in ('x', 'y', 'z', 'sx', 'sy', 'sz'):
            d[k] = torch.where(hit, rA[k][jj].to(d[k].dtype) if len(rA['b']) else d[k], own[k].to(d[k].dtype))
        return d
