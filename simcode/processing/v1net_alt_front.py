"""Pass-1 front-end of a detection-network model: V1Front (the network gives the detections by the offset-aware merge rule, positions and
position sigmas with the per-photon-bin sigma rescale) + the per-frame intensities I_t, their covariance L and the per-frame bg of the
pass-1 rows from the joint intensity solve at the same detections.

The per-frame read-out (int.json "mode"):
  'jsolve'     model C (simcode.v1net.joint_learned.JointLearnedNet, the joint solve with learned weights): the detections with
               p >= the model's p_joint jointly (I_t, full 6 x 6 covariance L, per-frame bg_t at the detection); detections below p_joint:
               their own read-out with the learned weights and all joint-set emitters fixed at the solve (JointLearnedNet.own_readout),
               L = diag(sandwich sd). Config key "jsolve": the jsolve.pt (jsolve.json next to it); optional "solve": 'soft' (default,
               as trained) | 'nnls'. 'mean' templates only (the pass-1 front has no per-frame pattern angle).

Config (run_uncalibrated --v1net_int <json>, model.json key v1net_int): {"mode": "jsolve", "base" (A's v1net.pt: checked against the
model's network), "jsolve", "solve", "p_joint" (optional; default the model's), "allow_neg_trough" (the pattern stage)}. The read-outs
'pint' (patch intensity network), 'jfit' and 'jfit_pint' (fixed joint fit) were removed (docs/DESIGN_HISTORY.md).

"""
import json, os
import numpy as np, torch

from simcode.processing.v1net_front import V1Front, T, V1_CAND_PMIN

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
    return read_paths(filename, ('base', 'jsolve'))


class V1AltFront(V1Front):
    def __init__(self, weights, int_cfg, meta=None, dev='cuda', **kw):
        super().__init__(weights, meta, dev=dev, **kw)
        from simcode.v1net import patch_int as PI
        from simcode.v1net.infer import load_base
        C = alt_config(int_cfg) if isinstance(int_cfg, (str, os.PathLike)) else dict(int_cfg)
        self.cfg = C; self.mode = C['mode']; self.PI = PI
        if self.mode != 'jsolve':
            raise ValueError(f"v1net_int mode {self.mode!r}: 'jsolve' (the read-outs 'pint', 'jfit', 'jfit_pint' were removed, docs/DESIGN_HISTORY.md)")
        self.A, _ = load_base(C['base'], dev)
        # the model's detection network must be A (the joint solve's frozen base: same detections, positions, bg map)
        sa, sn = self.A.state_dict(), self.net.state_dict()
        for k in sa:
            if k.split('.')[0] in self.A.present_base_modules():
                if not torch.equal(sa[k].float(), sn[k].float()):
                    raise ValueError(f'v1net_int: base {C["base"]} differs from the model\'s detection network at {k}')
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
        self._cache_a_maps = True        # one forward of the detection network per batch (its maps feed the rows and the read-out)

    # ------------------------------------------------------------------------------------------------ read-out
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
        cached = ctx.pop('_a_maps', None) if isinstance(ctx, dict) else None
        out, head, feat = cached if cached is not None else PI.a_maps(self.A, frames)
        if self.stats['n_checked'] < 4:          # A's detections = the rows (same rule, p_min)
            rA = self.infer.window_rows(out, V1_CAND_PMIN, self.rule, self.rule_kw, model=self.A)
            if len(rA['b']) != len(d['b']) or float((rA['x'] - d['x']).abs().max()) > 1e-3:
                raise RuntimeError('v1net_int: A\'s detections differ from the rows')
            self.stats['n_checked'] += 1
        bgA = out[:, 0, 4]                       # A's window-sum background map
        self._bg_t0 = self.JL.a_bg_frames(self.A, out)     # A's per-frame bg maps (bg_frames 6 base) or None: the jsolve start
        n = len(d['b']); self.stats['n'] += n
        d = dict(d)
        I, L, bg_t = self._jsolve(frames, head, feat, bgA, d, d_raw, ctx['rn2'])
        d['Ni'] = I; d['L'] = L
        d['sNi'] = (L*L).sum(-1).sqrt()
        d['bg_t'] = bg_t
        return d
