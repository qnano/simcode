"""Unified widefield pass-1 front-end: DetectorNet (offset-aware candidate merging + optional per-photon-bin sigma_scale)
+ JointIntensitySolve (per-frame intensities I_t, full T x T covariance L, per-frame background bg_t).

Supports any window length T = net.window (any number of excitation pattern frames per cycle).
Config JSON (model.json key 'intensity' or legacy 'v1net_int'):
  {"mode": "intensity_solve", "base": <detector weights>, "intensity_solve": <intensity_solve.pt>, "p_joint": ..., "allow_neg_trough": ...}
  (legacy keys mode="jsolve" and "jsolve": <jsolve.pt> are also accepted)
"""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from simcode.processing.common import region

DET_CAND_PMIN = 0.2
PHOT_RATIO = 0.70          # detected / model photons at typical TIRF heights (scaled in pattern estimation)


def read_paths(filename, keys):
    """Preserve existing cwd-relative paths and resolve other paths beside the declaring JSON."""
    source = Path(filename)
    cfg = json.loads(source.read_text())
    for key in keys:
        if cfg.get(key):
            path = Path(cfg[key])
            local = source.parent / path
            cfg[key] = str((path if path.exists() else local).resolve())
    return cfg


def intensity_config(filename):
    """Read an intensity-solve config JSON, resolving 'base' and 'intensity_solve' (or legacy 'jsolve') paths."""
    return read_paths(filename, ('base', 'intensity_solve', 'jsolve'))


def intensity_weights_path(cfg):
    """Return the JointIntensitySolve weights path from an intensity config dict (accepts 'intensity_solve' or legacy 'jsolve')."""
    return cfg.get('intensity_solve') or cfg.get('jsolve')


def intensity_meta_path(weights):
    """Locate metadata JSON beside intensity-solve weights (<stem>.json, intensity_solve.json, or legacy jsolve.json)."""
    p = Path(weights)
    for cand in (p.with_suffix('.json'), p.parent / 'intensity_solve.json', p.parent / 'jsolve.json'):
        if cand.exists():
            return cand
    return p.parent / 'intensity_solve.json'


class WidefieldFront:
    """Single widefield pass-1 front-end combining DetectorNet and JointIntensitySolve for any window length T."""

    def __init__(self, weights, int_cfg=None, meta=None, dev='cuda', px_nm=108.33, rule=None, sigma_scale=None,
                 window_step=None):
        from simcode.detector import infer, sigma_scale as SS
        self.net, self.meta = infer.load_model(weights, meta, dev)
        self.SS = SS
        self.sscale = SS.load(sigma_scale) if sigma_scale else None
        self.infer, self.dev, self.px_nm = infer, dev, px_nm
        self.rule, self.rule_kw = infer.parse_rule(rule)
        self.T = int(self.net.window)
        self.window_step = int(window_step) if window_step is not None else max(1, self.T // 2)
        unets = [getattr(self.net, k, None) for k in ('unet_shared', 'unet_combiner')]
        self.stride = max((2 ** len(u.encoders) for u in unets if u is not None), default=4)

        self.cfg = None
        self.A = None
        self.C = None
        self.JFc = None
        self.stats = dict(n_unconverged=0, n=0, n_lowp=0, n_fallback=0, kappa_sum=0.0, kappa_n=0, n_checked=0)
        self._cache_a_maps = False

        if int_cfg is not None:
            from simcode.intensity_solve import templates as PI, widefield as JL
            from simcode.detector.infer import load_base
            C = intensity_config(int_cfg) if isinstance(int_cfg, (str, os.PathLike)) else dict(int_cfg)
            self.cfg = C
            self.mode = C.get('mode', 'intensity_solve')
            self.PI = PI
            if self.mode not in ('intensity_solve', 'jsolve'):
                raise ValueError(f"intensity config mode {self.mode!r}: only 'intensity_solve' (or legacy 'jsolve') is supported")
            self.A, _ = load_base(C['base'], dev)
            sa, sn = self.A.state_dict(), self.net.state_dict()
            for k in sa:
                if k.split('.')[0] in self.A.present_base_modules():
                    if not torch.equal(sa[k].float(), sn[k].float()):
                        raise ValueError(f'intensity config base {C["base"]} differs from detection network at {k}')
            w_path = intensity_weights_path(C)
            M = read_paths(intensity_meta_path(w_path), ('base', 'calib'))
            if M.get('psf_template', 'mean') != 'mean':
                raise ValueError("intensity config: only 'mean' PSF templates are supported")
            if os.path.abspath(M['base']) != os.path.abspath(C['base']):
                raise ValueError(f"intensity config: model base {M['base']} != {C['base']}")
            self.C = JL.JointIntensitySolve(**M['model']).to(dev)
            if self.C.T != self.T:
                raise ValueError(f'JointIntensitySolve T={self.C.T} != DetectorNet window={self.T}')
            self.C.load_state_dict(torch.load(w_path, map_location=dev))
            self.C.eval()
            self.JFc = self.C.make_fitter(M['calib'], S=self.C.S, bg_poly=self.C.K, n_irls0=self.C.n_irls0, device=dev)
            self.p_joint = float(C.get('p_joint', M['p_joint']))
            self.solve_mode = C.get('solve', 'soft')
            if self.solve_mode != 'soft':
                raise ValueError(f"intensity config solve {self.solve_mode!r}: only 'soft' is supported")
            self.JL = JL
            self._cache_a_maps = True

    def _solve_intensities(self, frames, head, feat, bgA, d, d_raw, rn2):
        n = len(d['b']); dev = frames.device; T = frames.shape[1]
        hi = d['p'] >= self.p_joint
        ih = torch.nonzero(hi)[:, 0]; il = torch.nonzero(~hi)[:, 0]
        I = torch.zeros(n, T, device=dev); L = torch.zeros(n, T, T, device=dev); bg_t = torch.zeros(n, T, device=dev)
        rn2b = rn2[None].expand(frames.shape[0], *rn2.shape)
        det = {k: d_raw[k][ih] for k in ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz')}
        o = self.C(frames, head, feat, bgA, det, self.JFc, rn2b, extra=True)
        self.stats['n_unconverged'] += o['n_unconverged']
        I[ih] = o['I'].float(); L[ih] = o['L'].float(); bg_t[ih] = o['bg_t'].float()
        if self.cfg.get('use_refined_z') and 'xyz' in o:
            d['z'] = d['z'].clone()
            d['z'][ih] = o['xyz'][:, 2].to(d['z'].dtype)
        if len(il):
            Io, vo = self.C.own_readout(o, frames, d['b'][il], d['x'][il], d['y'][il], d['z'][il], self.JFc)
            I[il] = Io; L[il] = torch.diag_embed(vo.clamp(min=1e-6).sqrt())
            _, _, H, W = frames.shape
            cx = torch.round(d['x'][il].float()).long().clamp(0, W - 1)
            cy = torch.round(d['y'][il].float()).long().clamp(0, H - 1)
            bg_t[il] = o['fitted_bg'][d['b'][il], :, cy, cx].float()
        self.stats['n_lowp'] += int(len(il))
        return I, L, bg_t

    @torch.no_grad()
    def intensities(self, frames, d, d_raw, ctx):
        """Per-frame intensity read-out from JointIntensitySolve (can be overridden in tests)."""
        if self.C is None:
            raise NotImplementedError('WidefieldFront requires int_cfg (JointIntensitySolve) unless intensities() is overridden')
        PI = self.PI
        cached = ctx.pop('_a_maps', None) if isinstance(ctx, dict) else None
        out, head, feat = cached if cached is not None else PI.a_maps(self.A, frames)
        if self.stats['n_checked'] < 4:
            rA = self.infer.window_rows(out, DET_CAND_PMIN, self.rule, self.rule_kw, model=self.A)
            if len(rA['b']) != len(d['b']) or float((rA['x'] - d['x']).abs().max()) > 1e-3:
                raise RuntimeError('intensity config: base detector rows differ from detection network')
            self.stats['n_checked'] += 1
        bgA = out[:, 0, 4]
        self.stats['n'] += len(d['b'])
        d = dict(d)
        I, L, bg_t = self._solve_intensities(frames, head, feat, bgA, d, d_raw, ctx['rn2'])
        d['Ni'] = I; d['L'] = L
        d['sNi'] = (L * L).sum(-1).sqrt()
        d['bg_t'] = bg_t
        return d

    @torch.no_grad()
    def run_chunk(self, movie, cal, f0, f1, crop=(5, 5, 110), margin=5, pad=None, batch=16, timing=None):
        dev = self.dev; T = self.T; step = self.window_step
        if pad is None:
            pad = 2 * T
        timing = timing if timing is not None else {}
        sync = (lambda: torch.cuda.synchronize()) if str(dev).startswith('cuda') else (lambda: None)
        X0, Y0, S = region(movie, crop, margin)
        if S % self.stride:
            raise ValueError(f'DetectorNet requires sensor-clipped crop including margin to be divisible by {self.stride} (got {S} px)')
        own0, own1 = f0, min(f1, movie.n)
        l0 = max(f0 - pad, 0) // T * T; l1 = min(own1 + pad, movie.n)
        t_ = time.time()
        mov = movie.read(l0, l1, Y0, X0, S)
        off = torch.tensor(cal['offset'][Y0:Y0 + S, X0:X0 + S], device=dev)
        frames = (torch.tensor(mov, device=dev) - off) * cal['gain']
        sync(); timing['read'] = timing.get('read', 0) + time.time() - t_
        F = frames.shape[0]
        starts = list(range(0, F - T + 1, step))
        x0c, y0c, szc = crop
        zpx = 1e3 / cal.get('px_nm', self.px_nm)
        zfocus = float(cal['focus'])
        tc_mid = 0.5 * (T - 1)
        tc_lo, tc_hi = tc_mid - 0.5 * step, tc_mid + 0.5 * step
        rows = []
        ctx = dict(rn2=torch.tensor(cal['rn2'][Y0:Y0 + S, X0:X0 + S], device=dev), X0=X0, Y0=Y0)
        t_net = time.time()
        for bi in range(0, len(starts), batch):
            st = starts[bi:bi + batch]
            x = torch.stack([frames[s0:s0 + T] for s0 in st])
            if self._cache_a_maps:
                from simcode.intensity_solve import templates as _PI
                out, _head, _feat = _PI.a_maps(getattr(self, 'A', self.net), x)
                ctx['_a_maps'] = (out, _head, _feat)
            else:
                out = self.net(x)
            d = self.infer.window_rows(out, DET_CAND_PMIN, self.rule, self.rule_kw, model=self.net)
            d_raw = d
            if self.sscale is not None:
                d = self.SS.apply(self.sscale, d)
            if len(d['b']):
                d = self.intensities(x, d, d_raw, ctx)
            b = d['b']
            if len(b) == 0:
                continue
            I = d['Ni']
            Ip = I.clamp(min=0)
            tc = (Ip * torch.arange(T, device=dev).float()[None]).sum(1) / Ip.sum(1).clamp(min=1e-3)
            ws = (torch.tensor(st, device=dev) + l0)[b]
            central = (tc >= tc_lo) & (tc < tc_hi)
            central |= (ws == l0) & (tc < tc_lo)
            central |= (ws == l0 + starts[-1]) & (tc >= tc_hi)
            gx, gy = d['x'] + X0, d['y'] + Y0
            inside = (gx >= x0c) & (gx < x0c + szc) & (gy >= y0c) & (gy < y0c + szc)
            fabs = ws.float() + tc
            out_m = central & inside & (fabs >= own0) & (fabs < own1)
            n = len(b); z0 = torch.zeros(n, device=dev)
            L = d['L'] if d.get('L') is not None else torch.diag_embed(d['sNi'])
            bgf = d['bg_t'].mean(1) if d.get('bg_t') is not None else d['bg'] / T
            r = dict(wstart=ws, x=gx, y=gy, sx=d['sx'], sy=d['sy'], z=(d['z'] - zfocus) * zpx, sz=d['sz'] * zpx, bzx=z0, bzy=z0, p=d['p'],
                     phot=I.sum(1), phot_t=I, I=I, sI=L.square().sum(-1).sqrt(), bg=bgf, L=L, C=torch.zeros(n, T, 2, device=dev),
                     out=out_m, tc=tc, frame=fabs, x_det=d.get('x_det', d['x']) + X0, y_det=d.get('y_det', d['y']) + Y0,
                     N_net=d['N'], sN_net=d['sN'])
            if 'C' in d:
                r['C'] = d['C']
                r['sI'] = (L.square().sum(-1) + d['C'].square().sum(-1)).sqrt()
            rows.append({k_: v.float() if v.is_floating_point() else v for k_, v in r.items()})
        if rows:
            R = {key: torch.cat([r[key] for r in rows]).cpu().numpy() for key in rows[0]}
            R['wstart'] = R['wstart'].astype(np.int64)
        else:
            scalars = 'x y sx sy z sz bzx bzy p phot bg tc frame x_det y_det N_net sN_net'.split()
            R = {key: np.empty(0, np.float32) for key in scalars}
            for key, shape in dict(phot_t=(T,), I=(T,), sI=(T,), L=(T, T), C=(T, 2)).items():
                R[key] = np.empty((0, *shape), np.float32)
            R.update(wstart=np.empty(0, np.int64), out=np.empty(0, bool))
        sync(); timing['net'] = timing.get('net', 0) + time.time() - t_net
        return R, dict(X0=X0, Y0=Y0, S=S, own=(own0, own1), loaded=(l0, l1))
