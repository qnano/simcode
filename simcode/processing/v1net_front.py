"""Pass-1 front-end of a detection-network model (simcode/v1net). Per 6-frame window (start every 3 frames) the detection network gives,
per detection (decode_rules 'merge'), x, y, z with sigmas, the window photons N and the background; the per-frame intensities N_i with
their covariance come from the read-out of the subclass (intensities(); processing/v1net_alt_front.V1AltFront: the joint intensity
solve). They are stored in the pass-1 chunk-file format, so that the pattern estimation, the brightness noise estimate, the explicit
pattern solve (position + modulation-enhanced precision) and the tables run on them:
  I = N_i, L = the read-out's Cholesky factor (default diag(sigma N_i)), C = 0 (no joint position / intensity covariance), x, y, sx, sy =
  the network's position (prior; the solve's prior centre), z, sz in px of the lateral pixel (z = (the network's height - the
  calibration's focus) / pixel size, relative to the focal plane), bz = 0, p = the merged probability, bg = the read-out's per-frame
  bg (default the network's window-sum background / 6), phot = sum(N_i); extra: N_net, sN_net (the network's own window total).
Photon convention: a read-out trained with photon_label 'detected' gives DETECTED photons (photoelectrons in the image), not the PSF-model
total (~V1_PHOT_RATIO x); the pattern estimation scales its photon constants accordingly.
Optional sigma rescale (model.json v1net_sigma_scale, simcode/v1net/sigma_scale.py): per-window-photon-bin factors of sx, sy, sz fitted
on held-out simulated scenes, applied to the network outputs before the rows are formed.
The final design has no pass 2 (processing/run_uncalibrated: the pass-2 files are the pass-1 solve).
"""
import time
import numpy as np, torch
from simcode.processing.common import region, CAND_PMIN

T = 6
V1_CAND_PMIN = 0.2    # v1net candidates stored from this (merged) p: the best merge threshold on dense SIM scenes (v1net_nms) is ~0.2,
                      # below the CAND_PMIN 0.3 of the other model types (unchanged)
V1_PHOT_RATIO = 0.70   # (2026-11-25) detected / model photons at the paper heights: a read-out with photon_label 'detected' gives the
                      # photons in the image, not the PSF-model total; the v4 PSF of 1809/2 collects 0.69-0.72 of it at
                      # the emitters' heights (papersim gen.json collected_p50 0.69 / 0.72); the pattern estimation's photon constants and min_phot
                      # are scaled by it (run_uncalibrated --phot_scale)


class V1Front:
    def __init__(self, weights, meta=None, dev='cuda', px_nm=108.33, rule=None, sigma_scale=None):
        """sigma_scale: json path / dict of simcode.v1net.sigma_scale (per-photon-bin factors of the network sigmas), None = none"""
        from simcode.v1net import infer, sigma_scale as SS
        self.net, self.meta = infer.load_model(weights, meta, dev)
        self.SS = SS; self.sscale = SS.load(sigma_scale) if sigma_scale else None
        self.infer, self.dev, self.px_nm = infer, dev, px_nm
        self.rule, self.rule_kw = infer.parse_rule(rule)        # detection rule (simcode.v1net.decode_rules; default merge)
        assert self.net.window == T
        unets = [getattr(self.net, k, None) for k in ('unet_shared', 'unet_combiner')]
        self.stride = max((2 ** len(u.encoders) for u in unets if u is not None), default=4)

    def intensities(self, frames, d, d_raw, ctx):
        """hook of the per-frame intensity read-out: frames [B, 6, S, S] (photons) of the batch, d = the rows (window_rows, sigmas
        rescaled), d_raw = before the sigma rescale, ctx: rn2 = the read-noise variance map of the region. Returns d with Ni [n, 6], sNi
        (marginal sds) and optionally L [n, 6, 6] (Cholesky of the full covariance; default diag(sNi)) and bg_t [n, 6] (per-frame bg per
        pixel; default the window bg / 6). processing/v1net_alt_front.py: the joint intensity solve."""
        raise NotImplementedError('V1Front.intensities: the per-frame read-out (processing/v1net_alt_front.V1AltFront)')

    @torch.no_grad()
    def run_chunk(self, movie, cal, f0, f1, crop=(5, 5, 110), margin=5, pad=12, batch=16, timing=None):
        dev = self.dev
        timing = timing if timing is not None else {}
        sync = (lambda: torch.cuda.synchronize()) if str(dev).startswith('cuda') else (lambda: None)
        X0, Y0, S = region(movie, crop, margin)
        if S % self.stride:
            raise ValueError(f'V1Net requires the sensor-clipped crop including margin to be divisible by {self.stride} (got {S} px)')
        own0, own1 = f0, min(f1, movie.n)
        l0 = max(f0 - pad, 0) // 6 * 6; l1 = min(own1 + pad, movie.n)
        t_ = time.time()
        mov = movie.read(l0, l1, Y0, X0, S)
        off = torch.tensor(cal['offset'][Y0:Y0 + S, X0:X0 + S], device=dev)
        frames = (torch.tensor(mov, device=dev) - off) * cal['gain']
        sync(); timing['read'] = timing.get('read', 0) + time.time() - t_
        F = frames.shape[0]
        starts = list(range(0, F - T + 1, T // 2))
        x0c, y0c, szc = crop
        zpx = 1e3 / cal.get('px_nm', self.px_nm)             # um -> px of the lateral pixel
        # the network's z is the emitter HEIGHT (um, the simulator's physical z); the rows' z is relative to the calibration's focal plane
        # (px), the contract of the other models' pass-1 rows (solve/z_conditioning, simulate/batches.z_px). Fix 2026-11-26 (review #1):
        # before, the height itself was exported (wrong by focus_um / px whenever the focus is not 0)
        zfocus = float(cal['focus'])
        rows = []
        ctx = dict(rn2=torch.tensor(cal['rn2'][Y0:Y0 + S, X0:X0 + S], device=dev), X0=X0, Y0=Y0)
        for bi in range(0, len(starts), batch):
            st = starts[bi:bi + batch]
            t_ = time.time()
            x = torch.stack([frames[s0:s0 + T] for s0 in st])
            if getattr(self, '_cache_a_maps', False):
                from simcode.v1net import patch_int as _PI
                out, _head, _feat = _PI.a_maps(getattr(self, 'A', self.net), x)
                ctx['_a_maps'] = (out, _head, _feat)
            else:
                out = self.net(x)
            d = self.infer.window_rows(out, V1_CAND_PMIN, self.rule, self.rule_kw, model=self.net)
            d_raw = d
            if self.sscale is not None: d = self.SS.apply(self.sscale, d)
            if len(d['b']): d = self.intensities(x, d, d_raw, ctx)
            sync(); timing['net'] = timing.get('net', 0) + time.time() - t_
            b = d['b']
            if len(b) == 0: continue
            I = d["Ni"]
            Ip = I.clamp(min=0)
            tc = (Ip * torch.arange(T, device=dev).float()[None]).sum(1) / Ip.sum(1).clamp(min=1e-3)
            ws = (torch.tensor(st, device=dev) + l0)[b]
            central = (tc >= T / 4 - 0.5) & (tc < 3 * T / 4 - 0.5)
            central |= (ws == l0) & (tc < T / 4 - 0.5)
            central |= (ws == l0 + starts[-1]) & (tc >= 3 * T / 4 - 0.5)
            gx, gy = d['x'] + X0, d['y'] + Y0
            inside = (gx >= x0c) & (gx < x0c + szc) & (gy >= y0c) & (gy < y0c + szc)
            fabs = ws.float() + tc
            out = central & inside & (fabs >= own0) & (fabs < own1)
            n = len(b); z0 = torch.zeros(n, device=dev)
            L = d['L'] if d.get('L') is not None else torch.diag_embed(d['sNi'])
            bgf = d['bg_t'].mean(1) if d.get('bg_t') is not None else d['bg'] / T
            r = dict(wstart=ws, x=gx, y=gy, sx=d['sx'], sy=d['sy'], z=(d['z'] - zfocus) * zpx, sz=d['sz'] * zpx, bzx=z0, bzy=z0, p=d['p'],
                     phot=I.sum(1), phot_t=I, I=I, sI=L.square().sum(-1).sqrt(), bg=bgf, L=L, C=torch.zeros(n, T, 2, device=dev),
                     out=out, tc=tc, frame=fabs, x_det=d.get('x_det', d['x']) + X0, y_det=d.get('y_det', d['y']) + Y0, N_net=d['N'], sN_net=d['sN'])
            if 'C' in d:
                r['C'] = d['C']
                r['sI'] = (L.square().sum(-1) + d['C'].square().sum(-1)).sqrt()
            if 'cov_xyz' in d:
                units = L.new_tensor([1., 1., zpx])
                cov = d['cov_xyz'] * units[:, None] * units[None, :]
                r['cov_xyz'] = cov
                # sz is the conditional SD in the chunk format; cov_xyz carries the marginals.
                lp = torch.linalg.cholesky(cov)
                r['sz'] = lp[:, 2, 2]
                slope = torch.linalg.solve_triangular(lp[:, :2, :2].mT, lp[:, 2, :2, None], upper=True)
                r['bzx'], r['bzy'] = slope[..., 0].unbind(1)
            rows.append({k_: v.float().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k_, v in r.items()})
        if rows:
            R = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
            R['wstart'] = R['wstart'].astype(np.int64)
        else:
            scalars = 'x y sx sy z sz bzx bzy p phot bg tc frame x_det y_det N_net sN_net'.split()
            R = {key: np.empty(0, np.float32) for key in scalars}
            for key, shape in dict(phot_t=(T,), I=(T,), sI=(T,), L=(T, T), C=(T, 2)).items():
                R[key] = np.empty((0, *shape), np.float32)
            if getattr(self.net, 'cov', None):
                R['cov_xyz'] = np.empty((0, 3, 3), np.float32)
            R.update(wstart=np.empty(0, np.int64), out=np.empty(0, bool))
        return R, dict(X0=X0, Y0=Y0, S=S, own=(own0, own1), loaded=(l0, l1))
