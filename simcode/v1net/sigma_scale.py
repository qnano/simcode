"""Per-photon-bin rescale of the sigmas of a V1NetI model (2026-11-25), fitted on held-out simulated scenes.

The base network's z uncertainty is too small (rms z-score ~2.3 on the m1809 SIM scenes). A model folder can carry a rescale json
(model.json key "v1net_sigma_scale"), applied to the network outputs of every detection before the pass-1 rows are formed
(processing/v1net_front.V1Front):
  {"bin": "N", "edges": [0, 200, ...] (window photons of the network, detected photons), "sz": [f_0, ...] (one factor per bin),
   optional "sx" / "sy" / "sNi" (same form), "fit": {...} (how it was fitted), "note": ...}
Factor of a detection = the factor of its bin (no interpolation). Only the keys present are applied.
Crowding (2026-11-25, optional): a key given as a 2-D list [photon bin][crowding bin] needs "crowd": {"var": "p_sum", "radius_px": r,
"edges": [...]}: the crowding of a detection = the sum of p of the OTHER detections of the same window (all rows of window_rows, p >=
the stored candidate p) within r px (crowd_sum); its bin selects the column. 1-D keys (the format before) are unchanged; a json
without 2-D keys gives bit-identical sigmas. The 2-D lateral factors (sx, sy) of the new design are fitted on GT-matched pass-1 rows of a
papersim movie (sigcal/scripts/prior_cal.py + fit_crowd_json below), as network A's position prior is ~2x too wide in crowded scenes
(z-score 0.46-0.67 on Dexp1-4, brainstorm_locs/FUNNEL.md section 3) while it is calibrated on the sparser training-recipe scenes.

Fit (python -m simcode.v1net.sigma_scale --model <v1net.pt> --live <args.json> --out <json>): scenes of simcode.v1net.sim6.Sim6 (the training
recipe, a seed not used in training, photon_label 'detected'), the pipeline's detection rule (infer.window_rows, default rule, p >= p_min),
one-to-one matching per window (Hungarian, sqrt((dxy / 250 nm)^2 + (dz / 500 nm)^2) <= 1, as v1net_m1809/scripts/sim_eval6.py), matched
emitters with true z in [zlo, zhi]; factor per bin = the 68.27 % quantile of |error / sigma| (robust sigma-equivalent of the z-score;
the rms z-score is reported next to it, before and after, on a second, independent set of scenes).
4Pi-SIMFLUX (2026-11-27): --live a 4Pi live args json (scene 'fourpi'): simcode.v1net.sim4pi.Sim4Pi6 scenes at 64 px, 128 nm pixels,
bins FOURPI_EDGES, true z in [-0.45, 0.45] um; the z-only calibration of the final design (--keys sz, the default)."""
import json, os
import numpy as np

KEYS = ('sx', 'sy', 'sz', 'sNi')
DEFAULT_EDGES = (0, 200, 400, 700, 1000, 1500, 2500, 1e9)
FOURPI_EDGES = (0, 400, 800, 1500, 2500, 4000, 6000, 1e9)        # 4Pi-SIMFLUX detection network: window photons of all four channels
DEFAULT_CROWD = dict(var='p_sum', radius_px=3.0, edges=[0, 0.25, 0.75, 1.5, 3.0, 1e9])


def load(spec):
    if isinstance(spec, dict): return spec
    return json.load(open(spec))


def factors(S, key, n):
    """factor per detection of key (tensor / array n = the bin variable)"""
    import torch
    e = torch.as_tensor(np.asarray(S['edges'], np.float64)[1:-1], dtype=n.dtype, device=n.device)
    f = torch.as_tensor(np.asarray(S[key], np.float64), dtype=n.dtype, device=n.device)
    return f[torch.bucketize(n, e, right=True)]


def crowd_sum(d, r, chunk=4096):
    """per detection: sum of p of the other detections of the same window (d['b']) within r px (torch)"""
    import torch
    b, x, y, p = d['b'], d['x'].float(), d['y'].float(), d['p'].float()
    out = torch.zeros_like(p)
    for c0 in range(0, len(b), chunk):
        sl = slice(c0, c0 + chunk)
        D2 = (x[sl, None] - x[None]) ** 2 + (y[sl, None] - y[None]) ** 2
        M = ((D2 <= r * r) & (b[sl, None] == b[None])).float()
        out[sl] = M @ p - p[sl]                       # minus itself (distance 0)
    return out


def is2d(S, k):
    return k in S and np.ndim(S[k]) == 2


def factors2d(S, key, n, cr):
    import torch
    e = torch.as_tensor(np.asarray(S['edges'], np.float64)[1:-1], dtype=n.dtype, device=n.device)
    ce = torch.as_tensor(np.asarray(S['crowd']['edges'], np.float64)[1:-1], dtype=n.dtype, device=n.device)
    f = torch.as_tensor(np.asarray(S[key], np.float64), dtype=n.dtype, device=n.device)
    return f[torch.bucketize(n, e, right=True), torch.bucketize(cr.to(n.dtype), ce, right=True)]


def apply(S, d):
    """d: window_rows dict (tensors) -> d with the sigmas of the keys in S rescaled (2-D keys: by photon bin and crowding bin)"""
    n = d[S.get('bin', 'N')].float()
    d = dict(d)
    cr = None
    if any(is2d(S, k) for k in KEYS):
        C = S['crowd']
        if C.get('var', 'p_sum') != 'p_sum': raise ValueError(f"sigma_scale crowd var {C.get('var')!r}: only 'p_sum'")
        cr = crowd_sum(d, float(C['radius_px']))
        d['crowd'] = cr
    if 'xyz_matrix' in S:
        if any(k in S for k in ('sx', 'sy', 'sz')):
            raise ValueError('xyz_matrix already calibrates all three position sigmas')
        import torch
        L = torch.linalg.cholesky(d['cov_xyz'])
        A = factors(S, 'xyz_matrix', n)
        corrected = L @ A
        d['cov_xyz'] = corrected @ corrected.mT
        d['sx'], d['sy'], d['sz'] = corrected.norm(dim=-1).unbind(-1)
    for k in KEYS:
        if k in S and d.get(k) is not None:
            f = factors2d(S, k, n, cr) if is2d(S, k) else factors(S, k, n)
            d[k] = d[k] * (f[:, None] if d[k].ndim == 2 else f)
    if 'cov_xyz' in d and any(k in S for k in ('sx', 'sy', 'sz')):
        import torch
        sd = torch.stack([d[k] for k in ('sx', 'sy', 'sz')], -1)
        scale = sd / d['cov_xyz'].diagonal(dim1=-2, dim2=-1).sqrt()
        d['cov_xyz'] = d['cov_xyz'] * scale[:, :, None] * scale[:, None, :]
    return d


def fit_crowd_json(base, tables, keys=('sx', 'sy'), nmin=200, note=''):
    """a sigma_scale json = base (its 1-D keys, e.g. sz, kept) + 2-D factors of `keys` from prior_cal tables (list over photon bins of
    lists over crowding bins of {n, q68_x, q68_y}; several movies' tables are pooled by n-weighted q68). Cells with < nmin matches take
    the factor of the nearest filled cell of the same photon bin (else of the same crowding bin, else 1)."""
    S = dict(base); T0 = tables[0]
    nb, nc = len(T0), len(T0[0])
    for k in keys:
        a = 'q68_' + k[1]
        F = np.full((nb, nc), np.nan); Nn = np.zeros((nb, nc))
        for T in tables:
            for i in range(nb):
                for j in range(nc):
                    c = T[i][j]
                    if c['n'] and np.isfinite(c[a]):
                        F[i, j] = np.nansum([F[i, j] * Nn[i, j] if np.isfinite(F[i, j]) else 0, c[a] * c['n']]) / (Nn[i, j] + c['n'])
                        Nn[i, j] += c['n']
        F[Nn < nmin] = np.nan
        for i in range(nb):
            g = np.isfinite(F[i])
            if g.any() and not g.all(): F[i, ~g] = np.interp(np.nonzero(~g)[0], np.nonzero(g)[0], F[i, g])
        for j in range(nc):
            g = np.isfinite(F[:, j])
            if g.any() and not g.all(): F[~g, j] = np.interp(np.nonzero(~g)[0], np.nonzero(g)[0], F[g, j])
        F[~np.isfinite(F)] = 1.0
        S[k] = F.round(4).tolist()
    S.setdefault('crowd', dict(DEFAULT_CROWD))
    if note: S['note_crowd'] = note
    return S


# ---------------------------------------------------------------------------------------------------- fit
def calibration_batches(source, nb, seed, dev, net, plain, label_min):
    if plain:
        from examples.baselines.decode_replay import packet
        from .train import packet_to_batch, plain_labels
        for q in source.packets(nb, seed=seed):
            frames, targets = packet_to_batch(packet(q, label_min), label_min, dev)
            yield frames, plain_labels(targets, net.param_names)
    else:
        from .sim4pi import Sim4Pi6
        for sc in source.scenes(nb, seed=seed):
            fr = sc['frames'] if isinstance(source, Sim4Pi6) else sc['frames'][:, source.mid*6:(source.mid+1)*6]
            f = fr.float().to(dev)
            # illumination scenes (a pattern-aware detection network, stage p2det): (frames, illumination input)
            yield ((f, source.illumination(sc).to(dev)) if getattr(source, 'illum', False) else f), source.labels(sc)


def _collect(net, S6, nb, seed, p_min, dev, plain=False, label_min=150., px_nm=108.33):
    import torch
    from scipy.optimize import linear_sum_assignment
    from simcode.v1net import infer
    PX = px_nm
    E = {k: [] for k in ('N', 'zt', 'Nt', 'ex', 'ey', 'ez', 'sx', 'sy', 'sz', 'eI', 'sI')}
    nwin = ngt = ndet = 0
    for f6, labels in calibration_batches(S6, nb, seed, dev, net, plain, label_min):
        lab = {k: v.cpu().numpy() for k, v in labels.items()}
        with torch.no_grad():
            d = infer.window_rows(net(*f6) if isinstance(f6, tuple) else net(f6), p_min=p_min, model=net, rule='v1' if plain else None,
                                  raw_th=.05 if plain else .1)
        if isinstance(f6, tuple):
            f6 = f6[0]
        d = {k: v.float().cpu().numpy() if hasattr(v, 'cpu') else v for k, v in d.items()}
        B = f6.shape[0]; nwin += B; ngt += len(lab['x']); ndet += len(d['x'])
        for w in range(B):
            gi = np.nonzero(lab['fov'] == w)[0]; ri = np.nonzero(d['b'] == w)[0]
            if not len(gi) or not len(ri): continue
            dxy = np.hypot(lab['x'][gi][:, None] - d['x'][ri][None], lab['y'][gi][:, None] - d['y'][ri][None]) * PX
            if plain:
                dxy = np.hypot(117.*(lab['x'][gi, None] - d['x'][None, ri]), 127.*(lab['y'][gi, None] - d['y'][None, ri]))
            dz = np.abs(lab['z'][gi][:, None] - d['z'][ri][None]) * 1e3
            c = np.sqrt((dxy / 250.) ** 2 + (dz / 500.) ** 2); c[c > 1] = 1e6
            a_, b_ = linear_sum_assignment(c); ok = c[a_, b_] < 1e5
            g, r = gi[a_[ok]], ri[b_[ok]]
            E['N'].append(d['N'][r]); E['zt'].append(lab['z'][g]); E['Nt'].append(lab['N'][g])
            E['ex'].append(d['x'][r] - lab['x'][g]); E['ey'].append(d['y'][r] - lab['y'][g]); E['ez'].append(d['z'][r] - lab['z'][g])
            for k in ('sx', 'sy', 'sz'): E[k].append(d[k][r])
            if 'cov_xyz' in d:
                E.setdefault('cov_xyz', []).append(d['cov_xyz'][r])
            if d.get('Ni') is not None:
                E['eI'].append(d['Ni'][r] - lab['Ni'][g]); E['sI'].append(d['sNi'][r])
            else:          # a base V1Net (no per-frame intensities): position sigmas only
                shape = (len(g), net.window)
                E['eI'].append(np.full(shape, np.nan)); E['sI'].append(np.ones(shape))
    E = {k: np.concatenate(v) for k, v in E.items()}
    E['_counts'] = dict(windows=nwin, gt=ngt, det=ndet, matched=int(len(E['N'])))
    return E


def _q68(z):
    return float(np.quantile(np.abs(z), 0.6827)) if len(z) else float('nan')


def _stats(E, S, edges, zr):
    """per bin: n, robust (q68) and rms z-scores of x, y, z, Ni, with the rescale S applied (None = raw)"""
    m0 = (E['zt'] >= zr[0]) & (E['zt'] <= zr[1])
    bins = np.clip(np.searchsorted(np.asarray(edges[1:-1]), E['N'], side='right'), 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = m0 & (bins == b)
        r = dict(bin=[edges[b], edges[b + 1]], n=int(m.sum()))
        for nm, e, s in (('x', E['ex'], E['sx']), ('y', E['ey'], E['sy']), ('z', E['ez'], E['sz']), ('Ni', E['eI'], E['sI'])):
            key = 's' + nm if nm != 'Ni' else 'sNi'
            f = 1.0 if (S is None or key not in S) else S[key][b]
            z = (e[m] / (s[m] * f)).ravel()
            r[f'q68_{nm}'] = _q68(z); r[f'rms_{nm}'] = float(np.sqrt(np.mean(z ** 2))) if len(z) else float('nan')
        out.append(r)
    m = m0
    tot = {}
    for nm, e, s in (('x', E['ex'], E['sx']), ('y', E['ey'], E['sy']), ('z', E['ez'], E['sz'])):
        key = 's' + nm
        f = 1.0 if (S is None or key not in S) else np.asarray(S[key])[bins[m]]
        z = e[m] / (s[m] * f)
        tot[f'q68_{nm}'] = _q68(z); tot[f'rms_{nm}'] = float(np.sqrt(np.mean(z ** 2)))
    return out, tot


def matrix_calibration(fit, check, edges, zr, method='rms'):
    """Fit and verify in whitened coordinates, with separate scenes for assessment.
    method 'rms' (default, the files before 2026-11-26): per photon bin the Cholesky factor of the second moment of the whitened
    errors (whitened rms 1). 'quantile' (robust, 2026-11-26): the same shape, scaled so that the 68.27 % quantile of the squared
    Mahalanobis radius of the fit set's errors equals the chi2(3) quantile (3.5267): the 1-sigma (68.3 %) ellipsoid holds 68.3 % of the
    errors also when they are heavy-tailed (the rms fit over-covers the core there). The check report then also has per-bin
    coverages at 1 and 2 sigma (per axis and ellipsoid) and whitened rms ('check_bins')."""
    from scipy.stats import chi2, norm
    if method not in ('rms', 'quantile'):
        raise ValueError(f"matrix calibration method {method!r}: 'rms' or 'quantile'")
    def residuals(e):
        use = (e['zt'] >= zr[0]) & (e['zt'] <= zr[1])
        bins = np.searchsorted(edges[1:-1], e['N'][use], side='right')
        cov = e['cov_xyz'][use].astype(np.float64)
        error = np.stack([e['e'+k][use] for k in 'xyz'], -1)
        white = np.linalg.solve(np.linalg.cholesky(cov), error[..., None])[..., 0]
        return bins, white

    bins, w = residuals(fit)
    if len(w) < 50:
        raise ValueError('matrix calibration needs at least 50 matched positions')
    q3 = chi2.ppf(chi2.cdf(1.0, 1), 3)              # 68.27 % quantile of chi2(3)
    factors = []
    for i in range(len(edges)-1):
        v = w[bins == i]
        if len(v) < 50:
            v = w
        A = np.linalg.cholesky(v.T @ v / len(v) + 1e-6*np.eye(3))
        if method == 'quantile':
            r2 = (np.linalg.solve(A, v.T)**2).sum(0)
            A = A * np.sqrt(np.quantile(r2, chi2.cdf(1.0, 1)) / q3)
        factors.append(A)
    bins, w = residuals(check)
    z = np.linalg.solve(np.asarray(factors)[bins], w[..., None])[..., 0]
    def report(v):
        return dict(n=len(v), rms=np.sqrt((v*v).mean(0)).tolist(), coverage=(abs(v)<=1).mean(0).tolist(),
                    marginal_pit=[np.histogram(u, bins=10, range=(0, 1))[0].tolist() for u in norm.cdf(v).T],
                    joint_pit=np.histogram(chi2.cdf((v*v).sum(1), 3), bins=10, range=(0, 1))[0].tolist())
    out = dict(before=report(w), after=report(z))
    if method != 'rms':
        def cov12(v):
            r2 = (v*v).sum(1)
            return dict(n=len(v), white_rms=np.sqrt((v*v).mean(0)).tolist() if len(v) else None,
                        cov1=(abs(v) <= 1).mean(0).tolist() if len(v) else None, cov2=(abs(v) <= 2).mean(0).tolist() if len(v) else None,
                        ellipsoid_1sigma=float((r2 <= q3).mean()) if len(v) else None,
                        ellipsoid_2sigma=float((r2 <= chi2.ppf(chi2.cdf(4.0, 1), 3)).mean()) if len(v) else None)
        out['method'] = method
        out['all'] = dict(before=cov12(w), after=cov12(z))
        out['check_bins'] = [dict(bin=[edges[i], edges[i+1]], before=cov12(w[bins == i]), after=cov12(z[bins == i])) for i in range(len(edges)-1)]
    return np.asarray(factors).tolist(), out


def main(argv=None):
    import argparse, torch
    ap = argparse.ArgumentParser(description='fit the per-photon-bin sigma rescale of a V1NetI model on held-out simulated scenes')
    ap.add_argument('--model', required=True, help='v1net.pt (v1net.json next to it)')
    ap.add_argument('--live', required=True, help='args.json of the training scenes (the run config "live")')
    ap.add_argument('--out', required=True)
    ap.add_argument('--keys', help='comma-separated factors; default sz for legacy models, xyz_matrix for full_xyz')
    ap.add_argument('--nb', type=int, default=150, help='batches of 16 windows per set (fit set + an independent check set)')
    ap.add_argument('--seed', type=int, default=777001, help='scene seed of the fit set (check set: seed + 1); not a training seed')
    ap.add_argument('--p_min', type=float, default=0.63, help='detections used: p >= p_min (the tables\' selection)')
    ap.add_argument('--zr', default=None, help='true-z range of the matched emitters (um); default 0,0.45 (4Pi scenes: -0.45,0.45)')
    ap.add_argument('--edges', default=None, help='comma-separated N-hat bin edges (default DEFAULT_EDGES; 4Pi scenes: FOURPI_EDGES)')
    ap.add_argument('--label_min', type=float, default=150.0)
    ap.add_argument('--matrix_fit', default='rms', choices=('rms', 'quantile'),
                    help="xyz_matrix: 'rms' (default, second moment) or 'quantile' (68.27 %% Mahalanobis-radius coverage; matrix_calibration)")
    a = ap.parse_args(argv)
    from simcode.util.proctitle import set_title; set_title('v1-sigscale')
    from simcode.v1net import infer
    from simcode.v1net.sim6 import Sim6
    dev = 'cuda'
    net, meta = infer.load_model(a.model, None, dev, allow_base=True)      # a base V1Net: x / y / z factors only (no sNi)
    plain = meta.get('scene') == 'plain'
    from .sim4pi import is_fourpi, Sim4Pi6
    fourpi = is_fourpi(a.live)
    if fourpi:     # 4Pi-SIMFLUX detection network (2026-11-27): the 4Pi scenes of the run's live args, 64 px (the training size)
        S6 = Sim4Pi6(a.live, a.seed, 16, size=64, halo=0, label_min=a.label_min, photon_label=meta.get('photon_label', 'detected'))
    elif plain:
        from examples.baselines.decode_replay import Live
        S6 = Live(a.live, a.seed, 16, size=40, halo=0)
    else:
        IL = meta.get('illumination') if meta.get('stage') == 'p2det' else None     # pattern-aware detection network: its illumination scenes
        S6 = Sim6(a.live, a.seed, 16, size=40, halo=0, label_min=a.label_min, photon_label=meta.get('photon_label', 'model'),
                  **(dict(illum=True, pert_model=IL['pert_model'], illum_mix=IL['illum_mix']) if IL else {}))
    zr = tuple(float(v) for v in (a.zr or ('-0.45,0.45' if fourpi else '0,0.45')).split(','))
    edges = [float(v) for v in a.edges.split(',')] if a.edges else list(FOURPI_EDGES if fourpi else DEFAULT_EDGES)
    pxn = 128.0 if fourpi else 108.33
    Ef = _collect(net, S6, a.nb, a.seed, a.p_min, dev, plain, a.label_min, pxn)
    Ec = _collect(net, S6, a.nb, a.seed + 1, a.p_min, dev, plain, a.label_min, pxn)
    default_key = 'xyz_matrix' if 'cov_xyz' in Ef else 'sz'
    keys = [k for k in (a.keys if a.keys is not None else default_key).split(',') if k]
    if 'xyz_matrix' in keys:
        if 'cov_xyz' not in Ef or any(k in keys for k in ('sx', 'sy', 'sz')):
            raise ValueError('xyz_matrix requires full_xyz and replaces sx, sy and sz')
        matrices, report = matrix_calibration(Ef, Ec, edges, zr, a.matrix_fit)
        S = dict(bin='N', edges=edges, xyz_matrix=matrices, check=report,
                 seeds=[a.seed, a.seed+1], counts_fit=Ef['_counts'], counts_check=Ec['_counts'])
        print('held-out position check', report)
        keys.remove('xyz_matrix')
    else:
        S = dict(bin='N', edges=edges)
    raw_f, _ = _stats(Ef, None, edges, zr)
    for k in keys:
        nm = k[1:] if k != 'sNi' else 'Ni'
        f = [r[f'q68_{nm}'] if r['n'] >= 50 else float('nan') for r in raw_f]
        f = np.asarray(f); good = np.isfinite(f)
        f = np.interp(np.arange(len(f)), np.nonzero(good)[0], f[good])          # bins with < 50 matches: the neighbouring factor
        S[k] = [float(v) for v in f]
    if 'xyz_matrix' in S:
        S['fit'] = dict(model=os.path.abspath(a.model), live=os.path.abspath(a.live), batches=a.nb, p_min=a.p_min,
                        z_range_um=list(zr), label_min=a.label_min, photon_label=meta.get('photon_label'))
        if a.matrix_fit != 'rms': S['fit']['matrix_fit'] = a.matrix_fit
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(S, f, indent=1)
        return
    before, tot_b = _stats(Ec, None, edges, zr); after, tot_a = _stats(Ec, S, edges, zr)
    S['fit'] = dict(model=os.path.abspath(a.model), live=os.path.abspath(a.live), seeds=[a.seed, a.seed + 1], batches=a.nb, p_min=a.p_min,
                    z_range_um=list(zr), label_min=a.label_min, photon_label=meta.get('photon_label'), counts_fit=Ef['_counts'], counts_check=Ec['_counts'],
                    rule='factor = 68.27 % quantile of |error / sigma| per bin of the network window photons N (fit set); check set = independent scenes',
                    check_before=before, check_after=after, check_total_before=tot_b, check_total_after=tot_a)
    S['note'] = ('per-photon-bin factors of the V1NetI sigmas (simcode/v1net/sigma_scale.py), applied at inference; bin variable N = the network\'s '
                 'window photons (detected photons); keys applied: ' + ', '.join(keys))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(S, open(a.out, 'w'), indent=1)
    print('factors', {k: np.round(S[k], 3).tolist() for k in keys})
    for nm in ('x', 'y', 'z'):
        print(f'{nm}: z-score (check set) q68 {tot_b["q68_" + nm]:.2f} -> {tot_a["q68_" + nm]:.2f}, rms {tot_b["rms_" + nm]:.2f} -> {tot_a["rms_" + nm]:.2f}')
    for b, c in zip(before, after):
        print(b['bin'], b['n'], ' '.join(f'{nm} {b["q68_" + nm]:.2f}/{b["rms_" + nm]:.2f}->{c["q68_" + nm]:.2f}/{c["rms_" + nm]:.2f}' for nm in ('x', 'y', 'z', 'Ni')))


if __name__ == '__main__':
    main()
