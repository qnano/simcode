"""PSF v3 of the Tubulin-A647-3D challenge movie: a refinement of the bead Catmull-Rom spline that keeps its z axis.
Steps (work dir --work, default out/plain_smlm/psf_v3):

  beads     per-bead residuals of the averaged bead spline in the bead stack (bead_fit_data.npz of the bead
            calibration): residual second moments (width x / y, ellipticity) per bead vs z, the per-bead z bias of a
            z-free fit of every plane, the bead positions in the movie frame
  field     field dependence with the bead spline on track samples: per sample the heldout_tracks fit (x, y, z, I per
            frame, bg), NLL / chi2 per px, residual second moments (dMxx, dMyy, dMxy in px^2 of the fitted model at the
            fitted position, windowed r <= 6 px) and the data's own moments; tables on 3 x 3 / 5 x 5 grids of the field
            (2 .. 322 x 2 .. 269 px) and in z bins
  refine    in-situ knot refinement of the bead spline (torch_psf fit_free_knots with a localizer hook) in the modes
            --zmode free (z free, as v1/v2), frozen (z of every training frame held at its bead-spline z), window (z free
            within +- --zwin um of it), with optional anchors (--lam_ref knot prior towards the bead spline, --lam_s
            smoothness, --lam_mom z-moment anchor (centroid / second moments of every knot plane held to the bead
            spline's); --field: per-tile knot offsets (see refine)
  heldout   held-out NLL on the SAME cb1 samples as psf/insitu (select salt 1, 6000) for a list of PSFs, z free (multi-start)
            and z fixed at the bead-spline z (paired differences vs the first PSF, runaway exclusion as insitu.py)
  axial     axial checks on the held-out fits: z correlation / slope vs the bead spline z, height distribution
  (the ruler: insitu.py ruler with --work psf/insitu and --psfs ... spline:<zip>)
"""
import argparse, json, math, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import insitu as IS                                           # noqa: E402  (same camera / track conventions)

WORK = '/mnt/data/dmdsf/simcode2_out/plain_smlm/psf_v3'
INS = '/mnt/data/dmdsf/simcode2_out/plain_smlm/psf/insitu'
T3D = '/mnt/data/SMLM_challenge/Tubulin-A647-3D'
BEAD_PT = T3D + '/locs/calib/psf_spline.pt'
ROI_X0, ROI_Y0 = 103, 230                                     # movie ROI on the 512 x 512 chip (MicroManager metadata)
FIELD = (2.0, 2.0, 322.0, 269.0)


def log_to(path):
    return IS.log_to(path)


def bead_spline(R, dev='cuda'):
    from simcode.plain.psf import load_psf
    return load_psf(BEAD_PT, R, dev)


def load_tracks(n, parity, salt, dev='cuda'):
    from simcode.pipeline import psf_fit
    D = dict(np.load(INS + '/tracks/tracks.npz'))
    sel = psf_fit.select(D, n, parity, 16, salt)
    tr, _ = IS.tracks_single(D, sel, dev)
    return D, sel, tr


def fit_tracks_frozen(tr, psf, zmax, iters=300):
    """heldout_tracks with the PSF on heights 0 .. zmax (ZShift of a stage-z spline)"""
    from simcode.psf import heldout_tracks
    return heldout_tracks(tr, psf, readnoise_e=IS.RN_ADU * IS.G_EFF, zmax_um=zmax, refit_psfs=psf,
                          z_starts_um=tuple(f * zmax for f in (0.15, 0.35, 0.55, 0.75, 0.9)), iters=iters)


@torch.no_grad()
def residual_moments(tr, psf, h, rwin=6.0, batch=2000):
    """per sample: residual moments (data - model) and data moments (data - bg), both / sum of I, about the fitted
    position, pixels within rwin px; returns dict of numpy [B]"""
    B, T, R = tr.rois.shape[:3]
    c = (R - 1) / 2
    yy, xx = torch.meshgrid(torch.arange(R, device=tr.rois.device, dtype=torch.float32),
                            torch.arange(R, device=tr.rois.device, dtype=torch.float32), indexing='ij')
    xy = torch.tensor(h['xy'], device=tr.rois.device); z = torch.tensor(h['z'], device=tr.rois.device)
    I = torch.tensor(h['I'], device=tr.rois.device); bg = torch.tensor(h['bg'], device=tr.rois.device)[:, :1]
    out = {k: [] for k in ('rxx', 'ryy', 'rxy', 'rx', 'ry', 'r0', 'dxx', 'dyy', 'mxx', 'myy')}
    for s in range(0, B, batch):
        sl = slice(s, s + batch)
        pos = torch.cat([xy[sl], z[sl, None]], 1)
        g = psf.render(pos)                                        # [b, R, R]
        mk = tr.mask[sl].float()
        mu = I[sl, :, None, None] * g[:, None] + bg[sl, :, None, None]
        d = tr.rois[sl]
        res = ((d - mu) * mk[..., None, None]).sum(1)              # [b, R, R]
        dat = ((d - bg[sl, :, None, None]) * mk[..., None, None]).sum(1)
        mod = (I[sl, :, None, None] * g[:, None] * mk[..., None, None]).sum(1)
        S = (I[sl] * mk).sum(1).clamp_min(1.0)
        dx = xx[None] - (c + xy[sl, 0, None, None]); dy = yy[None] - (c + xy[sl, 1, None, None])
        w = ((dx ** 2 + dy ** 2) <= rwin ** 2).float()
        m = lambda a, f: (a * f * w).flatten(1).sum(1) / S
        out['rxx'].append(m(res, dx ** 2)); out['ryy'].append(m(res, dy ** 2)); out['rxy'].append(m(res, dx * dy))
        out['rx'].append(m(res, dx)); out['ry'].append(m(res, dy)); out['r0'].append(m(res, 1.0))
        out['dxx'].append(m(dat, dx ** 2)); out['dyy'].append(m(dat, dy ** 2))
        out['mxx'].append(m(mod, dx ** 2)); out['myy'].append(m(mod, dy ** 2))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def grid_index(X, Y, n, field=FIELD):
    x0, y0, x1, y1 = field
    ix = np.clip(((X - x0) / (x1 - x0) * n).astype(int), 0, n - 1)
    iy = np.clip(((Y - y0) / (y1 - y0) * n).astype(int), 0, n - 1)
    return iy * n + ix


# ------------------------------------------------------------------------------------------------ step 1: beads
def st_beads(a):
    """per-bead residuals of the averaged bead spline in the bead stack"""
    from torch_psf.fit import localize
    d = a.work + '/beads'; os.makedirs(d, exist_ok=True); log = log_to(d + '/beads.log')
    B = np.load(T3D + '/locs/calib/bead_fit_data.npz')
    J = json.load(open(T3D + '/locs/calib/bead_fit.json'))
    import ast
    beads = J['beads_used'] if isinstance(J['beads_used'], list) else ast.literal_eval(J['beads_used'])
    dat, mu, z, bid, th = (B[k] for k in ('d', 'mu', 'z', 'bid', 'th'))
    P = dat.shape[-1]; c = (P - 1) / 2
    yy, xx = np.mgrid[0:P, 0:P].astype(np.float64)
    res = {}
    spl = bead_spline(P)
    dt = torch.tensor(dat, device='cuda')
    # z-free fit of every plane (x, y, I, bg free; started at the true z and multi-start)
    th0 = torch.tensor(th, device='cuda').float()
    thf, _ = localize(spl, dt, th0, iters=30)
    zfit = thf[:, 2].cpu().numpy()
    rows = []
    for b in range(int(bid.max()) + 1):
        m = bid == b
        xb, yb = beads[b]['x'] - ROI_X0, beads[b]['y'] - ROI_Y0
        I = th[m, 3]; bgv = th[m, 4]
        x0 = c + th[m, 0]; y0 = c + th[m, 1]
        dx = xx[None] - x0[:, None, None]; dy = yy[None] - y0[:, None, None]
        w = (dx ** 2 + dy ** 2) <= 6.0 ** 2
        r = dat[m] - mu[m]; dd = dat[m] - bgv[:, None, None]
        f = lambda a_, g: (a_ * g * w).reshape(len(I), -1).sum(1) / I
        rxx, ryy = f(r, dx ** 2), f(r, dy ** 2); mxx, myy = f(dd, dx ** 2), f(dd, dy ** 2)
        zb = z[m]
        for lo, hi in ((-0.6, -0.3), (-0.3, 0.0), (0.0, 0.3), (0.3, 0.6)):
            k = (zb >= lo) & (zb < hi)
            rows.append(dict(bead=b, x_movie=xb, y_movie=yb, zc_stage=beads[b]['zc'], zbin=f'{lo:+.1f}..{hi:+.1f}',
                             rxx=float(rxx[k].mean()), ryy=float(ryy[k].mean()), ell=float((rxx - ryy)[k].mean()),
                             size=float((rxx + ryy)[k].mean()), mxx=float(mxx[k].mean()), myy=float(myy[k].mean()),
                             zbias_nm=float(np.median(zfit[m][k] - zb[k]) * 1000), zsd_nm=float(np.std(zfit[m][k] - zb[k]) * 1000)))
    for r_ in rows: log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()}))
    json.dump(dict(rows=rows), open(d + '/beads.json', 'w'), indent=1)
    np.savez(d + '/beads_zfit.npz', zfit=zfit, z=z, bid=bid)


# ------------------------------------------------------------------------------------------------ bead stack refit
def bead_data(dev='cuda'):
    """the bead calibration's frames (bead_fit_data.npz: 7 beads x 180 planes, 23 x 23 px, data transformed with the
    calibration's noise model var = a + b mu to Poisson-like units), z of each frame relative to its bead's focus (the
    Catmull-Rom fit's dz_b), bead id, the CR fit's theta"""
    B = np.load(T3D + '/locs/calib/bead_fit_data.npz')
    t = lambda k, dt=torch.float32: torch.tensor(B[k], device=dev, dtype=dt)
    return t('d'), t('th')[:, 2].clone(), t('bid', torch.long), t('th')


def new_bead_spline(kind, S, dev='cuda'):
    from torch_psf.spline import SplinePSF
    kw = dict(kernel='catmull', integrated=False) if kind == 'cr' else dict(kernel='bspline', integrated=True)
    return SplinePSF(23, (-0.8, 0.8), oversample=S, dz_um=0.05, zpad=4, xy_limit=1.0, device=dev, **kw, backend='sep')


def init_from_data(spl, d, z, bid, th, beads):
    """leak-free starting knots: per knot plane the mean of the (bg-subtracted, photon-normalised) frames of the given
    beads within +-25 nm (nearest planes beyond the data), interpolated to the knot positions (cubic, zero outside the
    23 px patch); B-spline coefficients prefiltered"""
    from scipy.ndimage import map_coordinates
    from torch_psf.spline import bspline_prefilter
    sel = torch.isin(bid, torch.tensor(beads, device=d.device))
    dd = ((d - th[:, 4, None, None]) / th[:, 3, None, None])[sel].cpu().numpy(); zz = z[sel].cpu().numpy()
    zk = spl.zs.cpu().numpy()
    u = spl.u0 + np.arange(spl.nu) / spl.S + 11.0            # knot positions in patch px (patch centre 11)
    U, V = np.meshgrid(u, u)
    K = np.zeros((spl.nz, spl.nv, spl.nu))
    for k, zc in enumerate(zk):
        m = np.abs(zz - zc) < 0.026
        if m.sum() == 0: m = np.abs(zz - zc) <= np.abs(zz - zc).min() + 1e-6
        img = dd[m].mean(0)
        K[k] = map_coordinates(img, [V, U], order=3, mode='constant', cval=0.0)
    K = torch.tensor(K, device=d.device, dtype=torch.float32)
    if spl.kernel == 'bspline':
        K = bspline_prefilter(K.double()).float()
    return K


def bead_normalize(spl, K):
    """pedestal on the border ring of the 23 px patch set to 0 (degenerate with the free bg), every plane scaled so
    that the PSF at x = y = 0 sums to 1 over the patch (as the Catmull-Rom calibration)"""
    u = spl.u0 + torch.arange(spl.nu, device=K.device, dtype=torch.float32) / spl.S
    r = torch.maximum(u.abs()[None, :], u.abs()[:, None])
    ring = (r >= 10.5) & (r <= 11.5)
    K = K - K[:, ring].mean(1)[:, None, None]
    z = spl.zs.float().clamp(spl.z0 + spl.hz, spl.z0 + (spl.nz - 2) * spl.hz - 1e-4)
    s = spl.render_splines(torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], 1), knots=K).sum((1, 2))
    return K / s[:, None, None].clamp_min(1e-12)


def bead_theta_fit(spl, d, z, bid, nb, dz, th, iters=10):
    from torch_psf.fit import localize
    zz = z - dz[bid]
    th = th.clone(); th[:, 2] = zz
    th, _ = localize(spl, d, th, iters=iters, fixed=(2,))
    w = (zz.abs() < 0.5).float()
    xy = torch.zeros(nb, 2, device=d.device).index_add_(0, bid, th[:, :2] * w[:, None]) / \
        torch.zeros(nb, device=d.device).index_add_(0, bid, w)[:, None].clamp_min(1)
    th[:, :2] = xy[bid]
    return localize(spl, d, th, iters=iters, fixed=(0, 1, 2))


def bead_refine_dz(spl, d, z, bid, nb, dz, th, span=0.04, n=9, gauge=True):
    from torch_psf.fit import localize
    grid = torch.linspace(-span, span, n, device=d.device)
    tot = torch.zeros(nb, n, device=d.device)
    for j, g in enumerate(grid):
        t = th.clone(); t[:, 2] = z - dz[bid] - g
        t, nll = localize(spl, d, t, iters=6, fixed=(0, 1, 2))
        tot[:, j] = torch.zeros(nb, device=d.device).index_add_(0, bid, nll)
    j = tot.argmin(1).clamp(1, n - 2)
    a_, b_, c_ = (tot.gather(1, (j + o)[:, None])[:, 0] for o in (-1, 0, 1))
    den = a_ - 2 * b_ + c_
    sh = torch.where(den > 0, 0.5 * (a_ - c_) / den, torch.zeros_like(den)).clamp(-1, 1)
    step = grid[j] + sh * (grid[1] - grid[0])
    if gauge: step = step - step.mean()
    return dz + step


def bead_fit_spline(kind, S, lam, d, z, bid, th0, beads, outer=14, log=None):
    """free-knot bead-stack spline of the given kind on the listed beads (the Catmull-Rom calibration's procedure:
    x / y shared per bead, z = stage z - dz_b fixed, I / bg per frame, dz_b refined at outer 2, 5, 8, 11 with the mean
    held; L-BFGS on the knots with the Poisson NLL + lam * weighted squared second differences; normalisation)"""
    from torch_psf.fit import poisson_nll
    spl = new_bead_spline(kind, S, d.device)
    sel = torch.isin(bid, torch.tensor(beads, device=d.device))
    remap = torch.full((int(bid.max()) + 1,), -1, device=d.device, dtype=torch.long)
    remap[torch.tensor(beads, device=d.device)] = torch.arange(len(beads), device=d.device)
    dd, zz0, bb, th = d[sel], z[sel], remap[bid[sel]], th0[sel].clone()
    nb = len(beads)
    K = bead_normalize(spl, init_from_data(spl, d, z, bid, th0, beads))
    wsm = 1.0 / (K.abs() + 1e-4)
    dz = torch.zeros(nb, device=d.device)
    for o in range(outer):
        spl.knots = K
        th, nll = bead_theta_fit(spl, dd, zz0, bb, nb, dz, th)
        if o in (2, 5, 8, 11):
            dz = bead_refine_dz(spl, dd, zz0, bb, nb, dz, th)
            th, nll = bead_theta_fit(spl, dd, zz0, bb, nb, dz, th)
        ks = float(K.abs().max())
        Up = (K / ks).clone().requires_grad_(True)
        opt = torch.optim.LBFGS([Up], max_iter=12, history_size=10, line_search_fn='strong_wolfe')
        tt = th.clone()

        def closure():
            opt.zero_grad()
            Kp = Up * ks
            mu = tt[:, 3, None, None] * spl.render_splines(tt[:, :3], knots=Kp) + tt[:, 4, None, None]
            l = poisson_nll(dd, mu).sum()
            if lam > 0:
                a_ = Kp[2:] - 2 * Kp[1:-1] + Kp[:-2]; b_ = Kp[:, 2:] - 2 * Kp[:, 1:-1] + Kp[:, :-2]; c_ = Kp[:, :, 2:] - 2 * Kp[:, :, 1:-1] + Kp[:, :, :-2]
                l = l + lam * ((wsm[1:-1] * a_ ** 2).sum() + (wsm[:, 1:-1] * b_ ** 2).sum() + (wsm[:, :, 1:-1] * c_ ** 2).sum())
            l.backward()
            return l
        l = opt.step(closure)
        K = bead_normalize(spl, (Up * ks).detach())
        if log: log(f'   {kind} S{S} lam {lam:g} outer {o}: loss {float(l):.6e} nll {float(nll.sum()):.6e}')
    spl.knots = K
    th, nll = bead_theta_fit(spl, dd, zz0, bb, nb, dz, th)
    return spl, K, dz, th


@torch.no_grad()
def bead_heldout(spl, d, z, iters_dz=3):
    """one held-out bead with a fixed spline: x, y, I, bg and its focus offset dz (grid search); chi2 / px, Poisson
    deviance / px; z-free localization errors (frames with |z| < 0.6 um)"""
    from torch_psf.fit import localize
    b0 = torch.zeros(len(d), dtype=torch.long, device=d.device)
    bg = d.flatten(1).quantile(0.1, 1); I = (d.flatten(1).sum(1) - bg * d[0].numel()).clamp_min(100)
    th = torch.stack([torch.zeros_like(I), torch.zeros_like(I), z, I, bg], 1)
    dz = torch.zeros(1, device=d.device)
    th, _ = bead_theta_fit(spl, d, z, b0, 1, dz, th)
    for _ in range(iters_dz):
        grid = torch.linspace(-0.05, 0.05, 11, device=d.device); tot = torch.zeros(11, device=d.device)
        for j, g in enumerate(grid):
            t = th.clone(); t[:, 2] = z - dz[0] - g
            t, nll = localize(spl, d, t, iters=6, fixed=(0, 1, 2)); tot[j] = nll.sum()
        dz = dz + grid[tot.argmin()]
        th, _ = bead_theta_fit(spl, d, z, b0, 1, dz, th)
    mu = (th[:, 3, None, None] * spl.render(th[:, :3]) + th[:, 4, None, None]).clamp_min(1e-6)
    c2 = ((d - mu) ** 2 / mu).flatten(1).mean(1)
    dev_ = 2 * (torch.where(d > 0, d * torch.log(d.clamp_min(1e-9) / mu), torch.zeros_like(d)) - (d - mu)).flatten(1).mean(1)
    ztrue = z - dz[0]
    thf, _ = localize(spl, d, th, iters=30)
    m = ztrue.abs() < 0.6
    ez = (thf[:, 2] - ztrue)[m] * 1000
    return dict(chi2=float(c2.mean()), dev=float(dev_.mean()), z_rmse_nm=float(ez.pow(2).mean().sqrt()),
                z_bias_max_nm=float(ez.abs().max()), dz_nm=float(dz[0]) * 1000)


def st_beadfit(a):
    """bead-stack spline refits: Catmull-Rom (pixel values) vs integrated cubic B-spline (point density) at 2 / 4
    knots per px; leave-one-bead-out over the 7 beads for a list of roughness weights; then the full fit at the chosen
    weight (lowest mean held-out deviance) written as a psf.zip with the bead spline's camera / acquisition blocks"""
    ap = argparse.ArgumentParser()
    ap.add_argument('--kinds', default='cr:2,int:2,int:4')
    ap.add_argument('--lams', default='1e4,1e5,1e6')
    ap.add_argument('--lams4', default='', help='weights for S = 4 (default: --lams)')
    ap.add_argument('--outer', type=int, default=14)
    o = ap.parse_args(a.rest)
    d_ = a.work + '/beadfit'; os.makedirs(d_, exist_ok=True); log = log_to(d_ + f'/{a.name}.log')
    d, z, bid, th = bead_data()
    nb = int(bid.max()) + 1
    res = {}
    for ks in o.kinds.split(','):
        kind, S = ks.split(':'); S = int(S)
        lams = [float(v) for v in ((o.lams4 or o.lams) if S == 4 else o.lams).split(',')]
        for lam in lams:
            rows = []
            t0 = time.time()
            for h in range(nb):
                keep = [i for i in range(nb) if i != h]
                spl, K, dz, _ = bead_fit_spline(kind, S, lam, d, z, bid, th, keep, o.outer)
                hs = bid == h
                rows.append(bead_heldout(spl, d[hs], z[hs]))
            key = f'{kind}_S{S}_lam{lam:g}'
            res[key] = dict(kind=kind, S=S, lam=lam, beads=rows, chi2=float(np.mean([r['chi2'] for r in rows])),
                            dev=float(np.mean([r['dev'] for r in rows])), z_rmse_nm=float(np.mean([r['z_rmse_nm'] for r in rows])))
            log(key, json.dumps({k: v for k, v in res[key].items() if k != 'beads'}), 'chi2 per bead',
                [round(r['chi2'], 3) for r in rows], 'dev per bead', [round(r['dev'], 3) for r in rows], f'{time.time() - t0:.0f} s')
            json.dump(res, open(d_ + f'/{a.name}.json', 'w'), indent=1)
    # full fits at the best weight per kind
    from simcode import psf as spsf
    from simcode.plain.psf import read_meta
    meta = read_meta(a.work + '/../psf/tub3d_bead.psf.zip')
    for ks in o.kinds.split(','):
        kind, S = ks.split(':'); S = int(S)
        cand = {k: v for k, v in res.items() if v['kind'] == kind and v['S'] == S}
        best = min(cand, key=lambda k: cand[k]['dev'])
        spl, K, dz, thf = bead_fit_spline(kind, S, cand[best]['lam'], d, z, bid, th, list(range(nb)), o.outer, log=log)
        out = d_ + f'/bead_{kind}_S{S}.psf.zip'
        cam = meta['camera']
        spsf.save_zip(out, spl, camera=spsf.Camera(**{k: cam[k] for k in ('gain_e_per_adu', 'offset_adu', 'readnoise_e', 'type', 'excess_noise')}),
                      provenance=dict(source=T3D + '/locs/calib/bead_fit_data.npz', note=f'bead z-stack refit ({kind}, {S} knots / px, lam {cand[best]["lam"]:g}, '
                                      f'LOBO-chosen; 7 beads, z = stage z relative to each bead focus, dz_b refined with the mean held)', lobo=cand[best]['dev']),
                      acquisition=meta['acquisition'])
        log('written', out, 'lam', cand[best]['lam'], 'dz_b (nm)', (dz.cpu().numpy() * 1000).round(1).tolist())


# ------------------------------------------------------------------------------------------------ step 1: field
def st_field(a):
    from simcode.psf import paired_nll
    d = a.work + '/field'; os.makedirs(d, exist_ok=True); log = log_to(d + f'/{a.name}.log')
    D, sel, tr = load_tracks(a.nsamples, None if a.parity < 0 else a.parity, a.salt)
    R = tr.rois.shape[-1]
    psf = IS.ZShift(bead_spline(R), 0.8)
    t0 = time.time()
    h = fit_tracks_frozen(tr, psf, 1.6, a.iters)
    log(f'{len(sel)} samples fitted, {time.time() - t0:.0f} s, nll/px {h["nll_per_px"]:.5f}')
    mom = residual_moments(tr, psf, h)
    c = (R - 1) / 2
    X = tr.corner[:, 0].cpu().numpy() + c + h['xy'][:, 0]; Y = tr.corner[:, 1].cpu().numpy() + c + h['xy'][:, 1]
    npx = tr.mask.sum(1).cpu().numpy() * R * R
    lim = (np.abs(h['xy']).max(1) > (R - 1) / 2 - 1) | (h['z'] < 0.016) | (h['z'] > 1.584)
    np.savez(d + f'/{a.name}.npz', sel=sel, X=X, Y=Y, z=h['z'] - 0.8, nll=h['nll'], chi2=h['chi2'], npx=npx, I=h['I'], bg=h['bg'],
             xy=h['xy'], lim=lim, **mom)
    log(f'saved {d}/{a.name}.npz')


def st_fieldtab(a):
    """tables of the field step's npz"""
    d = a.work + '/field'; log = log_to(d + f'/{a.name}_tab.log')
    F = dict(np.load(d + f'/{a.name}.npz'))
    ok = ~F['lim']
    z = F['z']; photons = F['I'].sum(1)
    out = {}
    for n in (3, 5):
        g = grid_index(F['X'], F['Y'], n)
        rows = []
        for zl, zh in ((-0.6, -0.2), (-0.2, 0.2), (0.2, 0.6), (-0.8, 0.8)):
            for k in range(n * n):
                m = ok & (g == k) & (z >= zl) & (z < zh)
                if m.sum() < 20: continue
                se = lambda v: float(v[m].std() / np.sqrt(m.sum()))
                rows.append(dict(cell=k, ix=k % n, iy=k // n, zbin=f'{zl:+.1f}..{zh:+.1f}', n=int(m.sum()),
                                 z_med_nm=float(np.median(z[m]) * 1000), chi2=float(np.mean(F['chi2'][m])),
                                 photons=float(np.median(photons[m])),
                                 ell=float(np.mean(F['rxx'][m] - F['ryy'][m])), ell_se=float(np.std(F['rxx'][m] - F['ryy'][m]) / np.sqrt(m.sum())),
                                 size=float(np.mean(F['rxx'][m] + F['ryy'][m])), size_se=float(np.std(F['rxx'][m] + F['ryy'][m]) / np.sqrt(m.sum())),
                                 rxy=float(np.mean(F['rxy'][m])), rxy_se=se(F['rxy']), r0=float(np.mean(F['r0'][m])),
                                 rx=float(np.mean(F['rx'][m])), ry=float(np.mean(F['ry'][m]))))
        out[n] = rows
        for r_ in rows: log(n, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()}))
    json.dump(out, open(d + f'/{a.name}_tab.json', 'w'), indent=1)


# ------------------------------------------------------------------------------------------------ step 2: refinement
ZK = np.round(np.arange(-0.75, 0.7501, 0.05), 3)              # moment-anchor planes (stage z, um)


def plane_moments(spl, K, zk, rwin=6.0):
    """[nz, 5] windowed (r <= rwin px) centroid x, y and second moments xx, yy, xy (px, px^2) of the PSF at x = y = 0
    and heights zk with knots K (differentiable in K); and the windowed sum [nz]"""
    R = spl.roisize; c = (R - 1) / 2
    z = torch.tensor(zk, device=K.device, dtype=torch.float32)
    g = spl.render_splines(torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], 1), knots=K)
    yy, xx = torch.meshgrid(torch.arange(R, device=K.device, dtype=torch.float32) - c,
                            torch.arange(R, device=K.device, dtype=torch.float32) - c, indexing='ij')
    w = ((xx ** 2 + yy ** 2) <= rwin ** 2).float()
    s = (g * w).sum((1, 2))
    mx = (g * w * xx).sum((1, 2)) / s; my = (g * w * yy).sum((1, 2)) / s
    mxx = (g * w * (xx - mx[:, None, None]) ** 2).sum((1, 2)) / s; myy = (g * w * (yy - my[:, None, None]) ** 2).sum((1, 2)) / s
    mxy = (g * w * (xx - mx[:, None, None]) * (yy - my[:, None, None])).sum((1, 2)) / s
    return torch.stack([mx, my, mxx, myy, mxy], 1), s


def base_fit_cached(a, tag, tr, R, base='bead'):
    """track fit of the base PSF (x, y, z shared per sample; multi-start) of the samples tr, cached in <work>/refine"""
    f = a.work + f'/refine/base_{tag}.npz'
    if os.path.exists(f):
        return dict(np.load(f))
    h = fit_tracks_frozen(tr, load_any(base, R), 1.6, 300)
    h = {k: v for k, v in h.items() if isinstance(v, np.ndarray)}
    np.savez(f, **h)
    return h


def zstats(z, zb, lo=-0.5, hi=0.4):
    """correlation, robust slope of z on zb (zb in lo .. hi), quantiles"""
    m = np.isfinite(z) & np.isfinite(zb) & (zb > lo) & (zb < hi)
    if m.sum() < 10: return {}
    r = float(np.corrcoef(z[m], zb[m])[0, 1])
    ok = m.copy()
    for _ in range(3):
        c = np.polyfit(zb[ok], z[ok], 1); res = z - np.polyval(c, zb)
        ok = m & (np.abs(res) < 4 * 1.4826 * np.median(np.abs(res[ok])) + 1e-4)
    return dict(r=r, slope=float(c[0]), off_nm=float(c[1] * 1000), q=np.quantile(z[m], [0.05, 0.5, 0.95]).round(3).tolist(),
                dmed_nm=float(np.median(z[m] - zb[m]) * 1000), dsd_nm=float(1.4826 * np.median(np.abs(res[ok])) * 1000))


def st_refine(a):
    from torch_psf.fit import localize
    from torch_psf.estimation.knots import knot_loss
    ap = argparse.ArgumentParser()
    ap.add_argument('--zmode', default='frozen', choices=('free', 'frozen', 'window'))
    ap.add_argument('--zwin', type=float, default=0.03)
    ap.add_argument('--lam_ref', type=float, default=3000.0); ap.add_argument('--lam_s', type=float, default=1000.0)
    ap.add_argument('--lam_mom', type=float, default=0.0)
    ap.add_argument('--base', default='bead', help='start / reference PSF: bead (the Catmull-Rom calibration) or a stage-z psf.zip')
    ap.add_argument('--lam_score', type=float, default=0.0, help='z-score anchor: lam sum_b dS_b^2 / F_b, dS_b = change (vs the bead spline) of d NLL_b / dz of '
                    'sample b at its frozen (bead) z, F_b its z Fisher information under the bead spline: ~ lam sum_b F_b dz_b^2, dz_b the '
                    'first-order shift of the sample z-MLE the refinement causes')
    ap.add_argument('--lam_bscore', type=float, default=0.0, help='the same per 50-nm bin of bead z: lam sum_k (sum_b S_b)^2 / sum_b F_b')
    ap.add_argument('--n0', type=float, default=0.0, help='knot prior per plane x (1 + n0 / n_k), n_k = training frames '
                    'within +-50 nm of the plane (bead z): holds the data-sparse planes at the bead spline')
    ap.add_argument('--outer', type=int, default=12); ap.add_argument('--inner', type=int, default=8)
    ap.add_argument('--ntrain', type=int, default=8000)
    ap.add_argument('--tiles', type=int, default=0, help='field: n x n tiles with their own knot offsets (0 = one PSF)')
    ap.add_argument('--lam_tile', type=float, default=3e4, help='ridge of the tile offsets (as lam_ref, towards 0)')
    o = ap.parse_args(a.rest)
    d = a.work + '/refine'; os.makedirs(d, exist_ok=True); log = log_to(d + f'/{a.name}.log')
    log('refine', json.dumps(vars(o)))
    D, sel, tr = load_tracks(o.ntrain, 0, 0)                    # cb0, salt 0: the training draw of psf/insitu
    R = tr.rois.shape[-1]
    btag = '' if o.base == 'bead' else '_' + os.path.basename(o.base).split('.')[0]
    h = base_fit_cached(a, f'cb0_{o.ntrain}{btag}', tr, R, o.base)
    from simcode.plain.psf import load_psf
    spl = load_psf(BEAD_PT if o.base == 'bead' else o.base, R)
    K0 = spl.knots[0].detach().clone()
    mask = tr.mask
    bi = torch.nonzero(mask)[:, 0]
    rois = tr.rois[mask]
    dev = rois.device
    xy = torch.tensor(h['xy'], device=dev)[bi]; zb = torch.tensor(h['z'], device=dev)[bi] - 0.8
    I = torch.tensor(h['I'], device=dev)[mask]; bg = torch.tensor(h['bg'], device=dev)[bi, 0]
    th = torch.stack([xy[:, 0], xy[:, 1], zb, I.clamp_min(10), bg.clamp_min(0.01)], 1).float()
    var = (IS.RN_ADU * IS.G_EFF) ** 2
    N = len(rois)
    # field tiles (X, Y of each frame)
    c = (R - 1) / 2
    X = (tr.corner[:, 0][bi] + c + xy[:, 0]).cpu().numpy(); Y = (tr.corner[:, 1][bi] + c + xy[:, 1]).cpu().numpy()
    nt = max(1, o.tiles) ** 2
    tile = torch.tensor(grid_index(X, Y, o.tiles) if o.tiles else np.zeros(N, int), device=dev)
    log(f'{len(sel)} samples, {N} frames, base z q05/50/95 {np.quantile(zb.cpu().numpy(), [0.05, 0.5, 0.95]).round(3).tolist()}')
    zl, zh = spl.z_range

    def loc(spl_, rr, t, first):
        it = 10 if first else 5
        if o.zmode == 'frozen':
            t = t.clone(); t[:, 2] = zbt
            return localize(spl_, rr, t, var=var, iters=it, fixed=(2,))
        t, nll = localize(spl_, rr, t, var=var, iters=it)
        if o.zmode == 'window':
            lo, hi = zbt - o.zwin, zbt + o.zwin
            out = (t[:, 2] < lo) | (t[:, 2] > hi)
            if out.any():
                t2 = t[out].clone(); t2[:, 2] = torch.minimum(torch.maximum(t2[:, 2], lo[out]), hi[out])
                t2, n2 = localize(spl_, rr[out], t2, var=var, iters=it, fixed=(2,))
                t[out], nll[out] = t2, n2
        return t, nll

    ks = float(K0.abs().max())
    U = (K0 / ks).clone().requires_grad_(True)
    Ut = torch.zeros((nt,) + K0.shape, device=dev, requires_grad=True) if o.tiles else None
    eps = 1e-4; wref = 1.0 / (K0.abs() + eps)
    nk = torch.tensor([float(((zb - float(zk_)).abs() < 0.05).sum()) for zk_ in spl.zs.cpu().numpy()], device=dev)
    if o.n0 > 0:
        wref = wref * (1 + o.n0 / nk.clamp_min(1.0))[:, None, None]
    log('training frames per knot plane (+-50 nm):', nk.cpu().numpy().astype(int).tolist())
    M0, _ = plane_moments(spl, K0, ZK); M0 = M0.detach()
    nbs = len(sel)
    zbin = torch.tensor(np.clip(((h['z'] - 0.8 + 0.8) / 0.05).astype(int), 0, 31), device=dev)       # 50-nm bins of the sample bead z

    def frame_score(Kx, sl, grad):
        t = th[sl]
        with torch.set_grad_enabled(grad):
            val, _, _, gz = spl.render_splines(t[:, :3], grad=True, knots=Kx)
            mu = t[:, 3, None, None] * val + t[:, 4, None, None]
            mv = (mu + var).clamp_min(1e-6)
            sc = ((1 - (rois[sl] + var).clamp_min(0) / mv) * t[:, 3, None, None] * gz).flatten(1).sum(1)
            fi = ((t[:, 3, None, None] * gz) ** 2 / mv).flatten(1).sum(1)
        return sc, fi

    def sample_scores(Kx):
        S_ = torch.zeros(nbs, device=dev, dtype=torch.float64); F_ = torch.zeros(nbs, device=dev, dtype=torch.float64)
        for s0 in range(0, N, 4000):
            sl = slice(s0, s0 + 4000)
            sc, fi = frame_score(Kx, sl, False)
            S_.index_add_(0, bi[sl], sc.double()); F_.index_add_(0, bi[sl], fi.double())
        return S_, F_
    use_score = o.lam_score > 0 or o.lam_bscore > 0
    if use_score:
        assert not o.tiles
        zbt = zb
        _, Fb = sample_scores(K0)                                 # Fisher information under the bead spline (fixed)
        Fb = Fb.clamp_min(1e-6)
        Gk = torch.zeros(32, device=dev, dtype=torch.float64).index_add_(0, zbin, Fb).clamp_min(1e-6)
        S00, _ = sample_scores(K0)
        log('score at the bead spline: S/F (nm) q05/50/95', (np.quantile((S00 / Fb).cpu().numpy(), [0.05, 0.5, 0.95]) * 1000).round(2).tolist(),
            'penalty', float((S00 ** 2 / Fb).sum()), 'sigma_z (nm) median', float(np.median(1000 / np.sqrt(Fb.cpu().numpy()))))

    def score_penalty_backward(Kx):
        """value of the score penalties; accumulates their gradient into Kx.grad (two passes: sample sums, then the
        frame chain with constant coefficients)"""
        S_, _ = sample_scores(Kx.detach())
        S_ = S_ - sample_scores(K0)[0]                            # the change of each sample's z score vs the bead spline
        Tk = torch.zeros(32, device=dev, dtype=torch.float64).index_add_(0, zbin, S_)
        coef = 2 * o.lam_score * S_ / Fb + 2 * o.lam_bscore * (Tk / Gk)[zbin]
        val = float(o.lam_score * (S_ ** 2 / Fb).sum() + o.lam_bscore * (Tk ** 2 / Gk).sum())
        for s0 in range(0, N, 4000):
            sl = slice(s0, s0 + 4000)
            sc, _ = frame_score(Kx, sl, True)
            (coef[bi[sl]].float() * sc).sum().backward()
        return val
    hist = []
    t0 = time.time()
    for it in range(o.outer):
        K = U.detach() * ks
        for k in range(nt):                                    # emitter step (per tile with tiles)
            m = tile == k
            if not m.any(): continue
            spl.knots = K + (Ut[k].detach() * ks if o.tiles else 0)
            zbt = zb[m]
            th[m], _ = loc(spl, rois[m], th[m], it == 0)
        zst = zstats(th[:, 2].cpu().numpy(), zb.cpu().numpy())
        params = [U] + ([Ut] if o.tiles else [])
        opt = torch.optim.LBFGS(params, max_iter=o.inner, history_size=10, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            tot = 0.0
            Kb = (U.detach() * ks).requires_grad_(True)
            gU = torch.zeros_like(U); gT = torch.zeros_like(Ut) if o.tiles else None
            for k in range(nt):
                m = tile == k
                if not m.any(): continue
                if o.tiles:
                    Kt = (Kb.detach() + Ut[k].detach() * ks).requires_grad_(True)
                    tot += knot_loss(spl, Kt, rois[m], th[m], var=var)
                    gU += Kt.grad * ks; gT[k] = Kt.grad * ks
                else:
                    tot += knot_loss(spl, Kb, rois[m], th[m], var=var)
                    if use_score:
                        tot += score_penalty_backward(Kb)
            if not o.tiles:
                gU += Kb.grad * ks
            Kr = (U * ks)
            reg = lam_ref_term = o.lam_ref * (wref * (Kr - K0) ** 2).sum() if o.lam_ref > 0 else Kr.sum() * 0
            if o.lam_s > 0:
                wsm = wref
                dz = Kr[2:] - 2 * Kr[1:-1] + Kr[:-2]; dy = Kr[:, 2:] - 2 * Kr[:, 1:-1] + Kr[:, :-2]; dx = Kr[:, :, 2:] - 2 * Kr[:, :, 1:-1] + Kr[:, :, :-2]
                reg = reg + o.lam_s * ((wsm[1:-1] * dz ** 2).sum() + (wsm[:, 1:-1] * dy ** 2).sum() + (wsm[:, :, 1:-1] * dx ** 2).sum())
            if o.lam_mom > 0:
                M, _ = plane_moments(spl, Kr, ZK)
                reg = reg + o.lam_mom * ((M - M0) ** 2).sum()
            if o.tiles:
                reg = reg + o.lam_tile * (wref[None] * (Ut * ks) ** 2).sum()
            g = torch.autograd.grad(reg, params)
            U.grad = gU + g[0]
            if o.tiles: Ut.grad = gT + g[1]
            return torch.tensor(tot + float(reg.detach()), device=dev)

        l = opt.step(closure)
        Kn = (U.detach() * ks)
        M, _ = plane_moments(spl, Kn, ZK)
        dM = (M - M0).abs().max(0).values.cpu().numpy()
        hist.append(dict(it=it, loss=float(l), z=zst, dmom_max=dM.round(4).tolist(), s=time.time() - t0))
        log(json.dumps(hist[-1]))
    K = (U.detach() * ks)
    for k in range(nt):                                        # final emitter step on the final knots
        m = tile == k
        spl.knots = K + (Ut[k].detach() * ks if o.tiles else 0); zbt = zb[m]
        th[m], _ = loc(spl, rois[m], th[m], False)
    # renormalise every knot plane to the bead spline's plane sum (I is free per frame: the per-plane scale is not
    # identified by the data; the bead spline sums to 1 over the 23 x 23 patch)
    def renorm(Kx):
        return Kx * (K0.sum((1, 2), keepdim=True) / Kx.sum((1, 2), keepdim=True))
    K = renorm(K)
    M, _ = plane_moments(spl, K, ZK)
    diag = dict(zk=ZK.tolist(), dM=(M - M0).detach().cpu().numpy().round(4).tolist(),
                dK_rel=((K - K0).norm(dim=(1, 2)) / K0.norm(dim=(1, 2))).cpu().numpy().round(4).tolist(),
                z_final=zstats(th[:, 2].cpu().numpy(), zb.cpu().numpy()))
    log('diag', json.dumps(diag))
    S0 = torch.load(BEAD_PT, map_location='cpu', weights_only=False)
    S = dict(S0); S['knots'] = K.cpu(); S['note'] = f'in-situ refinement of the bead spline ({a.name}: {json.dumps(vars(o))})'
    if o.base == 'bead':
        torch.save(S, d + f'/{a.name}.pt')
    else:                                                      # another spline kind: a psf.zip with the base's blocks
        from simcode import psf as spsf
        from simcode.plain.psf import read_meta
        meta = read_meta(o.base); cam = meta['camera']
        spl.knots = K
        q = spl.resized(23)
        spsf.save_zip(d + f'/{a.name}.psf.zip', q, camera=spsf.Camera(**{k: cam[k] for k in ('gain_e_per_adu', 'offset_adu', 'readnoise_e', 'type', 'excess_noise')}),
                      provenance=dict(source=o.base, note=S['note']), acquisition=meta['acquisition'])
    if o.tiles:
        Kt = torch.stack([renorm(K + Ut[k].detach() * ks) for k in range(nt)])
        torch.save(dict(S, knots_tiles=Kt.cpu(), tiles=o.tiles, field=FIELD), d + f'/{a.name}_tiles.pt')
    np.savez(d + f'/{a.name}_train.npz', z=th[:, 2].cpu().numpy(), zb=zb.cpu().numpy(), X=X, Y=Y)
    json.dump(dict(opts=vars(o), hist=hist, diag=diag), open(d + f'/{a.name}.json', 'w'), indent=1)
    log('written', d + f'/{a.name}.pt', f'{time.time() - t0:.0f} s')


# ------------------------------------------------------------------------------------------------ held-out + axial checks
class FixedZ:
    """render(pos) with z replaced by a fixed height per sample (heldout_tracks with batch = B: pos in sample order)"""
    def __init__(self, psf, z):
        self.psf, self.z, self.roisize = psf, z, psf.roisize

    def render(self, pos):
        assert len(pos) == len(self.z)
        return self.psf.render(torch.cat([pos[:, :2], self.z[:, None]], 1))


def load_any(path, R):
    from simcode.plain.psf import load_psf
    return IS.ZShift(load_psf(BEAD_PT if path == 'bead' else path, R), 0.8)


def local_slopes(z, zb, lo=-0.5, hi=0.4, binw=0.05, win=0.15):
    """local slope of z vs zb: 1 + d/dzb of the median of z - zb in binw bins (linear fit over windows of win)"""
    e = np.arange(lo, hi + 1e-9, binw); cen = 0.5 * (e[1:] + e[:-1])
    med = np.array([np.median((z - zb)[(zb >= a_) & (zb < b_)]) if ((zb >= a_) & (zb < b_)).sum() >= 30 else np.nan
                    for a_, b_ in zip(e[:-1], e[1:])])
    out = []
    for s in np.arange(lo, hi - win + 1e-9, win):
        m = (cen > s) & (cen < s + win) & np.isfinite(med)
        if m.sum() >= 2: out.append((round(float(s), 3), float(1 + np.polyfit(cen[m], med[m], 1)[0])))
    return out, med.tolist()


def density_ratio(z, zb, lo=-0.5, hi=0.5, binw=0.05):
    e = np.arange(lo, hi + 1e-9, binw)
    hn = np.histogram(z, e)[0] / len(z); hb = np.histogram(zb, e)[0] / len(zb)
    m = (hn >= 0.02) | (hb >= 0.02)
    return float(np.max(hn[m] / np.maximum(hb[m], 1e-3)))


def tile_models(path, R):
    """per-tile stage-z splines of a tiled refinement (<name>_tiles.pt) on heights 0 .. 1.6 and its tile grid"""
    from simcode.plain.psf import knots_to_spline
    S = torch.load(path, map_location='cpu', weights_only=False)
    return [IS.ZShift(knots_to_spline(dict(S, knots=K), R, 'cuda'), 0.8) for K in S['knots_tiles']], int(S['tiles']), tuple(S['field'])


def fit_model(tr, path, R, iters, zf=None):
    """heldout_tracks of the samples tr with the PSF at path (bead / knot .pt / psf.zip / tiled _tiles.pt; tiles: the
    samples by the tile of their field position), z free (multi-start) and, with zf [B] (heights 0 .. 1.6), z fixed"""
    from simcode.psf import heldout_tracks
    rn = IS.RN_ADU * IS.G_EFF
    def one(trs, p, zz):
        h = fit_tracks_frozen(trs, p, 1.6, iters)
        hf = None if zz is None else heldout_tracks(trs, FixedZ(p, zz), readnoise_e=rn, zmax_um=1.6, z_starts_um=(0.8,), iters=iters, batch=len(trs))
        return h, hf
    if not path.endswith('_tiles.pt'):
        return one(tr, load_any(path, R), zf)
    models, n, field = tile_models(path, R)
    c = (R - 1) / 2
    X = (tr.corner[:, 0] + tr.xy_init[:, 0]).cpu().numpy(); Y = (tr.corner[:, 1] + tr.xy_init[:, 1]).cpu().numpy()
    g = grid_index(X, Y, n, field)
    B = len(tr); H, HF = {}, {}
    for k, p in enumerate(models):
        idx = np.nonzero(g == k)[0]
        if len(idx) == 0: continue
        it = torch.tensor(idx, device=tr.rois.device)
        h, hf = one(tr.subset(it), p, None if zf is None else zf[it])
        for D_, s_ in ((H, h), (HF, hf)):
            if s_ is None: continue
            for q, v in s_.items():
                if isinstance(v, np.ndarray) and len(v) == len(idx):
                    if q not in D_: D_[q] = np.zeros((B,) + v.shape[1:], v.dtype)
                    D_[q][idx] = v
    return H, (HF if zf is not None else None)


def st_heldout(a):
    from simcode.psf import heldout_tracks, paired_nll
    ap = argparse.ArgumentParser(); ap.add_argument('--psfs', required=True); ap.add_argument('--zfixed', type=int, default=1)
    o = ap.parse_args(a.rest)
    d = a.work + '/heldout'; os.makedirs(d, exist_ok=True); log = log_to(d + f'/{a.name}.log')
    D, sel, tr = load_tracks(6000, 1, 1)                        # the cb1 held-out draw of psf/insitu
    R = tr.rois.shape[-1]; B = len(tr)
    specs = [s.split(':', 1) for s in o.psfs.split(',')]
    assert specs[0][1] == 'bead', 'the first PSF is the reference bead spline'
    H, Hf = {}, {}
    rn = IS.RN_ADU * IS.G_EFF
    for nm, path in specs:
        t0 = time.time()
        zf = torch.tensor(H[specs[0][0]]['z'] + 0.8, device=tr.rois.device) if H else None
        h, hf = fit_model(tr, path, R, a.iters, zf if o.zfixed else None)
        lim = (np.abs(h['xy']).max(1) > (R - 1) / 2 - 1) | (h['z'] < 0.016) | (h['z'] > 1.584)
        H[nm] = dict(nll=h['nll'], z=h['z'] - 0.8, xy=h['xy'], I=h['I'], lim=lim, chi2=h['chi2'])
        if o.zfixed:
            Hf[nm] = dict(nll=(hf if hf is not None else h)['nll'])
        log(f'{nm}: nll/sample {np.mean(h["nll"]):.3f}, runaway {lim.mean():.4f}, {time.time() - t0:.0f} s')
    bad = np.any([H[k]['lim'] for k in H], 0); ok = ~bad
    npx = float(tr.mask.sum(1).cpu().numpy()[ok].sum()) * R * R
    ref = specs[0][0]; zb = H[ref]['z'][ok]
    tab = {}
    for nm, _ in specs:
        pr = paired_nll(H[ref]['nll'][ok], H[nm]['nll'][ok])
        z = H[nm]['z'][ok]
        ls, med = local_slopes(z, zb)
        qn, qb = np.quantile(z, [0.05, 0.5, 0.95]), np.quantile(zb, [0.05, 0.5, 0.95])
        r_ = dict(nll_per_px=float(H[nm]['nll'][ok].astype(np.float64).sum() / npx), dnll=pr['mean'], se=pr['se'],
                  runaway=float(H[nm]['lim'].mean()), z=zstats(z, zb), local_slopes=ls, dq_nm=((qn - qb) * 1000).round(1).tolist(),
                  density_ratio=density_ratio(z, zb), zq=qn.round(3).tolist())
        if o.zfixed:
            pf = paired_nll(Hf[ref]['nll'][ok], Hf[nm]['nll'][ok]); r_.update(dnll_zfixed=pf['mean'], se_zfixed=pf['se'])
        ax = r_['z']
        r_['pass_heldout_axial'] = bool(ax.get('r', 0) >= 0.97 and 0.9 <= ax.get('slope', 0) <= 1.1 and all(0.8 <= s <= 1.25 for _, s in ls)
                                        and np.all(np.abs(qn - qb) <= 0.040) and r_['density_ratio'] <= 1.5)
        tab[nm] = r_
        log(nm, json.dumps(r_))
    res = dict(n_samples=B, n_used=int(ok.sum()), excluded=float(bad.mean()), reference=ref, table=tab, psfs=o.psfs)
    json.dump(res, open(d + f'/{a.name}.json', 'w'), indent=1)
    np.savez(d + f'/{a.name}_fits.npz', ok=ok, **{f'{k}_{q}': H[k][q] for k in H for q in ('nll', 'z', 'xy', 'I')},
             **{f'{k}_nllzf': Hf[k]['nll'] for k in Hf})


# ------------------------------------------------------------------------------------------------ export
def st_export(a):
    """the chosen PSF (a knot .pt of refine, or a psf.zip) as a plain-SMLM psf.zip with the bead spline's camera block,
    23 px ROI, z = nominal stage z; acquisition pixel 117.0 x 127.0 nm"""
    ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--note', default='')
    o = ap.parse_args(a.rest)
    from simcode import psf as spsf
    from simcode.plain.psf import load_psf, read_meta
    meta = read_meta(a.work + '/../psf/tub3d_bead.psf.zip'); cam = meta['camera']
    p = load_psf(o.src, 23, 'cpu')
    acq = dict(meta['acquisition'], pixel_nm=117.0, pixel_nm_y=127.0,
               pixel_note='117.0 x 127.0 nm (x / y; the participants\' standardized coordinates, bead vectorial aspect fit 1.086)')
    prov = dict(source=os.path.abspath(o.src), note=o.note)
    if o.src.endswith('.pt'):
        S = torch.load(o.src, map_location='cpu', weights_only=False)
        prov['knot_meta'] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in S.items() if k not in ('knots', 'noise', 'knots_tiles')}
    spsf.save_zip(o.out, p, camera=spsf.Camera(**{k: cam[k] for k in ('gain_e_per_adu', 'offset_adu', 'readnoise_e', 'type', 'excess_noise')}),
                  provenance=prov, acquisition=acq)
    q = load_psf(o.out, 23, 'cpu')
    z = torch.linspace(-0.75, 0.75, 31)
    pos = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], 1)
    print('written', o.out, 'max |difference| to the source over z -0.75 .. 0.75 at the ROI centre:',
          float((q.render(pos) - p.render(pos)).abs().max()), 'sum at z = 0:', float(q.render(pos[15:16]).sum()))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step')
    ap.add_argument('--work', default=WORK)
    ap.add_argument('--name', default='run')
    ap.add_argument('--nsamples', type=int, default=6000)
    ap.add_argument('--parity', type=int, default=1)
    ap.add_argument('--salt', type=int, default=1)
    ap.add_argument('--iters', type=int, default=300)
    a, rest = ap.parse_known_args()
    a.rest = rest
    from simcode.util.proctitle import set_title; set_title('plain-psfv3')
    globals()['st_' + a.step](a)


if __name__ == '__main__':
    main()
