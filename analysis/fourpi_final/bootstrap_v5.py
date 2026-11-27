"""Bootstrap of the 4Pi NPC scores (DESIGN_4PI_v2 section 5.4) and the noise-aware acceptance verdict of a new front against v5.

Input: the NPC score cache of analysis/paper/si_4pi.py prep_npc (npc.npz: the network table after the footprint cut and the pore z-drift
removal, net_x / net_y / net_z (nm), net_N, net_frame (file f = frame // 18000), net_sel; the pore list P (classical table, the same
for every front); fb the footprint). v5: ~/simcode2/out/fourpi_v5/paper_figs_v2/cache_si_4pi/npc.npz.

Metrics (the definitions of select_curve_npc.metrics / pore_metrics, the v5 scoring):
  ring_z_sd_nm   common sd of the two-ring Gaussian mixture of the ring z (25 < r < 85 nm from the pore centre, z minus the pore mean,
                 |dz| < 120; EM on a 0.25 nm histogram: the same value as the sample EM within 0.01 nm)          lower is better
  valley_peak    valley / smaller peak of the smoothed ring-z histogram (2 nm bins, sd 1.5 bins)                     lower is better
  fringe_hop     fraction of same-emitter pairs in adjacent windows of a file with |dz - median| > 80 nm             lower is better
  frc_nm         FRC (1/7) in the central 10 x 10 um box between alternating blocks of 500 windows                     lower is better
                 (select_curve_npc's FRC; the paper's 'sustained FRC' (si_4pi_frc.py) is a different estimator, 10.61 nm for v5)
  locs_per_pore  mean number of ring localizations per pore (yield on the structure)                                 higher is better
  n_locs         localizations of the table (footprint, good & N >= 1000), n_sel (validated range: net_sel)          higher is better
Resampling (one replicate): the files with replacement (multiplicity w_f), and independently the pores with replacement (w_p); pore
metrics use the weight w_f w_p per (localization, pore) entry (pore means recomputed with the weights), hops and counts w_f, the FRC the
localizations of the drawn files (repeated w_f times; --n_boot_frc replicates, the FRC is the slow one). With --new, the SAME draws are
applied to both tables (paired: same files, same pores).

Verdict (user decision 2026-11-27, the default): per metric the new front PASSES if (new - v5) is better, or worse by no more than the
90 % half-width of the v5 bootstrap distribution of that metric (h90 = (q95 - q05) / 2 over the same file / pore draws). The raw
numbers, the v5 and new 90 % intervals and the paired difference interval are printed alongside.

  python analysis/fourpi_final/bootstrap_v5.py [--v5 npc.npz] [--new npc_new.npz] [--n_boot 1000] [--n_boot_frc 200] [--out res.json]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

V5 = Path.home()/'simcode2/out/fourpi_v5/paper_figs_v2/cache_si_4pi/npc.npz'
FPF = 18000
PX = 108.33
BETTER = dict(ring_z_sd_nm=-1, valley_peak=-1, fringe_hop=-1, frc_nm=-1, locs_per_pore=+1, n_locs=+1, n_sel=+1)


def rsd(v): return float(1.4826*np.median(np.abs(v - np.median(v)))) if len(v) > 20 else float('nan')


def wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5*c[-1])]) if len(x) and c[-1] > 0 else float('nan')


def em2_hist(z, w, n_it=200, bw=0.25):
    """select_curve_npc.em2 on a weighted histogram: trim |z - median| < 100, two Gaussians, free means / weights, common sd"""
    med = wmedian(z, w)
    k = np.abs(z - med) < 100
    e = np.arange(-120, 120 + bw, bw); h = np.histogram(z[k], bins=e, weights=w[k])[0]; c = 0.5*(e[1:] + e[:-1])
    mu = np.array([med - 20.0, med + 20.0]); s = 15.0; a = np.array([0.5, 0.5])
    for _ in range(n_it):
        L = a[None]*np.exp(-0.5*((c[:, None] - mu[None])/s)**2)
        R = L/np.maximum(L.sum(1, keepdims=True), 1e-300)*h[:, None]
        nk = R.sum(0); mu = (R*c[:, None]).sum(0)/np.maximum(nk, 1e-9); a = nk/nk.sum()
        s = np.sqrt((R*(c[:, None] - mu[None])**2).sum()/h.sum())
    return float(abs(mu[1] - mu[0])), float(s)


def valley_peak(dz, w):
    hz, ez = np.histogram(dz, bins=np.arange(-120, 121, 2), weights=w)
    zc = 0.5*(ez[1:] + ez[:-1]); hzs = gaussian_filter(hz.astype(float), 1.5)
    lm = np.nonzero((hzs[1:-1] > hzs[:-2]) & (hzs[1:-1] >= hzs[2:]))[0] + 1; lm = lm[np.argsort(-hzs[lm])][:2]
    if len(lm) < 2: return 1.0
    a_, b_ = sorted(lm)
    return float(hzs[a_:b_ + 1].min()/min(hzs[a_], hzs[b_]))


class Table:
    """one front's NPC table, precomputed for weighted re-evaluation"""
    def __init__(self, Z, key='net'):
        g = lambda q: np.asarray(Z[f'{key}_{q}'])
        self.x, self.y, self.z, self.N, self.frame = g('x').astype(np.float64), g('y').astype(np.float64), g('z').astype(np.float64), g('N'), g('frame')
        self.sel = np.asarray(Z[f'{key}_sel']) if f'{key}_sel' in Z.files else np.ones(len(self.x), bool)
        self.f = (self.frame//FPF).astype(int)
        P = np.asarray(Z['P']); fb = np.asarray(Z['fb'])
        self.nP = len(P)
        # (pore, localization) entries within 95 nm of the pore centre (pore_metrics; a localization can belong to two pores)
        L = cKDTree(np.c_[self.x, self.y]).query_ball_point(P[:, :2], 95.0)
        self.ep = np.concatenate([np.full(len(l), i) for i, l in enumerate(L)]).astype(int)
        self.el = np.concatenate([np.asarray(l, int) for l in L])
        self.er = np.hypot(self.x[self.el] - P[self.ep, 0], self.y[self.el] - P[self.ep, 1])
        self.ring = (self.er > 25) & (self.er < 85)
        # same-emitter pairs in adjacent windows of a file (select_curve_mt.pairs, r = 0.35 px)
        r = 0.35*PX
        gw = self.f.astype(np.int64)*3001 + (self.frame % FPF)//6
        d, k = cKDTree(np.c_[self.x, self.y, gw*1e6]).query(np.c_[self.x, self.y, (gw + 1)*1e6], k=2, distance_upper_bound=2*r)
        ok = (d[:, 0] < r) & ~(d[:, 1] < 2*r)
        self.hi, self.hj = np.nonzero(ok)[0], k[ok, 0]
        self.hdz = self.z[self.hi] - self.z[self.hj]
        cx, cy = 0.5*(fb[0] + fb[1]), 0.5*(fb[2] + fb[3])
        self.frc_idx = np.nonzero((self.x >= cx - 5000) & (self.x < cx + 5000) & (self.y >= cy - 5000) & (self.y < cy + 5000))[0]
        self.files = np.unique(self.f)

    def metrics(self, wf=None, wp=None, frc=False):
        nf = self.f.max() + 1
        wf = np.ones(nf) if wf is None else wf
        wp = np.ones(self.nP) if wp is None else wp
        wl = wf[self.f]
        we = wl[self.el]*wp[self.ep]
        out = dict(n_locs=float(wl.sum()), n_sel=float(wl[self.sel].sum()))
        # pore means (r < 95, localization weights) and the ring entries of pores with >= 4 ring localizations
        wle = wl[self.el]
        mz = np.bincount(self.ep, wle*self.z[self.el], self.nP)/np.maximum(np.bincount(self.ep, wle, self.nP), 1e-12)
        nring = np.bincount(self.ep, wle*self.ring, self.nP)
        out['locs_per_pore'] = float((wp*nring).sum()/wp.sum())
        use = self.ring & (nring[self.ep] >= 4)
        dz = self.z[self.el] - mz[self.ep]
        k = use & (np.abs(dz) < 120)
        _, out['ring_z_sd_nm'] = em2_hist(dz[k], we[k])
        out['valley_peak'] = valley_peak(dz[use], we[use])
        wh = wf[self.f[self.hi]]
        med = wmedian(self.hdz, wh)
        out['fringe_hop'] = float((wh*(np.abs(self.hdz - med) > 80)).sum()/max(wh.sum(), 1e-12))
        if frc:
            from simcode.evaluation.frc import frc as frc_
            i = self.frc_idx
            i = np.repeat(i, wf[self.f[i]].astype(int))
            h = ((self.frame[i]//6)//500) % 2 == 0
            out['frc_nm'] = frc_(self.x[i][h], self.y[i][h], self.x[i][~h], self.y[i][~h], px=4.0, units='nm') if h.sum() > 200 and (~h).sum() > 200 else float('nan')
        return out


def draws(T, n, seed):
    rng = np.random.default_rng(seed)
    nf = T.f.max() + 1
    for _ in range(n):
        wf = np.zeros(nf); fi = rng.choice(T.files, len(T.files), replace=True); np.add.at(wf, fi, 1)
        wp = np.bincount(rng.integers(0, T.nP, T.nP), minlength=T.nP).astype(float)
        yield wf, wp


def q90(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 10: return dict(lo=float('nan'), hi=float('nan'), h90=float('nan'), n=int(len(v)))
    lo, hi = np.quantile(v, [0.05, 0.95])
    return dict(lo=float(lo), hi=float(hi), h90=float((hi - lo)/2), sd=float(np.std(v)), n=int(len(v)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--v5', type=Path, default=V5)
    ap.add_argument('--new', type=Path, default=None)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--n_boot_frc', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261127)
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    lg = lambda s: print(f'[{time.time() - t0:6.0f}s] {s}', flush=True)
    Zv = np.load(a.v5, allow_pickle=True)
    T = {'v5': Table(Zv)}
    if a.new is not None:
        Zn = np.load(a.new, allow_pickle=True)
        if not np.allclose(np.asarray(Zn['P']), np.asarray(Zv['P'])):
            raise ValueError('the new table uses a different pore list: the pores must be the same (classical table) for the paired bootstrap')
        T['new'] = Table(Zn)
        if not np.array_equal(T['new'].files, T['v5'].files):
            raise ValueError(f"file sets differ: v5 {T['v5'].files.tolist()} new {T['new'].files.tolist()}")
    lg(f"tables: { {k: len(t.x) for k, t in T.items()} }, {T['v5'].nP} pores, {len(T['v5'].files)} files, "
       f"{ {k: len(t.hi) for k, t in T.items()} } hop pairs")
    point = {k: t.metrics(frc=True) for k, t in T.items()}
    lg(f'point estimates {point}')
    reps = {k: [] for k in T}
    for i, (wf, wp) in enumerate(draws(T['v5'], a.n_boot, a.seed)):
        for k, t in T.items():
            reps[k].append(t.metrics(wf, wp, frc=i < a.n_boot_frc))
        if (i + 1) % 100 == 0: lg(f'{i + 1}/{a.n_boot} replicates')
    res = dict(v5=str(a.v5), new=str(a.new) if a.new else None, n_boot=a.n_boot, n_boot_frc=a.n_boot_frc, seed=a.seed, point=point,
               rule='pass if (new - v5) is better, or worse by <= the 90 % half-width of the v5 bootstrap of the metric (paired file / pore draws)',
               metrics={})
    for m in BETTER:
        rv = [r.get(m, np.nan) for r in reps['v5']]
        e = dict(v5=point['v5'][m], v5_interval90=q90(rv), better=('lower' if BETTER[m] < 0 else 'higher'))
        if 'new' in T:
            rn = [r.get(m, np.nan) for r in reps['new']]
            d = np.asarray(rn, float) - np.asarray(rv, float)
            diff = point['new'][m] - point['v5'][m]
            worse = -BETTER[m]*diff                                   # > 0: the new front is worse
            e.update(new=point['new'][m], new_interval90=q90(rn), diff=diff, diff_interval90=q90(d), worse_by=worse,
                     margin=e['v5_interval90']['h90'], verdict='PASS' if worse <= e['v5_interval90']['h90'] else 'FAIL')
        res['metrics'][m] = e
    print(f"\n{'metric':15s} {'v5':>10s} {'v5 90% interval':>22s} {'h90':>8s}" + (f" {'new':>10s} {'new - v5':>10s} {'diff 90% interval':>22s}  verdict" if 'new' in T else ''))
    for m, e in res['metrics'].items():
        I = e['v5_interval90']
        s = f"{m:15s} {e['v5']:10.4g} [{I['lo']:9.4g}, {I['hi']:9.4g}] {I['h90']:8.3g}"
        if 'new' in T:
            D = e['diff_interval90']
            s += f" {e['new']:10.4g} {e['diff']:+10.3g} [{D['lo']:+9.3g}, {D['hi']:+9.3g}]  {e['verdict']} ({e['better']} is better)"
        print(s)
    if 'new' in T:
        res['verdict_all'] = 'PASS' if all(e['verdict'] == 'PASS' for e in res['metrics'].values()) else 'FAIL'
        print(f"\noverall: {res['verdict_all']} (rule: {res['rule']})")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float)); lg(f'-> {a.out}')
    return res


if __name__ == '__main__':
    main()
