"""Diagnostics of the plain-SMLM gap to DECODE on Tubulin-A647-3D (2026-11-21): where does DECODE's advantage come from?
Cheap tests with the existing trained models (SIMCODE plain v2 train/model_v2, DECODE dl_compare/decode/lutpsf/dec_tub3d,
LiteLoc dl_compare/liteloc/ll_tub3d, pixel MLE mle_bench.py); outputs in /mnt/data/dmdsf/simcode2_out/plain_smlm/gap.

Test movies (bench.py npz layout: frames [n, S, S] photoelectrons, gt rows frame, x, y, z_um, phot, onf, emitter), rendered
with the training simulator's physics (PlainSim.render / camera with the v2 config: bead spline, EMCCD 15.34 ADU/e-, read
noise 4.5 ADU) but no PSF blur jitter, no per-frame photon jitter, no gain / offset error, flat bg 23 e-/px (the data
median), so the pixel CRLB is the exact bound (Poisson on photoelectrons / 2, sd x sqrt 2 for the EMCCD excess noise, as
mle_bench.py). Emitters on a 16 px grid of 128 x 128 px frames (64 sites, +-0.5 px jitter).
  iso1   isolated emitters ON in one frame with EMPTY neighbour frames (frame 2k ON, 2k + 1 empty): single-frame
         localization vs the single-frame CRLB; the empty frames count context ghosts. photons 500 .. 8000 x z -0.7 .. 0.6
  iso3   isolated emitters ON in 3 consecutive frames (block of 4: ON ON ON empty) with the same brightness: the middle
         frame has its full context (3-frame CRLB = CRLB / sqrt 3: can the network pool the context?)
  pairs  two emitters ON in one frame (empty neighbours), separation 0.5 .. 4 px, primary 2000 e-, partner 2000 (bright)
         or 600 e- (dim), z of each uniform -0.7 .. 0.6
Evaluation:
  iso    per GT the nearest row < 2 px (same frame): recall, RMSE / robust sd x, y, z vs CRLB per photon level, bias and
         z-score rms per z, photon ratio, rows per empty frame and duplicates (> 1 row < 2 px)
  pairs  Hungarian per pair (250 nm lateral, 500 nm axial, rows < 5 px of the pair midpoint): resolved / merged (1 row for
         2 emitters) / mislocated (a spare row outside the tolerance) / missed, recall of primary and partner, primary error
  bench  the bench_v2 movies (realistic blinking): per GT positive TP / FN with the FN split into merged (another GT < 2 px
         of it was matched and no spare row < 2 px), mislocated (an unmatched row < 2 px) and missed; FP split into
         duplicate (< 2 px of a matched GT), mislocated (< 2 px of an unmatched GT) and false; by photons and by nearest-
         neighbour distance; Jaccard vs the p threshold (max over thresholds)
usage: python analysis/plain_smlm/gap_diag.py make --kind iso1|iso3|pairs --out <npz>
       python analysis/plain_smlm/gap_diag.py iso --movie <npz> --tables name=path ... --out <json>
       python analysis/plain_smlm/gap_diag.py pairs --movie <npz> --tables name=path ... --out <json>
       python analysis/plain_smlm/gap_diag.py bench --tables name=pattern(with {mv}) ... --out <json>"""
import argparse, json, math, os, sys
import numpy as np, torch

PS = '/mnt/data/dmdsf/simcode2_out/plain_smlm'
CONFIG = f'{PS}/train/tub3d_v2.yaml'
PX_X, PX_Y = 117.0, 127.0
S, SP = 128, 16
SITES = np.array([(x, y) for y in range(8, S, SP) for x in range(8, S, SP)], np.float64)       # 64 sites
PHOT = [500.0, 1000.0, 2000.0, 4000.0, 8000.0]
ZS = [round(-0.7 + 0.1 * i, 2) for i in range(14)]                                              # -0.7 .. 0.6 um
SEPS = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
BG = 23.0
dev = 'cuda'


# ------------------------------------------------------------------------------------------------ movies
def sim(blk):
    from simcode.plain import config as pconf
    from simcode.plain.simulate import PlainSim
    c = pconf.load(CONFIG)
    return PlainSim(c['psf'], None, S, S, blk, **dict(pconf.sim_kw(c), blur_px=(0.0, 0.0), frame_sd=0.0, gain_err=0.0, off_err=0.0)), c


def crlb_of(x, y, z_um, phot, bg=BG):
    """pixel CRLB (sd) x, y px, z um of single-frame emitters (EMCCD: Poisson on e- / 2, sd x sqrt 2; mle_bench.py)"""
    from simcode import psf as spsf
    from torch_psf.fit import crlb
    from simcode.plain import config as pconf
    c = pconf.load(CONFIG)
    psf = spsf.calib_psf(c['psf'][0], 23, device=dev, z_range=(-0.75, 0.6))
    x, y = torch.as_tensor(x, device=dev).float(), torch.as_tensor(y, device=dev).float()
    th = torch.stack([x - torch.round(x), y - torch.round(y), torch.as_tensor(z_um, device=dev).float(),
                      torch.as_tensor(phot, device=dev).float() / 2, torch.full_like(x, bg / 2)], 1)
    out = []
    for s in range(0, len(th), 4000): out.append(crlb(psf, th[s:s + 4000]) * math.sqrt(2.0))
    return torch.cat(out)[:, :3].cpu().numpy()


def render_movie(em, n, out, info):
    """em: dict of numpy x, y, z (um), bright, t0, t1 (frames), + label arrays (per emitter) -> bench npz with per-GT-row labels"""
    ps, c = sim(50)
    torch.manual_seed(info.get('seed', 0))
    bgm = torch.full((1, 1, S, S), BG, device=dev)
    frames = np.zeros((n, S, S), np.float32); G = []; LAB = {k: [] for k in em if k.startswith('lab_')}
    for b0 in range(0, n, 50):
        m = (em['t1'] > b0) & (em['t0'] < b0 + 50)
        idx = np.nonzero(m)[0]
        sub = {k: torch.as_tensor(em[k][idx], device=dev, dtype=torch.float32) for k in ('x', 'y', 'z', 'bright', 't0', 't1')}
        sub['t0'] = sub['t0'] - b0; sub['t1'] = sub['t1'] - b0
        sub['fov'] = torch.zeros(len(idx), dtype=torch.long, device=dev)
        img, onf, phot = ps.render(1, sub)
        frames[b0:b0 + 50] = ps.camera(img + bgm)[0].cpu().numpy()[:min(50, n - b0)]
        nz = torch.nonzero(onf > 0); e, t = nz[:, 0].cpu().numpy(), nz[:, 1].cpu().numpy()
        G.append(np.stack([t + b0, em['x'][idx][e], em['y'][idx][e], em['z'][idx][e], phot[nz[:, 0], nz[:, 1]].cpu().numpy(),
                           onf[nz[:, 0], nz[:, 1]].cpu().numpy(), idx[e]], 1))
    G = np.concatenate(G)
    eid = G[:, 6].astype(int)
    cr = crlb_of(G[:, 1], G[:, 2], G[:, 3], G[:, 4])
    np.savez(out, frames=frames, gt=G, gt_cols=np.array(['frame', 'x', 'y', 'z_um', 'phot', 'onf', 'emitter']), crlb=cr,
             **{k: np.asarray(v)[eid] for k, v in em.items() if k.startswith('lab_')}, info=json.dumps(dict(info, size=S, frames=n, bg=BG)))
    print('written', out, frames.shape, len(G), 'GT emitter-frames')


def make(a):
    rng = np.random.default_rng(a.seed)
    nsite = len(SITES)
    if a.kind in ('iso1', 'iso3'):
        cells = [(p, z) for p in PHOT for z in ZS] * a.reps
        cells = [cells[i] for i in rng.permutation(len(cells))]
        nev = int(math.ceil(len(cells) / nsite)); blk = 2 if a.kind == 'iso1' else 4; on = 1 if a.kind == 'iso1' else 3
        E = {k: [] for k in ('x', 'y', 'z', 'bright', 't0', 't1', 'lab_phot', 'lab_z')}
        for k in range(nev):
            cc = cells[k * nsite:(k + 1) * nsite]
            xy = SITES[:len(cc)] + rng.uniform(-0.5, 0.5, (len(cc), 2))
            E['x'] += list(xy[:, 0]); E['y'] += list(xy[:, 1]); E['z'] += [z for _, z in cc]; E['bright'] += [p for p, _ in cc]
            E['t0'] += [k * blk] * len(cc); E['t1'] += [k * blk + on] * len(cc)
            E['lab_phot'] += [p for p, _ in cc]; E['lab_z'] += [z for _, z in cc]
        n = nev * blk
    else:
        cells = [(s, pp) for s in SEPS for pp in (2000.0, 600.0)] * a.reps
        cells = [cells[i] for i in rng.permutation(len(cells))]
        nev = int(math.ceil(len(cells) / nsite))
        E = {k: [] for k in ('x', 'y', 'z', 'bright', 't0', 't1', 'lab_sep', 'lab_partner', 'lab_role', 'lab_pair')}
        for k in range(nev):
            cc = cells[k * nsite:(k + 1) * nsite]
            c0 = SITES[:len(cc)] + rng.uniform(-0.5, 0.5, (len(cc), 2))
            th = rng.uniform(0, 2 * np.pi, len(cc)); sep = np.array([s for s, _ in cc])
            p0 = c0 - 0.5 * sep[:, None] * np.stack([np.cos(th), np.sin(th)], 1); p1 = p0 + sep[:, None] * np.stack([np.cos(th), np.sin(th)], 1)
            for j, (s, pp) in enumerate(cc):
                pid = k * nsite + j
                for role, (q, br) in enumerate(((p0[j], 2000.0), (p1[j], pp))):
                    E['x'].append(q[0]); E['y'].append(q[1]); E['z'].append(rng.uniform(-0.7, 0.6)); E['bright'].append(br)
                    E['t0'].append(2 * k); E['t1'].append(2 * k + 1)
                    E['lab_sep'].append(s); E['lab_partner'].append(pp); E['lab_role'].append(role); E['lab_pair'].append(pid)
        n = nev * 2
    em = {k: np.asarray(v, np.float64) for k, v in E.items()}
    render_movie(em, n, a.out, dict(kind=a.kind, reps=a.reps, seed=a.seed))


# ------------------------------------------------------------------------------------------------ tables
def load_any(path):
    """-> dict frame, x, y, z (px of 117 nm), p, sx, sy, sz (px), photons"""
    if path.endswith('.npz'):
        z = np.load(path, allow_pickle=False)
        T = {k: z[k] for k in z.files if k != 'info'}
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import bench as BE
        T, _ = BE.load_table(path)
    return {k: np.asarray(v) for k, v in T.items()}


def sel(T, p_min):
    m = T['p'] >= p_min
    return {k: v[m] for k, v in T.items()}


def parse_tables(lst):
    out = []
    for s in lst:
        nm, rest = s.split('=', 1)
        path, _, pm = rest.partition('@')
        out.append((nm, path, float(pm) if pm else 0.0))
    return out


# ------------------------------------------------------------------------------------------------ iso
def iso(a):
    from scipy.spatial import cKDTree
    M = np.load(a.movie); G = M['gt']; cr = M['crlb']; info = json.loads(str(M['info']))
    kind = info['kind']; n = info['frames']
    lp, lz = M['lab_phot'], M['lab_z']
    if kind == 'iso1':
        ev = np.ones(len(G), bool); empty = np.arange(1, n, 2)
    else:
        ev = (G[:, 0] % 4) == 1; empty = np.arange(3, n, 4)
    R = {}
    for nm, path, pm in parse_tables(a.tables):
        T = sel(load_any(path), pm)
        key = lambda f, x: f * 1000.0 + x
        tr = cKDTree(np.stack([key(T['frame'], T['x']), T['y']], 1))
        g = G[ev]; c = cr[ev]; gp, gz = lp[ev], lz[ev]
        d, j = tr.query(np.stack([key(g[:, 0], g[:, 1]), g[:, 2]], 1), distance_upper_bound=2.0)
        hit = np.isfinite(d); jj = j[hit]
        cnt = np.array([len(v) for v in tr.query_ball_point(np.stack([key(g[:, 0], g[:, 1]), g[:, 2]], 1), 2.0)])
        ex = (T['x'][jj] - g[hit, 1]) * PX_X; ey = (T['y'][jj] - g[hit, 2]) * PX_Y; ez = T['z'][jj] * PX_X - g[hit, 3] * 1000
        hasz = 'sx' in T
        ch = c[hit]; f3 = math.sqrt(3) if kind == 'iso3' else 1.0
        rows = {}
        for ph in PHOT:
            m0 = gp == ph; m = gp[hit] == ph
            crx = np.sqrt(np.mean(c[m0, 0] ** 2)) * PX_X; cry = np.sqrt(np.mean(c[m0, 1] ** 2)) * PX_Y; crz = np.sqrt(np.mean(c[m0, 2] ** 2)) * 1000
            if kind == 'iso3': crx, cry, crz = crx / math.sqrt(3), cry / math.sqrt(3), crz / math.sqrt(3)
            good = m & (np.abs(ez) < 500) & (np.hypot(ex, ey) < 250)
            rsd = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
            r = dict(recall=float(hit[m0].mean()), dup=float((cnt[m0] > 1).mean()), n=int(m0.sum()),
                     rmse_x=float(np.sqrt(np.mean(ex[good] ** 2))), rmse_y=float(np.sqrt(np.mean(ey[good] ** 2))),
                     rmse_z=float(np.sqrt(np.mean(ez[good] ** 2))), rsd_x=rsd(ex[good]), rsd_z=rsd(ez[good]),
                     crlb_x=float(crx), crlb_y=float(cry), crlb_z=float(crz), outl=float(1 - good[m].mean()) if m.any() else np.nan,
                     phot_ratio=float(np.median(T['photons'][jj][m] / ph)) if 'photons' in T else np.nan,
                     crlb_x_med=float(np.median(c[m0, 0]) * PX_X / f3), crlb_z_med=float(np.median(c[m0, 2]) * 1000 / f3),
                     # error / own CRLB, rms over the matches (1 = at the bound; pooled over z without the rms-of-CRLB weighting)
                     eff_x=float(np.sqrt(np.mean((ex[good] / (ch[good, 0] * PX_X / f3)) ** 2))),
                     eff_y=float(np.sqrt(np.mean((ey[good] / (ch[good, 1] * PX_Y / f3)) ** 2))),
                     eff_z=float(np.sqrt(np.mean((ez[good] / (ch[good, 2] * 1000 / f3)) ** 2))))
            if hasz:
                zx = ex[good] / (T['sx'][jj][good] * PX_X); zz = ez[good] / (T['sz'][jj][good] * PX_X)
                r.update(zrms_x=float(np.sqrt(np.mean(zx ** 2))), zrms_z=float(np.sqrt(np.mean(zz ** 2))),
                         sd_pred_x=float(np.median(T['sx'][jj][good]) * PX_X), sd_pred_z=float(np.median(T['sz'][jj][good]) * PX_X))
            rows[str(int(ph))] = r
        byz = {}
        for z in ZS:
            for ph in (1000.0, 4000.0):
                m = (gz[hit] == z) & (gp[hit] == ph); m0 = (gz == z) & (gp == ph)
                good = m & (np.abs(ez) < 500) & (np.hypot(ex, ey) < 250)
                r = dict(recall=float(hit[m0].mean()), bias_x=float(np.mean(ex[good])), bias_y=float(np.mean(ey[good])), bias_z=float(np.mean(ez[good])),
                         rmse_x=float(np.sqrt(np.mean(ex[good] ** 2))), rmse_z=float(np.sqrt(np.mean(ez[good] ** 2))),
                         crlb_x=float(np.sqrt(np.mean(c[m0, 0] ** 2)) * PX_X / (math.sqrt(3) if kind == 'iso3' else 1)),
                         crlb_z=float(np.sqrt(np.mean(c[m0, 2] ** 2)) * 1000 / (math.sqrt(3) if kind == 'iso3' else 1)))
                if hasz:
                    r.update(zrms_x=float(np.sqrt(np.mean((ex[good] / (T['sx'][jj][good] * PX_X)) ** 2))),
                             zrms_z=float(np.sqrt(np.mean((ez[good] / (T['sz'][jj][good] * PX_X)) ** 2))))
                byz[f'{z:+.1f}|{int(ph)}'] = r
        n_empty = float(np.isin(T['frame'], empty).sum() / len(empty))
        evf = np.unique(G[ev, 0]); onev = np.isin(T['frame'], evf)
        tr_g = cKDTree(np.stack([key(G[:, 0], G[:, 1]), G[:, 2]], 1))
        dg, _ = tr_g.query(np.stack([key(T['frame'][onev], T['x'][onev]), T['y'][onev]], 1), distance_upper_bound=2.0)
        R[nm] = dict(by_phot=rows, by_z=byz, rows_per_empty_frame=n_empty, fp_per_eval_frame=float((~np.isfinite(dg)).sum() / len(evf)))
        print(nm, json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in rows.items()}), 'empty', round(n_empty, 3), flush=True)
    json.dump(R, open(a.out, 'w'), indent=1)


# ------------------------------------------------------------------------------------------------ pairs
def pairs(a):
    R = {}
    for nm, path, pm in parse_tables(a.tables):
        R[nm] = pair_rows(a.movie, sel(load_any(path), pm))
        print(nm, ' '.join(f"{k}:{v['resolved']:.2f}/{v['merged']:.2f}/{v['rec_partner']:.2f}" for k, v in R[nm].items()), flush=True)
    json.dump(R, open(a.out, 'w'), indent=1)


def pair_rows(movie, T):
    """pairs evaluation of one table T on the pairs movie (module doc) -> {'<partner e->|<sep>': outcome fractions}"""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    M = np.load(movie); G = M['gt']
    sep, prt, role, pid = M['lab_sep'], M['lab_partner'], M['lab_role'].astype(int), M['lab_pair'].astype(int)
    order = np.lexsort((role, pid)); G, sep, prt, role, pid = G[order], sep[order], prt[order], role[order], pid[order]
    P0, P1 = G[role == 0], G[role == 1]; s0, pp0 = sep[role == 0], prt[role == 0]
    mid = 0.5 * (P0[:, 1:3] + P1[:, 1:3])
    if True:
        key = lambda f, x: f * 1000.0 + x
        tr = cKDTree(np.stack([key(T['frame'], T['x']), T['y']], 1))
        nb = tr.query_ball_point(np.stack([key(P0[:, 0], mid[:, 0]), mid[:, 1]], 1), 5.0)
        out = np.zeros(len(P0), int)      # 0 resolved, 1 merged, 2 mislocated, 3 missed (both), per pair
        f0 = np.zeros(len(P0), bool); f1 = np.zeros(len(P0), bool); nloc = np.zeros(len(P0), int); e0 = np.full((len(P0), 3), np.nan)
        for i, L in enumerate(nb):
            L = np.asarray(L, int); nloc[i] = len(L)
            if len(L) == 0: out[i] = 3; continue
            gg = np.stack([P0[i], P1[i]])
            dl = np.hypot((T['x'][L, None] - gg[None, :, 1]) * PX_X, (T['y'][L, None] - gg[None, :, 2]) * PX_Y)
            da = np.abs(T['z'][L, None] * PX_X - gg[None, :, 3] * 1000)
            C = np.where((dl < 250) & (da < 500), dl, 1e9)
            r, cc = linear_sum_assignment(C); ok = C[r, cc] < 1e8
            for li, gi in zip(r[ok], cc[ok]):
                if gi == 0:
                    f0[i] = True; l = L[li]
                    e0[i] = [(T['x'][l] - P0[i, 1]) * PX_X, (T['y'][l] - P0[i, 2]) * PX_Y, T['z'][l] * PX_X - P0[i, 3] * 1000]
                else: f1[i] = True
            k = int(ok.sum())
            out[i] = 0 if k == 2 else (1 if (k == 1 and len(L) == 1) else 2)
        rows = {}
        for pp in (2000.0, 600.0):
            for s in SEPS:
                m = (s0 == s) & (pp0 == pp)
                rows[f'{int(pp)}|{s}'] = dict(n=int(m.sum()), resolved=float((out[m] == 0).mean()), merged=float((out[m] == 1).mean()),
                                              mislocated=float((out[m] == 2).mean()), none=float((out[m] == 3).mean()),
                                              rec_primary=float(f0[m].mean()), rec_partner=float(f1[m].mean()), mean_rows=float(nloc[m].mean()),
                                              rmse_lat_primary=float(np.sqrt(np.nanmean(e0[m, 0] ** 2 + e0[m, 1] ** 2))),
                                              rmse_z_primary=float(np.sqrt(np.nanmean(e0[m, 2] ** 2))))
    return rows


# ------------------------------------------------------------------------------------------------ bench error classes
def match_movie(gt, T, S_, edge=3.0, r_lat=250.0, r_ax=500.0):
    """bench.evaluate's matching with per-GT / per-row outcomes: returns tp_g [ngt] row index or -1, fp_rows (unmatched, not
    don't-care), pos mask (GT positives inside), fn mask"""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    inside = lambda x, y: (x >= edge) & (x < S_ - edge) & (y >= edge) & (y < S_ - edge)
    pos = (gt[:, 5] >= 0.5) & (gt[:, 4] >= 100) & inside(gt[:, 1], gt[:, 2])
    keep = inside(T['x'], T['y'])
    li = np.nonzero(keep)[0]
    byf = {}
    for i in li: byf.setdefault(int(T['frame'][i]), []).append(i)
    gtf = {}
    for j in range(len(gt)): gtf.setdefault(int(gt[j, 0]), []).append(j)
    tp_g = np.full(len(gt), -1); fp = []
    for f in set(byf) | set(gtf):
        P = np.array(byf.get(f, []), int); Gi = np.array(gtf.get(f, []), int)
        Gp = Gi[pos[Gi]] if len(Gi) else Gi; Gd = Gi[~pos[Gi]] if len(Gi) else Gi
        Pu = P
        if len(P) and len(Gp):
            dl = np.hypot((T['x'][P, None] - gt[None, Gp, 1]) * PX_X, (T['y'][P, None] - gt[None, Gp, 2]) * PX_Y)
            da = np.abs(T['z'][P, None] * PX_X - gt[None, Gp, 3] * 1000.0)
            C = np.where((dl < r_lat) & (da < r_ax), dl, 1e9)
            r, cc = linear_sum_assignment(C); ok = C[r, cc] < 1e8
            tp_g[Gp[cc[ok]]] = P[r[ok]]
            mp = np.ones(len(P), bool); mp[r[ok]] = False; Pu = P[mp]
        if len(Pu) and len(Gd):
            dd, _ = cKDTree(gt[Gd, 1:3]).query(np.stack([T['x'][Pu], T['y'][Pu]], 1)); Pu = Pu[dd > 1.5]
        fp += list(Pu)
    return tp_g, np.array(fp, int), pos


def nn_gt(gt):
    """per GT row: distance (px) to the nearest other GT emitter ON in the same frame (any on-fraction)"""
    from scipy.spatial import cKDTree
    nn = np.full(len(gt), np.inf)
    key = gt[:, 0] * 1000.0 + gt[:, 1]
    tr = cKDTree(np.stack([key, gt[:, 2]], 1))
    d, _ = tr.query(np.stack([key, gt[:, 2]], 1), k=2)
    return np.where(d[:, 1] < 500, d[:, 1], np.inf)


def classify(gt, T, S_):
    from scipy.spatial import cKDTree
    tp_g, fp, pos = match_movie(gt, T, S_)
    key = lambda f, x: f * 1000.0 + x
    tr_r = cKDTree(np.stack([key(T['frame'], T['x']), T['y']], 1))
    matched_rows = np.zeros(len(T['x']), bool); matched_rows[tp_g[tp_g >= 0]] = True
    fn = pos & (tp_g < 0)
    gq = np.stack([key(gt[:, 0], gt[:, 1]), gt[:, 2]], 1)
    near = tr_r.query_ball_point(gq[fn], 2.0)
    spare = np.array([any(not matched_rows[k] for k in L) for L in near], bool)
    tr_g = cKDTree(gq)
    gnear = tr_g.query_ball_point(gq[fn], 2.0)
    fn_idx = np.nonzero(fn)[0]
    nbr_tp = np.array([any((k != i) and tp_g[k] >= 0 for k in L) for i, L in zip(fn_idx, gnear)], bool)
    fn_cls = np.where(spare, 'mislocated', np.where(nbr_tp, 'merged', 'missed'))
    # FP classes
    fq = np.stack([key(T['frame'][fp], T['x'][fp]), T['y'][fp]], 1)
    gl = tr_g.query_ball_point(fq, 2.0) if len(fp) else []
    fp_cls = []
    for L in gl:
        L = [k for k in L if gt[k, 5] > 0]
        if any(tp_g[k] >= 0 for k in L): fp_cls.append('duplicate')
        elif any(pos[k] for k in L): fp_cls.append('mislocated')
        elif L: fp_cls.append('near dc')
        else: fp_cls.append('false')
    return tp_g, fp, pos, fn_idx, fn_cls, np.array(fp_cls)


def bench(a):
    B = f'{PS}/bench_v2'
    MOV = ['d1_p2500', 'd3_p2500', 'd8_p2500', 'd3_p800', 'd3_p6000']
    R = {}
    for mv in MOV:
        z = np.load(f'{B}/{mv}.npz'); gt = z['gt']; S_ = json.loads(str(z['info']))['size']
        nn = nn_gt(gt)
        for nm, pat, pm in parse_tables(a.tables):
            T0 = load_any(pat.format(mv=mv))
            # Jaccard vs threshold
            jt = {}
            for th in a.thr:
                if th < pm: continue
                T = sel(T0, th)
                tp_g, fp, pos = match_movie(gt, T, S_)
                ntp = int((tp_g >= 0).sum()); nfn = int(pos.sum()) - ntp
                jt[f'{th:.2f}'] = dict(J=ntp / max(ntp + len(fp) + nfn, 1), rec=ntp / max(pos.sum(), 1), prec=ntp / max(ntp + len(fp), 1))
            T = sel(T0, max(pm, a.p_op.get(nm, pm)))
            tp_g, fp, pos, fn_idx, fn_cls, fp_cls = classify(gt, T, S_)
            ntp = int((tp_g >= 0).sum()); npos = int(pos.sum())
            r = dict(J=ntp / (ntp + len(fp) + len(fn_idx)), recall=ntp / npos, precision=ntp / max(ntp + len(fp), 1), n_pos=npos,
                     fn={c: int((fn_cls == c).sum()) for c in ('missed', 'merged', 'mislocated')},
                     fp={c: int((fp_cls == c).sum()) for c in ('duplicate', 'mislocated', 'near dc', 'false')}, J_vs_thr=jt)
            fnm = np.zeros(len(gt), object); fnm[:] = ''; fnm[fn_idx] = fn_cls
            byph, bynn = {}, {}
            for lo, hi in ((100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 1e9)):
                m = pos & (gt[:, 4] >= lo) & (gt[:, 4] < hi)
                byph[f'{lo}-{hi:.0f}'] = dict(n=int(m.sum()), recall=float((tp_g[m] >= 0).mean()) if m.any() else np.nan,
                                             **{c: float((fnm[m] == c).mean()) if m.any() else np.nan for c in ('missed', 'merged', 'mislocated')})
            for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, np.inf)):
                m = pos & (nn >= lo) & (nn < hi)
                bynn[f'{lo}-{hi}'] = dict(n=int(m.sum()), recall=float((tp_g[m] >= 0).mean()) if m.any() else np.nan,
                                          **{c: float((fnm[m] == c).mean()) if m.any() else np.nan for c in ('missed', 'merged', 'mislocated')})
            r.update(by_phot=byph, by_nn=bynn)
            R[f'{mv}/{nm}'] = r
            jb = max(jt.items(), key=lambda kv: kv[1]['J']) if jt else ('', {'J': np.nan})
            print(mv, nm, f"J {r['J']:.3f} rec {r['recall']:.3f} prec {r['precision']:.3f} fn {r['fn']} fp {r['fp']} best J {jb[1]['J']:.3f} @ {jb[0]}", flush=True)
    json.dump(R, open(a.out, 'w'), indent=1)


@torch.no_grad()
def trainstats(a):
    """statistics of the SIMCODE plain training windows (PlainSim of the v2 config, 64 x 64, T = 3): centre-frame targets
    (onf >= 0.5, >= 100 e-) per px, their photons, context occupancy, nearest-neighbour distances (to any emitter ON in the
    centre frame); with the Poisson (uniform) expectation of the nn distances at the same density (DECODE's positions)"""
    from simcode.plain import config as pconf
    from simcode.plain.simulate import PlainSim
    c = pconf.load(CONFIG)
    ps = PlainSim(c['psf'], None, 64, 64, 3, **pconf.sim_kw(c))
    torch.manual_seed(3)
    ph, ctx, nn, dens, dens_all, frac_dc = [], [], [], [], [], []
    for _ in range(a.reps):
        em = ps.emitters(64)
        fr = torch.arange(3, device=dev, dtype=torch.float32)
        onf = (torch.minimum(em['t1'][:, None], fr[None] + 1) - torch.maximum(em['t0'][:, None], fr[None])).clamp(0, 1)
        phc = em['bright'] * onf[:, 1]
        inside = (em['x'] >= 0) & (em['x'] < 64) & (em['y'] >= 0) & (em['y'] < 64)
        on = onf[:, 1] > 0
        tgt = inside & (onf[:, 1] >= 0.5) & (phc >= 100)
        for b in range(64):
            mb = em['fov'] == b
            dens.append(float((tgt & mb).sum()) / 4096); dens_all.append(float((inside & on & mb).sum()) / 4096)
            frac_dc.append(float((inside & on & mb & ~tgt).sum()) / max(float((inside & on & mb).sum()), 1))
            q = torch.stack([em['x'][mb & on], em['y'][mb & on]], 1); t = torch.stack([em['x'][mb & tgt], em['y'][mb & tgt]], 1)
            if len(t) and len(q) > 1:
                d = torch.cdist(t, q); d[d < 1e-6] = 1e9
                nn.append(d.min(1).values.cpu())
        ph.append(phc[tgt].cpu()); ctx.append(((onf[tgt, 0] > 0).int() + (onf[tgt, 2] > 0).int()).cpu())
    ph, ctx, nn = torch.cat(ph).numpy(), torch.cat(ctx).numpy(), torch.cat(nn).numpy()
    dens, dens_all = np.array(dens), np.array(dens_all)
    # Poisson expectation of P(nn < r) at the same per-window ON density (all ON emitters), averaged over the windows
    pois = {r: float(np.mean(1 - np.exp(-dens_all * np.pi * r * r))) for r in (1, 2, 3)}
    R = dict(windows=len(dens), targets_per_px_mean=float(dens.mean()), on_per_px_mean=float(dens_all.mean()),
             frac_on_not_target=float(np.mean(frac_dc)), phot_frame_pct=dict(zip(('5', '25', '50', '75', '95'), np.percentile(ph, [5, 25, 50, 75, 95]).round(0).tolist())),
             frac_phot_lt_500=float((ph < 500).mean()), context_on=dict(none=float((ctx == 0).mean()), one=float((ctx == 1).mean()), both=float((ctx == 2).mean())),
             nn_lt={r: float((nn < r).mean()) for r in (1, 2, 3)}, nn_lt_poisson_same_density=pois,
             targets_per_window_64=float(dens.mean() * 4096))
    print(json.dumps(R, indent=1))
    json.dump(R, open(a.out, 'w'), indent=1)


@torch.no_grad()
def run_pint(a):
    """probe without retraining: SIMCODE plain v2 (detector + emitter network unchanged) with the row probability replaced by
    an INTEGRATED detector probability (as DECODE's SpatialIntegration): every pixel with p >= 0.05 gives its p to the
    nearest NMS candidate (select_subpixel, p >= 0.2, radius 0.7) whose point is < r_int px from the pixel's own point;
    p_int = min(1, sum); then candidates < r_dup px from a higher-p_int candidate are dropped (their mass added to it).
    Table npz (frame, x, y, z, sx, sy, sz, photons, p = p_int, p_raw) of all candidates with p_int >= 0.2."""
    import simcode.plain.run as RUN
    from simcode.plain import config as pconf
    from simcode.plain.train import Template, candidates
    from simcode.emitter.model import nbr_patches
    from simcode.layers.blocks import extract_patches
    c = pconf.load(CONFIG); T_ = c['window']; tc = T_ // 2
    det, head = RUN.load_model(f'{PS}/train/model_v2')
    col = Template.of_config(c)
    z = np.load(a.movie); M = z['frames']; n = len(M)
    out = {}
    for s in range(0, n, 24):
        e = min(s + 24, n); idx = np.clip(np.arange(s - 1, e + 1), 0, n - 1)
        fr = torch.from_numpy(M[idx].astype(np.float32)).to(dev)
        win = RUN.windows(fr, T_)
        cc, nbr, lgm = candidates(det, win)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            dd = det(win)
        dxy = dd['dxy'].float()
        kp = torch.isfinite(cc['logit'])
        b, iy, ix, x, y, lg = (cc[k][kp] for k in ('b', 'iy', 'ix', 'x', 'y', 'logit'))
        P = torch.sigmoid(lgm)
        B, H, W = P.shape
        yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
        X = xx + dxy[:, 0]; Y = yy + dxy[:, 1]
        pint = torch.zeros(len(b), device=dev)
        for bi in range(B):
            ci = torch.nonzero(b == bi)[:, 0]
            if len(ci) == 0: continue
            q = torch.nonzero(P[bi] >= 0.05)
            if len(q) == 0: continue
            qp = torch.stack([X[bi, q[:, 0], q[:, 1]], Y[bi, q[:, 0], q[:, 1]]], 1)
            d = torch.cdist(qp, torch.stack([x[ci], y[ci]], 1))
            dm, am = d.min(1)
            ok = dm < a.r_int
            pint.index_add_(0, ci[am[ok]], P[bi, q[ok, 0], q[ok, 1]])
        # duplicates: candidates < r_dup from a higher-p_int one in the same window
        keep = torch.ones(len(b), dtype=torch.bool, device=dev)
        if a.r_dup > 0:     # one pass: suppressed if a higher-p_int candidate is < r_dup; its mass goes to the highest such one
            add = torch.zeros_like(pint)
            for bi in range(B):
                ii = torch.nonzero(b == bi)[:, 0]
                if len(ii) < 2: continue
                pp_ = pint[ii] + 1e-6 * torch.arange(len(ii), device=dev)
                close = torch.cdist(torch.stack([x[ii], y[ii]], 1), torch.stack([x[ii], y[ii]], 1)) < a.r_dup
                hi = close & (pp_[None, :] > pp_[:, None])
                sup = hi.any(1)
                tgt = torch.where(hi, pp_[None, :].expand_as(hi), torch.full_like(hi, -1, dtype=pp_.dtype)).argmax(1)
                keep[ii[sup]] = False
                add.index_add_(0, ii[tgt[sup]], pint[ii[sup]])
            pint = pint + add
        pint = pint.clamp(max=1.0)
        m = keep & (pint >= 0.2)
        b, iy, ix, x, y, lg, pint = b[m], iy[m], ix[m], x[m], y[m], lg[m], pint[m]
        off = torch.stack([x - ix.float(), y - iy.float()], 1)
        pt = extract_patches(win, b, iy, ix)
        p_own = torch.sigmoid(lgm[b, iy, ix])
        nbp = nbr_patches(nbr, b, iy, ix, x, y, p_own)
        o = head(pt, None, off, col(off), nbp)
        sx, sy = o['lsxy'][:, 0].exp(), o['lsxy'][:, 1].exp()
        cols = dict(frame=(b + s).float(), x=x + o['dxy'][:, 0], y=y + o['dxy'][:, 1], z=o['z'], sx=sx, sy=sy,
                    sz=(o['lsz'].exp() ** 2 + (o['bz'][:, 0] * sx) ** 2 + (o['bz'][:, 1] * sy) ** 2).sqrt(), photons=o['I'][:, tc],
                    p=pint, p_raw=torch.sigmoid(lg.float()))
        for k, v in cols.items(): out.setdefault(k, []).append(v.float().cpu().numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}; out['frame'] = out['frame'].astype(np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out, info=json.dumps(dict(probe='p_int', r_int=a.r_int, r_dup=a.r_dup, movie=a.movie)))
    print('written', a.out, len(out['x']), 'rows')


def dedupe_rows(T, th, r, col='p_raw'):
    """rows with p >= th, then one-pass duplicate suppression: of two rows of the same frame < r px apart (final x, y) the one
    with the lower p is dropped (r = 0: none)"""
    from scipy.spatial import cKDTree
    m = T[col] >= th; T = {k: v[m] for k, v in T.items()}
    if r <= 0 or len(T['x']) < 2: return T
    k = T['frame'] * 1000.0 + T['x']
    pr = cKDTree(np.stack([k, T['y']], 1)).query_pairs(r, output_type='ndarray')
    p = T[col] + 1e-7 * np.arange(len(k))
    keep = np.ones(len(k), bool); keep[np.where(p[pr[:, 0]] < p[pr[:, 1]], pr[:, 0], pr[:, 1])] = False
    return {kk: v[keep] for kk, v in T.items()}


def dedupe(a):
    """probe without retraining: SIMCODE plain v2 rows (all candidates p >= 0.2, run_pint tables: p_raw = the detector p)
    with a lower threshold p_raw >= th and duplicate suppression at r px -> an npz table (p = p_raw) for the evaluations"""
    T = dedupe_rows(load_any(a.movie), a.th, a.r_dup)
    T['p'] = T['p_raw']
    np.savez(a.out, **T, info=json.dumps(dict(probe='dedupe', th=a.th, r_dup=a.r_dup, src=a.movie)))
    print('written', a.out, len(T['x']), 'rows')


def calib(a):
    """p calibration on the bench_v2 movies: rows of each table (name=pattern{mv}@p_min, column p) in p bins; precision =
    the fraction of the bin's rows that are Hungarian TPs (bench matching on all rows >= p_min, no duplicate suppression)"""
    B = f'{PS}/bench_v2'
    edges = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 1.01]
    R = {}
    for nm, pat, pm in parse_tables(a.tables):
        cnt = np.zeros(len(edges) - 1); tp = np.zeros(len(edges) - 1)
        for mv in ['d1_p2500', 'd3_p2500', 'd8_p2500', 'd3_p800', 'd3_p6000']:
            z = np.load(f'{B}/{mv}.npz'); gt = z['gt']
            T = sel(load_any(pat.format(mv=mv)), pm)
            tp_g, fp, pos = match_movie(gt, T, 128)
            ist = np.zeros(len(T['x']), bool); ist[tp_g[tp_g >= 0]] = True
            ins = (T['x'] >= 3) & (T['x'] < 125) & (T['y'] >= 3) & (T['y'] < 125)
            dc = ins.copy(); dc[fp] = False; dc[ist] = False          # rows near don't-care GT: excluded
            ok = ins & ~dc
            ix = np.clip(np.digitize(T['p'], edges) - 1, 0, len(edges) - 2)
            np.add.at(cnt, ix[ok], 1); np.add.at(tp, ix[ok & ist], 1)
        R[nm] = {f'{edges[i]:.2f}-{edges[i + 1]:.2f}': dict(n=int(cnt[i]), precision=float(tp[i] / cnt[i]) if cnt[i] else None) for i in range(len(cnt))}
        print(nm, ' '.join(f"{k}:{v['precision']:.2f}({v['n']})" for k, v in R[nm].items() if v['n']), flush=True)
    json.dump(R, open(a.out, 'w'), indent=1)


def sweep(a):
    """held-out choice of the post-processing: tables of all candidates (p >= 0.2) of the --movies (name=<bench npz>, table
    pattern --table with {mv}) and of the pairs movie (--pairs_movie, --pairs_table); for every p_min x dedupe_px
    (dedupe_rows on column p): Jaccard / recall / precision per movie (bench matching) and the pairs outcomes"""
    movies = dict(s_.split('=', 1) for s_ in a.movies)
    R = dict(bench={}, pairs={})
    for mv, path in movies.items():
        z = np.load(path); gt = z['gt']; S_ = json.loads(str(z['info']))['size']
        T0 = load_any(a.table.format(mv=mv))
        for th in a.pmins:
            for r in a.radii:
                T = dedupe_rows(T0, th, r, col='p')
                tp_g, fp, pos = match_movie(gt, T, S_)
                ntp = int((tp_g >= 0).sum()); npos = int(pos.sum())
                R['bench'][f'{mv}|{th}|{r}'] = dict(J=ntp / max(npos + len(fp), 1), recall=ntp / max(npos, 1), precision=ntp / max(ntp + len(fp), 1),
                                                   rows_per_frame=len(T['x']) / json.loads(str(z['info']))['frames'])
        print(mv, ' '.join(f"{th}/{r}:{R['bench'][f'{mv}|{th}|{r}']['J']:.3f}" for th in a.pmins for r in a.radii), flush=True)
    if a.pairs_movie:
        T0 = load_any(a.pairs_table)
        for th in a.pmins:
            for r in a.radii:
                R['pairs'][f'{th}|{r}'] = pair_rows(a.pairs_movie, dedupe_rows(T0, th, r, col='p'))
        print('pairs resolved 2000|0.5, 2000|1.0, 600|1.0:', ' '.join(f"{k}:{v['2000|0.5']['resolved']:.2f}/{v['2000|1.0']['resolved']:.2f}/{v['600|1.0']['resolved']:.2f}"
                                                                      for k, v in R['pairs'].items()), flush=True)
    json.dump(R, open(a.out, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('make', 'iso', 'pairs', 'bench', 'trainstats', 'run_pint', 'dedupe', 'calib', 'sweep'))
    ap.add_argument('--r_int', type=float, default=1.0); ap.add_argument('--r_dup', type=float, default=0.0); ap.add_argument('--th', type=float, default=0.4)
    ap.add_argument('--kind', default='iso1'); ap.add_argument('--reps', type=int, default=400); ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--movie'); ap.add_argument('--tables', nargs='*', default=[]); ap.add_argument('--out')
    ap.add_argument('--movies', nargs='*', default=[]); ap.add_argument('--table', default=''); ap.add_argument('--pairs_movie', default='')
    ap.add_argument('--pairs_table', default=''); ap.add_argument('--pmins', type=float, nargs='*', default=[0.35, 0.4, 0.45])
    ap.add_argument('--radii', type=float, nargs='*', default=[0.0, 0.7, 0.85, 1.0])
    ap.add_argument('--thr', type=float, nargs='*', default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument('--p_op', default='{}', help='json name -> operating p threshold of the error classes (default: the table p_min)')
    a = ap.parse_args()
    a.p_op = json.loads(a.p_op)
    dict(make=make, iso=iso, pairs=pairs, bench=bench, trainstats=trainstats, run_pint=run_pint, dedupe=dedupe, calib=calib, sweep=sweep)[a.cmd](a)


if __name__ == '__main__':
    main()
