"""Simulated benchmark movies of the plain-SMLM mode (sim first): a movie of n frames of S x S px with the training
simulator's physics (simcode/plain/simulate.PlainSim: blinking emitters with continuous on-times over the WHOLE movie,
filaments, the config's PSF and EMCCD camera, a static structured background), the ground truth per frame, and the
evaluation of a localization table against it.

  make   python analysis/plain_smlm/bench.py make --config <plain.yaml> --out <movie.npz> --dens 0.002 --phot 2500 --bg 23
  eval   python analysis/plain_smlm/bench.py eval --movie <movie.npz> --locs <dir>/locs_plain.hdf5 [--p_min 0.5]

Evaluation (per frame, one-to-one matching, Hungarian, within 250 nm lateral and 500 nm axial as the 3D challenge):
GT positives = emitters with >= 0.5 of the frame on and >= 100 photons in it (others are 'don't care': an unmatched
localization within 1.5 px of one is neither TP nor FP); Jaccard, recall, precision, lateral / axial RMSE of the
matches (nm), efficiency E = 1 - sqrt((100 (1 - J))^2 + alpha^2 RMSE^2) of the challenge (alpha_lat = 1, alpha_ax = 0.5
/ nm), sigma calibration: rms z-score of x, y, z with the predicted sd; by photon bin."""
import argparse, json, math, os
import numpy as np, torch


def make(a):
    from simcode.plain import config as pconf
    from simcode.plain.simulate import PlainSim
    c = pconf.load(a.config)
    torch.manual_seed(a.seed)
    S, n, blk = a.size, a.frames, 50
    full = PlainSim(c['psf'], c['psf_weights'], S, S, n, **pconf.sim_kw(c))
    em = full.emitters(1, dens=a.dens, tau=a.tau, phot=a.phot)
    bsim = PlainSim(c['psf'], c['psf_weights'], S, S, blk, **dict(pconf.sim_kw(c), blur_px=(0.0, 0.0)))
    bg = full.background(1, a.bg)[:, :1]                                         # static structured bg [1,1,S,S]
    frames = np.zeros((n, S, S), np.float32); G = []
    for b0 in range(0, n, blk):
        m = (em['t1'] > b0) & (em['t0'] < b0 + blk)
        sub = {k: v[m] for k, v in em.items()}
        sub['t0'] = sub['t0'] - b0; sub['t1'] = sub['t1'] - b0
        img, onf, phot = bsim.render(1, sub)
        fr = bsim.camera(img + bg)
        frames[b0:b0 + blk] = fr[0].cpu().numpy()
        idx = torch.nonzero(onf > 0)
        e, t = idx[:, 0], idx[:, 1]
        G.append(np.stack([(t + b0).cpu().numpy(), sub['x'][e].cpu().numpy(), sub['y'][e].cpu().numpy(), sub['z'][e].cpu().numpy(),
                           phot[e, t].cpu().numpy(), onf[e, t].cpu().numpy(), torch.nonzero(m)[:, 0][e].cpu().numpy()], 1))
    G = np.concatenate(G)
    np.savez(a.out, frames=frames, gt=G, gt_cols=np.array(['frame', 'x', 'y', 'z_um', 'phot', 'onf', 'emitter']),
             info=json.dumps(dict(dens=a.dens, phot=a.phot, bg=a.bg, tau=a.tau, size=S, frames=n, seed=a.seed, config=a.config,
                                  pixel_nm=c['pixel_nm'])))
    print('written', a.out, frames.shape, len(G), 'GT emitter-frames', f'{(G[:, 5] >= 0.5).sum() / n:.1f} on / frame')


def evaluate(gt, L, px_nm, r_lat=250.0, r_ax=500.0, p_min=0.5, edge=3.0, S=None):
    """px_nm: nm per px, or a pair (x, y) for non-square pixels (z of the table in px of the x pixel)"""
    pxx, pxy = (px_nm, px_nm) if np.ndim(px_nm) == 0 else px_nm
    px_nm = pxx
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    pos = gt[:, 5] >= 0.5
    pos &= gt[:, 4] >= 100
    f_p, x_p, y_p, z_p = L['frame'], L['x'], L['y'], L['z']
    keep = L['p'] >= p_min
    if S is not None:
        inside = lambda x, y: (x >= edge) & (x < S - edge) & (y >= edge) & (y < S - edge)
        keep &= inside(x_p, y_p); dc_edge = ~inside(gt[:, 1], gt[:, 2])
    else:
        dc_edge = np.zeros(len(gt), bool)
    li = np.nonzero(keep)[0]
    byf = {}
    for i in li: byf.setdefault(int(f_p[i]), []).append(i)
    gtf = {}
    for j in range(len(gt)): gtf.setdefault(int(gt[j, 0]), []).append(j)
    TP, FP, FN = [], 0, 0
    for f in set(byf) | set(gtf):
        P = np.array(byf.get(f, []), int); Gi = np.array(gtf.get(f, []), int)
        Gp = Gi[pos[Gi] & ~dc_edge[Gi]] if len(Gi) else Gi
        Gd = Gi[~(pos[Gi] & ~dc_edge[Gi])] if len(Gi) else Gi
        if len(P) and len(Gp):
            dl = np.hypot((x_p[P, None] - gt[None, Gp, 1]) * pxx, (y_p[P, None] - gt[None, Gp, 2]) * pxy)
            da = np.abs(z_p[P, None] * px_nm - gt[None, Gp, 3] * 1000.0)
            C = np.where((dl < r_lat) & (da < r_ax), dl, 1e9)
            r, cc = linear_sum_assignment(C); ok = C[r, cc] < 1e8
            TP += list(zip(P[r[ok]], Gp[cc[ok]]))
            mp = np.ones(len(P), bool); mp[r[ok]] = False; Pu = P[mp]
            FN += int(len(Gp) - ok.sum())
        else:
            Pu = P; FN += len(Gp)
        if len(Pu) and len(Gd):
            t = cKDTree(gt[Gd, 1:3]); dd, _ = t.query(np.stack([x_p[Pu], y_p[Pu]], 1))
            Pu = Pu[dd > 1.5]
        FP += len(Pu)
    TP = np.array(TP, int).reshape(-1, 2)
    nT = len(TP); J = nT / max(nT + FP + FN, 1)
    li_, gi = TP[:, 0], TP[:, 1]
    ex = (x_p[li_] - gt[gi, 1]) * pxx; ey = (y_p[li_] - gt[gi, 2]) * pxy; ez = z_p[li_] * pxx - gt[gi, 3] * 1000.0
    rl = float(np.sqrt(np.mean(ex ** 2 + ey ** 2))); ra = float(np.sqrt(np.mean(ez ** 2)))
    out = dict(jaccard=J, recall=nT / max(nT + FN, 1), precision=nT / max(nT + FP, 1), n_tp=nT, n_fp=FP, n_fn=FN,
               rmse_lat_nm=rl, rmse_ax_nm=ra, rmse_x_nm=float(np.sqrt(np.mean(ex ** 2))), rmse_y_nm=float(np.sqrt(np.mean(ey ** 2))),
               bias_z_nm=float(np.mean(ez)),
               rsd_x_nm=float(1.4826 * np.median(np.abs(ex - np.median(ex)))), rsd_y_nm=float(1.4826 * np.median(np.abs(ey - np.median(ey)))),
               rsd_z_nm=float(1.4826 * np.median(np.abs(ez - np.median(ez)))), frac_lat_gt_60nm=float(np.mean(np.hypot(ex, ey) > 60)),
               eff_lat=1 - math.sqrt((100 * (1 - J)) ** 2 + rl ** 2) / 100, eff_ax=1 - math.sqrt((100 * (1 - J)) ** 2 + (0.5 * ra) ** 2) / 100)
    if 'sx' in L:
        zx = ex / (L['sx'][li_] * pxx); zy = ey / (L['sy'][li_] * pxy); zz = ez / (L['sz'][li_] * pxx)
        out.update(zrms_x=float(np.sqrt(np.mean(zx ** 2))), zrms_y=float(np.sqrt(np.mean(zy ** 2))), zrms_z=float(np.sqrt(np.mean(zz ** 2))),
                   zrms_x_robust=float(1.4826 * np.median(np.abs(zx))), zrms_z_robust=float(1.4826 * np.median(np.abs(zz))))
        ph = gt[gi, 4]; bins = {}
        for lo, hi in ((0, 1000), (1000, 3000), (3000, 1e9)):
            m = (ph >= lo) & (ph < hi)
            if m.sum() > 20:
                bins[f'{lo}-{hi:.0f}'] = dict(n=int(m.sum()), rmse_lat_nm=float(np.sqrt(np.mean(ex[m] ** 2 + ey[m] ** 2))),
                                              rsd_x_nm=float(1.4826 * np.median(np.abs(ex[m] - np.median(ex[m])))),
                                              rsd_z_nm=float(1.4826 * np.median(np.abs(ez[m] - np.median(ez[m])))),
                                              rmse_ax_nm=float(np.sqrt(np.mean(ez[m] ** 2))), zrms_x=float(np.sqrt(np.mean(zx[m] ** 2))),
                                              zrms_z=float(np.sqrt(np.mean(zz[m] ** 2))), sd_pred_x_nm=float(np.median(L['sx'][li_][m])) * pxx,
                                              sd_pred_z_nm=float(np.median(L['sz'][li_][m])) * pxx)
        out['by_photons'] = bins
    if 'photons' in L:
        out['photon_ratio_median'] = float(np.median(L['photons'][li_] / np.maximum(gt[gi, 4], 1)))
    return out


def load_table(path):
    from simcode.dataset import Dataset
    ds = Dataset.load(path); F = ds.numpy()
    L = dict(frame=F['frame'], x=F['pos'][:, 0], y=F['pos'][:, 1], z=F['pos'][:, 2], p=F['score'], photons=F['photons'])
    if 'crlb' in F: L.update(sx=F['crlb'][:, 0], sy=F['crlb'][:, 1], sz=F['crlb'][:, 2])
    return L, (float(ds.pixel_nm), float(ds.meta.get('pixel_nm_y') or ds.pixel_nm))


def ev(a):
    z = np.load(a.movie); info = json.loads(str(z['info']))
    L, px = load_table(a.locs)
    r = dict(info, **evaluate(z['gt'], L, px, p_min=a.p_min, S=info['size']))
    print(json.dumps(r, indent=1))
    if a.out: json.dump(r, open(a.out, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('make', 'eval'))
    ap.add_argument('--config'); ap.add_argument('--out', default='')
    ap.add_argument('--size', type=int, default=128); ap.add_argument('--frames', type=int, default=2000)
    ap.add_argument('--dens', type=float, default=0.002); ap.add_argument('--phot', type=float, default=2500.0)
    ap.add_argument('--bg', type=float, default=23.0); ap.add_argument('--tau', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--movie'); ap.add_argument('--locs'); ap.add_argument('--p_min', type=float, default=0.5)
    a = ap.parse_args()
    make(a) if a.cmd == 'make' else ev(a)


if __name__ == '__main__':
    main()
