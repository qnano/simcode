"""
Detector loss ablation: held-out evaluation of pass-1 detectors on the same fixed simulated batches.

Held-out: n batches of the pass-1 training mix (TrainingBatches.detector_batch, em_photons = EM_PHOTONS, 64 x 64 px, 6 frames),
generated once with a fixed seed and saved (--hold; made when missing).
Per detector: the NMS candidates (p_min 0.02, radius 0.7 px, as in processing), then for every threshold t in 0.02..0.98:
one-to-one matching within 1 px against all active GT emitters (>= any on-fraction), and
  recall   of the labelled emitters (>= 1 on-frame, >= 60 photons), interior (4 px margin), per nn bin x photon bin;
  fp       unmatched interior candidates per window;
  rmse     offset error (px) of the matched candidates with >= 200 photons; z2 = mean (err / sigma)^2 per axis;
and the reliability of p at t = 0.02 (fraction of candidates matched per p bin).
usage: python analysis/detector_loss/eval_ablation.py --calib <psf json> --hold <hold.pt> --out <json> <name>=<ckpt> ...
"""
import argparse, json, os
import numpy as np, torch
from simcode.simulate.batches import TrainingBatches, EM_PHOTONS
from simcode.simulate.targets import gt_nn
from simcode.detector.model import load as load_det
from simcode.detector.select import select_points
from simcode.benchmark.gate_scenes_report import match

THR = [round(float(t), 2) for t in np.arange(0.02, 0.99, 0.02)]
PH = ((60, 200), (200, 700), (700, 2000), (2000, 1e9))
NN = ((0, 1), (1, 1.5), (1.5, 2.5), (2.5, 4), (4, 1e9))
PB = (0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)
MARGIN, S = 4, 64


def make_hold(calib, n, nb, seed):
    gen = TrainingBatches(S, S, 6, seed=seed, calib=[calib])
    torch.manual_seed(seed)
    H = []
    for _ in range(n):
        o = gen.detector_batch(nb, em_photons=EM_PHOTONS)
        g = o['gt']
        H.append(dict(frames=o['frames'].float().cpu(), nb=nb,
                      gt={k: g[k].cpu() for k in ('x', 'y', 'fov', 'phot', 'onf')}))
    return H


@torch.no_grad()
def evaluate(ck, H):
    net, _ = load_det(ck)
    C, G = [], []
    for i, h in enumerate(H):
        nb = h['nb']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = net(h['frames'].cuda())
        c = select_points(out, k=1024, p_min=THR[0])
        keep = torch.isfinite(c['logit'])
        b, iy, ix = c['b'][keep], c['iy'][keep], c['ix'][keep]
        sig = out['log_sig'].float()[b, iy, ix].exp()
        C.append(np.c_[(b + i * nb).cpu().numpy(), c['x'][keep].cpu().numpy(), c['y'][keep].cpu().numpy(),
                       torch.sigmoid(c['logit'][keep]).cpu().numpy(), sig.cpu().numpy()])
        g = {k: v.cuda() for k, v in h['gt'].items()}
        act = g['onf'].sum(1) > 0
        nnd = gt_nn(g)
        G.append(np.c_[(g['fov'] + i * nb).cpu().numpy(), g['x'].cpu().numpy(), g['y'].cpu().numpy(),
                       g['phot'].sum(1).cpu().numpy(), g['onf'].sum(1).cpu().numpy(), nnd.cpu().numpy()][act.cpu().numpy()])
    C = np.concatenate(C); G = np.concatenate(G)
    nwin = sum(h['nb'] for h in H)
    inter = lambda x, y: (x >= MARGIN) & (x < S - MARGIN) & (y >= MARGIN) & (y < S - MARGIN)
    gin = inter(G[:, 1], G[:, 2]); cin = inter(C[:, 1], C[:, 2])
    lab = gin & (G[:, 4] >= 1) & (G[:, 3] >= 60)
    # window density: labelled emitters per interior px^2 -> bins
    dw = np.bincount(G[lab, 0].astype(int), minlength=nwin) / (S - 2 * MARGIN) ** 2
    DB = ((0, 0.005), (0.005, 0.02), (0.02, 1.0))
    dbin_g = np.digitize(dw[G[:, 0].astype(int)], [0.005, 0.02]); dbin_c = np.digitize(dw[C[:, 0].astype(int)], [0.005, 0.02])
    nwin_d = np.bincount(np.digitize(dw, [0.005, 0.02]), minlength=3)
    res = dict(thr=THR, n_win=nwin, recall={}, recall200=[], fp=[], rmse=[], z2=[], n_lab=int(lab.sum()), bins={},
               dens_bins=[list(d) for d in DB], n_win_dens=nwin_d.tolist(), fp_dens=[[], [], []], recall200_dens=[[], [], []])
    for a, bb in NN:
        for pl, ph in PH:
            m = lab & (G[:, 5] >= a) & (G[:, 5] < bb) & (G[:, 3] >= pl) & (G[:, 3] < ph)
            res['bins'][f'nn{a}-{bb:g}|ph{pl}-{ph:g}'] = int(m.sum())
    for t in THR:
        s = C[:, 3] >= t; Ct = C[s]
        og = match(G[:, 0].astype(int), G[:, 1], G[:, 2], Ct[:, 0].astype(int), Ct[:, 1], Ct[:, 2], 1.0)
        hit = np.zeros(len(G), bool); hit[og[og >= 0]] = True
        res['fp'].append(float(((og < 0) & cin[s]).sum() / nwin))
        for a, bb in NN:
            for pl, ph in PH:
                m = lab & (G[:, 5] >= a) & (G[:, 5] < bb) & (G[:, 3] >= pl) & (G[:, 3] < ph)
                res['recall'].setdefault(f'nn{a}-{bb:g}|ph{pl}-{ph:g}', []).append(float(hit[m].mean()) if m.any() else None)
        m200 = lab & (G[:, 3] >= 200)
        res['recall200'].append(float(hit[m200].mean()))
        for k in range(3):
            res['fp_dens'][k].append(float(((og < 0) & cin[s] & (dbin_c[s] == k)).sum() / max(nwin_d[k], 1)))
            mk = m200 & (dbin_g == k)
            res['recall200_dens'][k].append(float(hit[mk].mean()) if mk.any() else None)
        mm = og >= 0; gi = og[mm]; ok = G[gi, 3] >= 200
        e = np.c_[Ct[mm, 1] - G[gi, 1], Ct[mm, 2] - G[gi, 2]][ok]
        res['rmse'].append(float(np.sqrt((e ** 2).sum(1).mean())))
        res['z2'].append(float(((e / Ct[mm][ok, 4:5]) ** 2).mean()))
        if t == THR[0]:
            matched = mm
    res['calib'] = []
    for lo, hi in zip(PB[:-1], PB[1:]):
        m = (C[:, 3] >= lo) & (C[:, 3] < hi) & cin
        res['calib'].append(dict(lo=lo, hi=min(hi, 1.0), n=int(m.sum()), p_mean=float(C[m, 3].mean()) if m.any() else None,
                                 frac_true=float(matched[m].mean()) if m.any() else None))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', required=True)
    ap.add_argument('--hold', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('dets', nargs='+')
    a = ap.parse_args()
    if os.path.isfile(a.hold):
        H = torch.load(a.hold, weights_only=True)
    else:
        H = make_hold(a.calib, a.n, 16, a.seed); torch.save(H, a.hold)
    R = json.load(open(a.out)) if os.path.isfile(a.out) else {}
    for d in a.dets:
        name, ck = d.split('=', 1)
        R[name] = evaluate(ck, H); R[name]['ckpt'] = ck
        json.dump(R, open(a.out, 'w'), indent=1)
        i3 = R[name]['thr'].index(0.3)
        print(name, 'recall200@0.3', round(R[name]['recall200'][i3], 4), 'fp/win', round(R[name]['fp'][i3], 3),
              'rmse', round(R[name]['rmse'][i3], 4), flush=True)


if __name__ == '__main__':
    main()
