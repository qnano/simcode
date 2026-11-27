"""Paired held-out comparison of the fit_angle.py models: per-window NLL differences (window bootstrap and file-cluster
bootstrap 95 % CI), share of windows improved, x / y / z differences between models, CRLB medians.
  python compare.py <fit dir> [pairs like C:B B:A ...]"""
import json, sys
import numpy as np

PX = 128.0


def boot(x, groups=None, n=4000, seed=0):
    r = np.random.default_rng(seed)
    if groups is None:
        m = len(x); bs = np.array([x[r.integers(0, m, m)].mean() for _ in range(n)])
    else:
        ug = np.unique(groups); idx = [np.nonzero(groups == g)[0] for g in ug]
        bs = np.array([np.concatenate([idx[i] for i in r.integers(0, len(ug), len(ug))]) for _ in range(n)], dtype=object)
        bs = np.array([x[b].mean() for b in bs])
    return np.percentile(bs, [2.5, 97.5])


def main():
    od = sys.argv[1]
    R = json.load(open(f'{od}/fit_results.json'))
    pairs = [p.split(':') for p in sys.argv[2:]] or [('A', 'A0'), ('B', 'A'), ('C', 'B'), ('C', 'A'), ('D', 'B'), ('C', 'D'),
                                                     ('Bt', 'B'), ('Ct', 'Bt'), ('Ct', 'C')]
    T = {k: np.load(f'{od}/test_{k}.npz') for k in R}
    out = {}
    for a, b in pairs:
        if a not in T or b not in T: continue
        d = T[b]['nll'] - T[a]['nll']                  # > 0: model a better
        f = T[a]['fidx']
        ci, cif = boot(d), boot(d, f)
        dz = (T[a]['th'][:, 2] - T[b]['th'][:, 2]) * 1000; dx = (T[a]['th'][:, 0] - T[b]['th'][:, 0]) * PX
        dy = (T[a]['th'][:, 1] - T[b]['th'][:, 1]) * PX
        fr = np.abs(dz) > 120                          # fit moved to another fringe
        szb = T[b]['crlb'][:, 2] * 1000
        o = dict(mean_gain_nats=float(d.mean()), ci95_window=ci.tolist(), ci95_file_cluster=cif.tolist(), median=float(np.median(d)),
                 frac_better=float((d > 0).mean()), total=float(d.sum()), n=int(len(d)),
                 dz_nm_mean=float(dz[~fr].mean()), dz_nm_sd=float(dz[~fr].std()), dz_over_crlbz_sd=float((dz[~fr] / szb[~fr]).std()),
                 dz_over_crlbz_mean=float((dz[~fr] / szb[~fr]).mean()),
                 dx_nm_mean=float(dx[~fr].mean()), dx_nm_sd=float(dx[~fr].std()), dy_nm_mean=float(dy[~fr].mean()), dy_nm_sd=float(dy[~fr].std()),
                 frac_fringe_change=float(fr.mean()))
        out[f'{a}_vs_{b}'] = o
        print(f'{a} vs {b}: gain {o["mean_gain_nats"]:+.3f} nats/window [{ci[0]:+.3f}, {ci[1]:+.3f}] (file-cluster [{cif[0]:+.3f}, {cif[1]:+.3f}]), '
              f'better {o["frac_better"]:.3f}; dz {o["dz_nm_mean"]:+.2f} +- {o["dz_nm_sd"]:.2f} nm ({o["dz_over_crlbz_sd"]:.2f} CRLB SD), '
              f'dx {o["dx_nm_mean"]:+.2f} +- {o["dx_nm_sd"]:.2f}, dy {o["dy_nm_mean"]:+.2f} +- {o["dy_nm_sd"]:.2f} nm, fringe changes {o["frac_fringe_change"]:.4f}')
    for k, v in R.items():
        print(k, 'test NLL', round(v['test_nll'], 1), 'CRLB median x/y/z nm', np.round(v['crlb_med_nm'], 3).tolist(), 's', round(v['s'], 3),
              'delta', np.round(v['delta_deg'], 2).tolist(), 'tau', np.round(v['tau_rel'], 3).tolist())
    json.dump(out, open(f'{od}/compare.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
