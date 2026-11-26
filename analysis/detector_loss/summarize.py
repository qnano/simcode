"""
Detector loss ablation: tables and figure from eval.json (eval_ablation.py).

Operating points: (a) the processing threshold p >= 0.3; (b) matched false positives: each detector's threshold moved so
that its false positives per window equal the baseline's at p >= 0.3 (linear interpolation along its threshold curve), which
removes differences that only shift the probability scale (alpha, focal exponent).
usage: python analysis/detector_loss/summarize.py <eval.json> <out prefix>
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['base_s0', 'base_s1', 'shipped', 'alpha05', 'gamma0', 'nnw0', 'normvalid', 'dimneg', 'dimpos', 'plain']
LABEL = {'base_s0': 'recipe (seed 0)', 'base_s1': 'recipe (seed 1)', 'shipped': 'shipped m1809 detector',
         'alpha05': 'alpha 0.5 (no class weight)', 'gamma0': 'gamma 0 (no focal factor)', 'nnw0': 'no close-pair weights',
         'normvalid': '/ valid pixels instead of / N_pos', 'dimneg': "dim emitters = negatives", 'dimpos': 'dim emitters = positives',
         'plain': 'plain BCE (alpha 0.5, gamma 0, no nn weights, / pixels)'}
NNB = [('nn0-1', '< 1'), ('nn1-1.5', '1-1.5'), ('nn1.5-2.5', '1.5-2.5'), ('nn2.5-4', '2.5-4'), ('nn4-1e+09', '> 4')]


def at_fp(r, fp0, ys):
    """value of the curve ys (per threshold) where the detector's fp per window equals fp0"""
    fp = np.array(r['fp']); y = np.array([np.nan if v is None else v for v in ys], float)
    o = np.argsort(fp)
    return float(np.interp(fp0, fp[o], y[o]))


def nn_recall(r, nb, idx=None, fp0=None):
    """recall of labelled emitters >= 200 photons in nn bin nb (photon bins pooled by count)"""
    num = den = 0.0
    for k, v in r['recall'].items():
        a, ph = k.split('|')
        if a != nb or ph == 'ph60-200': continue
        n = r['bins'][k]
        if n == 0: continue
        val = v[idx] if idx is not None else at_fp(r, fp0, v)
        num += n * val; den += n
    return num / den if den else float('nan')


def ece(r):
    c = [b for b in r['calib'] if b['n']]
    n = sum(b['n'] for b in c)
    return sum(b['n'] * abs(b['p_mean'] - b['frac_true']) for b in c) / n


def main():
    R = json.load(open(sys.argv[1])); pre = sys.argv[2]
    names = [n for n in ORDER if n in R]
    i3 = R[names[0]]['thr'].index(0.3)
    base = [n for n in ('base_s0', 'base_s1') if n in R]
    fp0 = float(np.mean([R[n]['fp'][i3] for n in base]))
    L = ['# Detector loss ablation', '', f"Held-out: {R[names[0]]['n_win']} windows of 64 x 64 px (pass-1 training mix), "
         f"{R[names[0]]['n_lab']} labelled emitters. Recall: labelled emitters >= 200 photons, matched one-to-one within 1 px.", '',
         f'## (a) At p >= 0.3 (processing threshold)', '',
         '| detector | recall | FP / window | FP / window sparse / mid / dense | offset RMSE (px) | (err/sigma)^2 | ECE of p |',
         '|---|---|---|---|---|---|---|']
    for n in names:
        r = R[n]
        fpd = ' / '.join(f'{f[i3]:.1f}' for f in r['fp_dens'])
        L.append(f"| {LABEL.get(n, n)} | {r['recall200'][i3]:.4f} | {r['fp'][i3]:.1f} | {fpd} | {r['rmse'][i3]:.3f} | "
                 f"{r['z2'][i3]:.2f} | {ece(r):.3f} |")
    L += ['', f'## (b) At matched false positives ({fp0:.1f} per window, the recipe\'s at p >= 0.3)', '',
          '| detector | threshold | recall | ' + ' | '.join(f'nn {b}' for _, b in NNB) + ' |',
          '|---|---|---|' + '---|' * len(NNB)]
    for n in names:
        r = R[n]
        t = at_fp(r, fp0, r['thr'])
        rec = at_fp(r, fp0, r['recall200'])
        L.append(f"| {LABEL.get(n, n)} | {t:.2f} | {rec:.4f} | " + ' | '.join(f'{nn_recall(r, k, fp0=fp0):.3f}' for k, _ in NNB) + ' |')
    L += ['', 'nn bin counts (>= 200 photons): ' + ', '.join(
        f"{b}: {sum(v for k, v in R[names[0]]['bins'].items() if k.startswith(k0 + '|') and 'ph60-200' not in k)}" for k0, b in NNB)]
    open(pre + '.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for n in names:
        r = R[n]; ls = '-' if n.startswith('base') or n == 'shipped' else '--'
        ax[0].plot(r['fp'], r['recall200'], ls, label=LABEL.get(n, n), lw=1.4)
        ax[0].plot(r['fp'][i3], r['recall200'][i3], 'o', ms=3, color=ax[0].lines[-1].get_color())
        c = [b for b in r['calib'] if b['n']]
        ax[2].plot([b['p_mean'] for b in c], [b['frac_true'] for b in c], 'o' + ls, ms=3, lw=1, label=LABEL.get(n, n))
    ax[0].set_xscale('log'); ax[0].set_xlabel('false positives per window'); ax[0].set_ylabel('recall (>= 200 photons)')
    ax[0].axvline(fp0, color='0.6', lw=0.8); ax[0].set_title('threshold sweep (dot: p = 0.3)')
    x = np.arange(len(NNB)); w = 0.8 / len(names)
    for j, n in enumerate(names):
        ax[1].bar(x + (j - len(names) / 2) * w, [nn_recall(R[n], k, fp0=fp0) for k, _ in NNB], w, label=LABEL.get(n, n))
    ax[1].set_xticks(x); ax[1].set_xticklabels([f'nn {b} px' for _, b in NNB]); ax[1].set_ylabel('recall at matched FP')
    ax[1].set_ylim(0, 1); ax[1].set_title('recall by nearest-neighbour distance')
    ax[2].plot([0, 1], [0, 1], color='0.6', lw=0.8); ax[2].set_xlabel('predicted p'); ax[2].set_ylabel('fraction of candidates that are true')
    ax[2].set_title('calibration of p'); ax[2].legend(fontsize=7, loc='upper left')
    fig.tight_layout(); fig.savefig(pre + '.png', dpi=150); fig.savefig(pre + '.svg')


if __name__ == '__main__':
    main()
