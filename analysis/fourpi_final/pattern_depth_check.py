"""Per-file SIM pattern depth of the 4Pi pipeline: the single-window median (fourpi_pattern_phase.repattern_xy depth 'median', the
default) vs the two-window cross-cycle estimate (depth 'cross', the widefield fit_depth estimator) on one real file.

Runs stage A of simcode.processing.fourpi on the file (the config's front, default v10 as in v5), intercepts the pattern step (stage B)
and stops there (nothing is written next to the data). Reported per SIM angle: both estimates on the pipeline's selection (bright,
isolated, all frames on), per window-photon bin, and on a relaxed selection (window photons > 600) where the single-window bias
for dim emitters shows.

python analysis/fourpi_final/pattern_depth_check.py <config_resolved.json> --file 5 --out <dir> [--nframes 0] [--set key=value ...]
"""
import argparse, json, os, sys
import numpy as np


class _Stop(Exception):
    pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('config'); ap.add_argument('--file', type=int, default=5); ap.add_argument('--out', required=True)
    ap.add_argument('--nframes', type=int, default=0); ap.add_argument('--set', nargs='*', default=[])
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from simcode.processing import fourpi as FP, fourpi_pattern_phase as PP
    orig = PP.repattern_xy
    res = {}

    def hook(I, X, ref, sel, depth='median', w=None):
        out_med = orig(I, X, ref, sel)
        out_x = orig(I, X, ref, sel, depth='cross', w=w)
        Tsum = I.sum(1)
        res['pipeline_selection'] = dict(n=int(sel.sum()), **{f'angle{k}': dict(m_median=out_med[f'angle{k}']['m_median'],
                                         m_cross=out_x[f'angle{k}']['m_cross'], n_pairs=out_x[f'angle{k}']['n_pairs'],
                                         psi_deg=out_med[f'angle{k}']['psi_deg'], R=out_med[f'angle{k}']['R']) for k in range(2)})
        mI = I.mean(1)
        base = (res_nn['nn'] > 6) & (I.min(1) > 0.25*mI)
        for lo, hi in ((600, 1500), (1500, 3000), (3000, 6000), (6000, 1e9)):
            s = base & (Tsum >= lo) & (Tsum < hi)
            if s.sum() < 200: continue
            # pattern (k, psi) from the pipeline selection; depth of the bin's rows with those
            om = orig(I, X, out_med, s)
            ox = orig(I, X, out_med, s, depth='cross', w=w)
            res[f'bin_{int(lo)}_{int(min(hi, 1e6))}'] = dict(n=int(s.sum()), **{f'angle{k}': dict(m_median=om[f'angle{k}']['m_median'],
                                                             m_cross=ox[f'angle{k}']['m_cross'], n_pairs=ox[f'angle{k}']['n_pairs']) for k in range(2)})
        s = base & (Tsum >= 600)
        om, ox = orig(I, X, out_med, s), orig(I, X, out_med, s, depth='cross', w=w)
        res['relaxed_600'] = dict(n=int(s.sum()), **{f'angle{k}': dict(m_median=om[f'angle{k}']['m_median'], m_cross=ox[f'angle{k}']['m_cross'],
                                                               n_pairs=ox[f'angle{k}']['n_pairs']) for k in range(2)})
        raise _Stop()

    res_nn = {}
    orig_solve = FP.solve_file

    def solve_hook(R, *args, **kw):
        res_nn['nn'] = R['nn']
        return orig_solve(R, *args, **kw)
    FP.solve_file = solve_hook
    PP.repattern_xy = hook
    sets = list(a.set) + ['pattern_depth="cross"']
    try:
        FP.main([a.config, '--files', str(a.file), '--nframes', str(a.nframes), '--out', os.path.join(a.out, 'process_scratch'), '--redo', '1',
                 '--set', *sets])
    except _Stop:
        pass
    res.update(config=a.config, file=a.file, nframes=a.nframes, set=a.set)
    fo = os.path.join(a.out, f'pattern_depth_{a.file:03d}.json')
    json.dump(res, open(fo, 'w'), indent=1)
    for k, v in res.items():
        if isinstance(v, dict) and 'angle0' in v:
            print(f'{k:20s} n {v["n"]:7d}  ' + '  '.join(f'angle {i}: median {v[f"angle{i}"]["m_median"]:.3f} cross {v[f"angle{i}"]["m_cross"]:.3f} '
                                                       f'({v[f"angle{i}"]["n_pairs"]} pairs)' for i in range(2)), flush=True)
    print('->', fo)


if __name__ == '__main__':
    main()
