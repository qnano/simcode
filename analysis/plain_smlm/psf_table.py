"""PSF comparison table of Tubulin-A647-3D (markdown): bead vectorial fits (z step, NA, held-out pseudo-stack NLL), the
in-situ fits (training NLL, focus, heights, blur), the held-out comparison on the same cb1 track samples (insitu.py heldout
cmp) and the microtubule ruler (insitu.py ruler cmp) -> out/plain_smlm/psf/PSF_TABLE.md (+ .json)."""
import json, os
import numpy as np

P = '/home/jc/simcode2/out/plain_smlm/psf'


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    L = ['# PSF comparison, Tubulin-A647-3D (SMLM challenge 2016 real 3D data)', '']
    L += ['## Bead z-stack, vectorial fit (torch-psf ZStackEstimator; 7 beads; pseudo-stacks chip x < 260 (0) / >= 260 (1))', '',
          '| fit | stage sign | iters | held out | NA | z step fitted (nm/plane, start) | NLL/px train | NLL/px held out | chi2 median held out |',
          '|---|---|---|---|---|---|---|---|---|']
    for n in ('s1_ho1', 's-1_ho1', 's1_ho1_i2k', 's-1_ho1_i2k', 's1_ho1_dz5', 's1_ho0_i400', 's1_ho0_i2k', 'all_i400', 'all'):
        r = jl(f'{P}/beads/beads_{n}.json')
        if not r: continue
        f = lambda v, d=4: '-' if v is None else ('%.' + str(d) + 'f') % v
        L.append(f"| {n} | {r['sign']:+.0f} | {r['args']['iters']} | {r['holdout'] if r['holdout'] is not None else 'none'} | {r['NA']:.3f} | "
                 f"{r['dz_fit_nm']:.2f} ({r['dz_assumed_nm']:.0f}) | {r['nll_per_px']:.2f} | {f(r['heldout_nll_per_px'], 2)} | {f(r['heldout_chi2_median'], 1)} |")
    L += ['', '## In-situ vectorial fits (track samples, checkerboard cb0, 8000 samples; Zernike 5-21 + focus; heights 0 .. 1.6 um)', '',
          '| fit | start | NLL/px | focus (um) | resid var | heights q05 / q50 / q95 (um) | line blur (px^2) |', '|---|---|---|---|---|---|---|']
    for n in ('ms', 'insitu', 'insitu_bl', 'beadvec'):
        r = jl(f'{P}/insitu/fit/{n}_psf.json')
        if not r: continue
        for k, v in r['fits'].items():
            q = v['z_quantiles']
            L.append(f"| {n} | {k} | {v['nll_per_px']:.5f} | {v['focus']:.3f} | {v['resid_var']:.3f} | {q[0]:.2f} / {q[2]:.2f} / {q[4]:.2f} | "
                     + ('-' if v['blur_px2'] is None else ', '.join('%.3f' % b for b in v['blur_px2'])) + ' |')
    H = jl(f'{P}/insitu/heldout/cmp.json'); Rr = jl(f'{P}/insitu/ruler/cmp.json')
    if H:
        L += ['', f"## Held-out comparison (cb1, {H['n_samples']} track samples, the same for every PSF; {H['n_used']} used, "
              f"{100 * H['excluded']:.2f} % excluded as runaway refits of any PSF)", '',
              f"Paired NLL difference per sample vs **{H['reference']}** (negative = better) and vs the previous row.", '',
              '| PSF | NLL/px | d NLL / sample vs ref (se) | vs previous row (se) | chi2 median | runaway % | ruler sd_u / sd_z (nm) | ruler ratio z/u | dz/dz_ref |',
              '|---|---|---|---|---|---|---|---|---|']
        for n, t in H['table'].items():
            pv = t.get('d_vs_prev'); rr = (Rr or {}).get('results', {}).get(n)
            spv = '-' if pv is None else '%+.2f (%.2f)' % (pv['mean'], pv['se'])
            sru = '-' if rr is None else '%.1f / %.1f' % (rr['sd_u_nm'], rr['sd_z_nm'])
            srr = '-' if rr is None else '%.2f' % rr['ratio_z_u']
            sdz = '-' if rr is None or 'dz_dzref' not in rr else '%.3f' % rr['dz_dzref']
            L.append(f"| {n} | {t['nll_per_px']:.5f} | {t['d_nll_per_sample_vs_ref']:+.2f} ({t['se']:.2f}) | {spv} | {t['chi2_median']:.3f} | "
                     f"{100 * t['runaway']:.2f} | {sru} | {srr} | {sdz} |")
    R2 = jl(f'{P}/insitu/ruler/cmp2.json')
    if R2:
        L += ['', '## Microtubule axial ruler with the precision removed (cmp2: 33 straight segments of the earlier study, frames 0-40000, '
              'bright half of the spots, drift removed per 4000-frame block; lateral nm with 117.0 / 127.0 nm per px)', '',
              'sd = robust sd across the microtubule; prec = repeat precision (same emitter in consecutive frames, < 0.7 px); '
              'W = sqrt(sd^2 - prec^2); a round microtubule gives W_z / W_u ~ 1 at the right axial scale. dz/dz_ref = slope of z on '
              'the bead spline z of the same spots.', '',
              '| PSF | sd_u / sd_z (nm) | prec_u / prec_z (nm) | W_u / W_z (nm) | W_z / W_u | dz / dz_ref | z q05 / q50 / q95 (nm, own convention) |',
              '|---|---|---|---|---|---|---|']
        for n, r in R2['results'].items():
            q = r['z_q05_50_95_nm']
            L.append(f"| {n} | {r['sd_u_nm']:.1f} / {r['sd_z_nm']:.1f} | {r['prec_u_nm']:.1f} / {r['prec_z_nm']:.1f} | {r['W_u_nm']:.1f} / {r['W_z_nm']:.1f} | "
                     f"{r['W_ratio_z_u']:.2f} | {r['dz_dzref']:.3f} | {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} |")
    L += ['', '## Decision', '',
          'The B-spline refinement (insitu_bl_bspline) has by far the best held-out NLL, but the ruler flags a warped z: the widest '
          'microtubules in z (W_z / W_u 1.89 vs 1.48-1.53), a z scale 0.86 x that of its own vectorial base, and a repeat z precision '
          '(11.6 nm) far below every other PSF (19-20 nm) at the same photons: free knots make consecutive frames agree without '
          'measuring z better (the warping the earlier in-situ study found for its free-knot fit e3e5). Rejected.',
          'Among the PSFs that pass the axial check, the bead Catmull-Rom spline (bead_cr) has the best held-out NLL (7.3 nats per '
          'sample better than the in-situ vectorial fit with line blur, same ruler ratio): the PSF of the plain-SMLM model '
          '(out/plain_smlm/psf/tub3d_bead.psf.zip). The vectorial fits are limited by the isotropic pixel of the model: the '
          'data have 117.0 x 127.0 nm pixels (cylindrical-lens magnification anisotropy).']
    open(f'{P}/PSF_TABLE.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
