"""Real-data comparison of the gap-diagnostics variants of SIMCODE plain (2026-11-21) with the dl_compare protocol: the
functions of dl_compare/scripts/compare.py and analysis/plain_smlm/v3_compare.py (ruler, read only here) on any of our
tables with its own p threshold, vs DECODE / LiteLoc / SMLM.

  real    --models name=<locs_plain.hdf5>@<p_min> ...: per model sigma <= 20 / <= 30 nm / all rows (DME v2 of the sigma <= 20
          nm rows, applied to all), DECODE, LiteLoc, SMLM; reference count = --ref's sigma <= 20 nm rows; every other model and
          DECODE / LiteLoc matched to it by their own predicted lateral sigma, ours matched to the DECODE / LiteLoc counts;
          metrics (rows / frame, FRC, pair precision 3 frames apart, photon bins with z-scores) + the microtubule z ruler,
          z vs the reference model -> <out>/compare_gap.json, GAP_REAL.md
  dlrows  our rows in the DL_TABLE.md columns, appended to dl_compare/eval/DL_TABLE.md between '<!-- gap_compare rows -->'
          markers (replaced on a rerun); --bench name=<dir with d1_p2500_eval.json> --train name='<text>'
usage: python gap_compare.py real --out <dir> --models v2=<PS>/real_v2/locs_plain.hdf5@0.5 v2pp=<gap>/real_v2pp/locs_plain.hdf5@0.4
       python gap_compare.py dlrows --out <dir> --bench v2=<PS>/bench_v2 v2pp=<gap>/bench_v2pp --train v2='1.9 h' ..."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PS = '/home/jc/simcode2/out/plain_smlm'
sys.path.insert(0, PS + '/dl_compare/scripts')
import realeval as RE
import compare as CP                     # dl_compare/scripts/compare.py (read only)
import v3_compare as V3


def kv(lst):
    out = {}
    for s in lst or []:
        k, v = s.split('=', 1); out[k] = v
    return out


def st_real(a):
    os.makedirs(a.out, exist_ok=True)
    logf = open(a.out + '/compare_gap.log', 'a')
    def log(*v):
        s = ' '.join(str(x) for x in v); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    nfr = CP.F1 - CP.F0
    full, infos = {}, {}
    models = kv(a.models)
    for tag, spec in models.items():
        path, _, pm = spec.partition('@'); pm = float(pm or 0.5)
        O = RE.load_ours(path); O = {k: v[O['p'] >= pm] for k, v in O.items()}
        s20 = CP.sig_nm(O) <= 20.0; s30 = CP.sig_nm(O) <= 30.0
        log(f'{tag} ({path}, p >= {pm}): sigma <= 20 nm {s20.sum()} rows, <= 30 nm {s30.sum()}, all {len(O["x"])}')
        full[f'SIMCODE plain {tag} (sigma <= 20 nm)'], dr = RE.drift_correct({k: v[s20] for k, v in O.items()}, RE.NFR, log)
        Oa = dict(O); f = Oa['frame']
        Oa['x'] = Oa['x'] - dr[f, 0]; Oa['y'] = Oa['y'] - dr[f, 1]; Oa['z'] = Oa['z'] - dr[f, 2]
        full[f'SIMCODE plain {tag} (all)'] = Oa
        full[f'SIMCODE plain {tag} (sigma <= 30 nm)'] = {k: v[s30] for k, v in Oa.items()}
    for nm, path in (('DECODE', a.decode), ('LiteLoc', a.liteloc)):
        D, infos[nm] = CP.load_dl(path)
        log(f'{nm}: {len(D["x"])} rows'); full[nm], _ = RE.drift_correct(D, RE.NFR, log)
    S = RE.load_smlm(); log(f'SMLM: {len(S["x"])} rows'); full['SMLM (MLE spline)'], _ = RE.drift_correct(S, RE.NFR, log)
    M = {nm: CP.crop(v) for nm, v in full.items()}
    ref = f'SIMCODE plain {a.ref} (sigma <= 20 nm)'; n_ref = len(M[ref]['x'])
    log(f'reference count: {ref}, {n_ref / nfr:.1f} / frame')
    sel = {}
    for nm in ['DECODE', 'LiteLoc'] + [f'SIMCODE plain {t} (all)' for t in models if t != a.ref]:
        lab = nm.replace(' (all)', '')
        if len(M[nm]['x']) > n_ref:
            sel[f'{lab} (matched to {a.ref} sigma <= 20 nm count)'], th = CP.select_count(M[nm], n_ref); log(f'{lab} matched: own sigma <= {th:.1f} nm')
    for t in models:
        for nm in ('DECODE', 'LiteLoc'):
            if len(M[f'SIMCODE plain {t} (all)']['x']) > len(M[nm]['x']):
                sel[f'SIMCODE plain {t} (matched to {nm} count)'], th = CP.select_count(M[f'SIMCODE plain {t} (all)'], len(M[nm]['x']))
                log(f'{t} matched to {nm} count: sigma <= {th:.1f} nm')
    M.update(sel)
    R = {}
    for nm, Lc in M.items():
        t0 = time.time(); R[nm] = CP.metrics(Lc, nfr); R[nm]['ruler'] = V3.ruler(Lc)
        p3 = R[nm]['pair_lag3']; ru = R[nm]['ruler']
        log(nm, json.dumps(dict(per_frame=round(R[nm]['per_frame'], 1), frc=round(R[nm]['frc_nm'], 1), pair3_x=round(p3['x_nm'], 1), pair3_z=round(p3['z_nm'], 1),
                                ruler_W=round(ru['W_ratio_z_u'], 2), ruler_prec_z=round(ru['prec_z_nm'], 1), t=round(time.time() - t0))))
        json.dump(dict(frames=[CP.F0, CP.F1], field_px=CP.FIELD, infos=infos, models=models, results=R), open(a.out + '/compare_gap.json', 'w'), indent=1, default=float)
    zref = f'SIMCODE plain {a.ref} (all)'
    zc = {nm: CP.z_vs(M[nm], M[zref]) for nm in [f'SIMCODE plain {t} (all)' for t in models if t != a.ref] + ['DECODE', 'LiteLoc', 'SMLM (MLE spline)']}
    log('z vs', zref, json.dumps(zc))
    json.dump(dict(frames=[CP.F0, CP.F1], field_px=CP.FIELD, infos=infos, models=models, results=R, z_vs_ref=zc, z_ref=zref, ref=a.ref),
              open(a.out + '/compare_gap.json', 'w'), indent=1, default=float)
    table(a.out)


def table(out):
    C = json.load(open(out + '/compare_gap.json')); R = C['results']
    rows = ['| method | rows / frame | FRC (nm) | pair 3 frames apart x / z (nm) | z-score x / z (pairs, 1500-2500 ph) | ruler prec_z (nm) | ruler W_u / W_z (nm) | ruler W_z / W_u | z vs ref model: slope / offset / sd (nm) |',
            '|---|---|---|---|---|---|---|---|---|']
    zc = C.get('z_vs_ref', {})
    for nm, r in R.items():
        p3 = r['pair_lag3']; ru = r['ruler']
        b = [v for v in r['pair_lag3_bins'] if v['bin'][0] == 1500]
        zs = f"{b[0]['zscore_x']:.2f} / {b[0]['zscore_z']:.2f}" if b and 'zscore_x' in b[0] else ''
        zv = zc.get(nm)
        zt = f"{zv['slope_vs_ours']:.3f} / {zv['median_offset_nm']:+.0f} / {zv['robust_sd_nm']:.0f}" if zv else ''
        rows.append(f"| {nm} | {r['per_frame']:.1f} | {r['frc_nm']:.1f} | {p3['x_nm']:.1f} / {p3['z_nm']:.1f} | {zs} | {ru['prec_z_nm']:.1f} | "
                    f"{ru['W_u_nm']:.1f} / {ru['W_z_nm']:.1f} | {ru['W_ratio_z_u']:.2f} | {zt} |")
    # photon-binned pair precision (3 frames apart) of the sigma <= 20 nm rows / the matched DL rows
    rows += ['', 'Pair precision 3 frames apart in photon bins, x / z (nm) (z-score x / z):', '']
    ref = C.get('ref', 'v2')
    keys = [k for k in R if k.endswith('(sigma <= 20 nm)') or f'(matched to {ref} sigma <= 20 nm count)' in k]
    bins = [tuple(v['bin']) for v in R[keys[0]]['pair_lag3_bins']] if keys else []
    rows += ['| method | ' + ' | '.join(f'{int(b0)}-{int(b1)}' if b1 is not None else f'>= {int(b0)}' for b0, b1 in bins) + ' |', '|---|' + '---|' * len(bins)]
    for k in keys:
        cells = []
        for v in R[k]['pair_lag3_bins']:
            zz = f" ({v['zscore_x']:.2f} / {v['zscore_z']:.2f})" if 'zscore_x' in v else ''
            cells.append(f"{v['x_nm']:.1f} / {v['z_nm']:.1f}{zz}" if 'x_nm' in v else '')
        rows.append(f'| {k} | ' + ' | '.join(cells) + ' |')
    open(out + '/GAP_REAL.md', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


def st_dlrows(a):
    C = json.load(open(a.out + '/compare_gap.json')); R = C['results']; ref = C['ref']
    bench, train = kv(a.bench), kv(a.train)
    lines = [f'<!-- {a.marker} -->', '', f'Rows added by analysis/plain_smlm/gap_compare.py ({a.out}; the same protocol, recomputed for every method listed there; '
             'pp = run.p_min 0.4 + run.dedupe_px 1.0, the post-processing of the gap diagnostics, gap/GAP_TABLES.md):', '',
             '| method | rows / frame | FRC (nm) | FRC at matched count (nm) | pair 3 frames apart x / z (nm) | same, at matched count | z-score x / z (pairs, 1500-2500 ph) | sim Jaccard / sd x / z (data-like) | sim z-score rms x / z | training | ruler W_z / W_u (prec_z nm) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    def zs(r):
        b = [v for v in r['pair_lag3_bins'] if v['bin'][0] == 1500]
        return f"{b[0]['zscore_x']:.2f} / {b[0]['zscore_z']:.2f}" if b and 'zscore_x' in b[0] else ''
    for nm, r in R.items():
        if '(matched to' in nm: continue
        tag = nm.split()[2] if nm.startswith('SIMCODE') else None
        m = None
        if tag and nm.endswith('(sigma <= 20 nm)'): m = R.get(f'SIMCODE plain {tag} (matched to {ref} sigma <= 20 nm count)')
        elif not tag: m = R.get(f'{nm} (matched to {ref} sigma <= 20 nm count)')
        p3 = r['pair_lag3']; ru = r['ruler']
        mt = f"{m['frc_nm']:.1f} ({m['per_frame']:.1f} / frame)" if m else ('(reference count)' if tag == ref and nm.endswith('20 nm)') else '')
        mp = f"{m['pair_lag3']['x_nm']:.1f} / {m['pair_lag3']['z_nm']:.1f}" if m else ''
        b, tr = ' | ', ''
        if tag and nm.endswith('20 nm)'):
            f = f"{bench.get(tag, '')}/d1_p2500_eval.json"
            if os.path.exists(f):
                e = json.load(open(f)); b = f"{e['jaccard']:.3f} / {e['rsd_x_nm']:.1f} / {e['rsd_z_nm']:.1f} | {e['zrms_x']:.2f} / {e['zrms_z']:.2f}"
            tr = train.get(tag, '')
        lines.append(f"| {nm} | {r['per_frame']:.1f} | {r['frc_nm']:.1f} | {mt} | {p3['x_nm']:.1f} / {p3['z_nm']:.1f} | {mp} | {zs(r)} | {b} | {tr} | "
                     f"{ru['W_ratio_z_u']:.2f} ({ru['prec_z_nm']:.1f}) |")
    lines += ['', f'<!-- /{a.marker} -->']
    f = f'{PS}/dl_compare/eval/DL_TABLE.md'
    txt = open(f).read()
    if f'<!-- {a.marker} -->' in txt:
        txt = txt[:txt.index(f'<!-- {a.marker} -->')] + txt[txt.index(f'<!-- /{a.marker} -->') + len(f'<!-- /{a.marker} -->'):].lstrip('\n')
    open(f, 'w').write(txt.rstrip('\n') + '\n\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=('real', 'dlrows', 'table')); ap.add_argument('--out', required=True)
    ap.add_argument('--models', nargs='*'); ap.add_argument('--ref', default='v2')
    ap.add_argument('--decode', default=f'{PS}/dl_compare/real/dec_tub3d.npz'); ap.add_argument('--liteloc', default=f'{PS}/dl_compare/real/ll_tub3d.npz')
    ap.add_argument('--marker', default='gap_compare rows', help='dlrows: the DL_TABLE.md marker pair of this block')
    ap.add_argument('--bench', nargs='*'); ap.add_argument('--train', nargs='*')
    a = ap.parse_args()
    from simcode.util.proctitle import set_title; set_title('plain-gapcmp')
    dict(real=st_real, dlrows=st_dlrows, table=lambda a: table(a.out))[a.step](a)


if __name__ == '__main__':
    main()
