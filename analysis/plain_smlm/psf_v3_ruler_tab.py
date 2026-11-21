"""print the microtubule ruler table of insitu.py ruler outputs: python psf_v3_ruler_tab.py <ruler json> [...]
pass (criteria 4-5 of psf_v3 NOTES.md): repeat z precision 0.80 .. 1.20 x the bead spline's, W_z / W_u within +-0.15"""
import json, sys
for f in sys.argv[1:]:
    R = json.load(open(f))['results']
    ref = R.get('bead_cr')
    for k, d in R.items():
        ok = ''
        if ref:
            ok = 'PASS' if (0.8 <= d['prec_z_nm'] / ref['prec_z_nm'] <= 1.2 and abs(d['W_ratio_z_u'] - ref['W_ratio_z_u']) <= 0.15) else 'fail'
        print(f'{k:26s} sd u/z {d["sd_u_nm"]:.1f}/{d["sd_z_nm"]:.1f}  prec u/z {d["prec_u_nm"]:.1f}/{d["prec_z_nm"]:.1f}  '
              f'W u/z {d["W_u_nm"]:.1f}/{d["W_z_nm"]:.1f}  W_z/W_u {d["W_ratio_z_u"]:.2f}  dz/dz_bead {d.get("dz_dzref", float("nan")):.3f}  '
              f'z q05/50/95 {[round(v) for v in d["z_q05_50_95_nm"]]}  {ok}')
