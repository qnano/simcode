"""print a psf_v3 held-out table: python psf_v3_tab.py <heldout json>"""
import json, sys
import numpy as np
f = sys.argv[1]; r = json.load(open(f)); Z = np.load(f[:-5] + '_fits.npz'); ok = Z['ok']
print('used', r['n_used'], 'excluded', round(r['excluded'], 4))
for k, v in r['table'].items():
    a = (Z[k + '_nllzf'] - Z['bead_nllzf'])[ok]; tm = a[(a > np.quantile(a, 0.01)) & (a < np.quantile(a, 0.99))].mean()
    print(f'{k:20s}', 'dnll %7.2f (%.2f) zfix %6.2f trim %6.1f' % (v['dnll'], v['se'], v['dnll_zfixed'], tm),
          'r %.3f slope %.3f dsd %5.1f' % (v['z']['r'], v['z']['slope'], v['z']['dsd_nm']), 'dq', v['dq_nm'], 'dens %.2f' % v['density_ratio'],
          'ls', [round(s, 2) for _, s in v['local_slopes']], 'PASS' if v['pass_heldout_axial'] else 'fail')
