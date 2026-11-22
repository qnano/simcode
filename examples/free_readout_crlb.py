"""Score saved emitters on crlb_hold_v4. Evaluation copied from the P1 dense pilot
crlb_hold.py, with modulation slope and raw per-frame MAE added to each photon bin.
The original script prepares the oracle PSF and CRLB fields in the fixed hold.
"""
import argparse
import json
from pathlib import Path

import torch
from simcode.emitter.model import mod_slope

dev = 'cuda'

PHB = (('<1000', 0, 1000), ('1000-2500', 1000, 2500), ('>2500', 2500, 1e9))


@torch.no_grad()
def evaluate(head, H, detector, chunk=128):
    from simcode.emitter.heldout import _heldout_outputs
    head.eval()
    A = {}
    for sc, D in H.items():
        if sc.startswith('_'): continue
        outs = {k: [] for k in ('I', 'Sn', 'px', 'py', 'pz', 'sx', 'sy', 'sz')}
        for sl, o in _heldout_outputs(head, D, chunk, detector):
            Lf, Cf = o['L'].float(), o['C'].float()
            outs['I'].append(o['I'].float()); outs['Sn'].append(Lf @ Lf.transpose(1, 2) + Cf @ Cf.transpose(1, 2))
            outs['px'].append(D['x'][sl].to(dev) + o['dxy'][:, 0].float()); outs['py'].append(D['y'][sl].to(dev) + o['dxy'][:, 1].float())
            ls = o['lsxy'].float().exp(); bz = o['bz'].float()
            outs['pz'].append(o['z'].float()); outs['sx'].append(ls[:, 0]); outs['sy'].append(ls[:, 1])
            outs['sz'].append((o['lsz'].float().exp() ** 2 + (bz[:, 0] * ls[:, 0]) ** 2 + (bz[:, 1] * ls[:, 1]) ** 2).sqrt())
        A[sc] = {k: torch.cat(v) for k, v in outs.items()}
        A[sc].update({k: D[k].to(dev) for k in ('Ig', 'tx', 'ty', 'tz', 'W', 'vo', 'crlb', 'crlb_sm', 'nn', 'ph', 'on')})
    cat = lambda scs: {k: torch.cat([A[s][k] for s in scs]) for k in A[scs[0]]}
    groups = {'all': cat(list(A)), 'iso': A['iso'], 'crowded(nn<2.5)': None}
    allg = groups['all']; m_c = allg['nn'] < 2.5
    groups['crowded(nn<2.5)'] = {k: v[m_c] for k, v in allg.items()}
    R = {}
    for gname, g in groups.items():
        e = torch.stack([g['px'] - g['tx'], g['py'] - g['ty'], g['pz'] - g['tz']], 1)
        s = torch.stack([g['sx'], g['sy'], g['sz']], 1)
        C = g['crlb']
        eI = g['I'] - g['Ig']
        pe = (g['W'] * eI[:, None]).sum(-1) ** 2 / g['vo'].clamp(min=1e-9)
        vn = torch.einsum('nat,nts,nas->na', g['W'], g['Sn'], g['W'])
        cal = (g['W'] * eI[:, None]).sum(-1) ** 2 / vn.clamp(min=1e-9)
        for bn, lo, hi in PHB:
            m = (g['ph'] >= lo) & (g['ph'] < hi) & torch.isfinite(C).all(1)
            if m.sum() < 30: continue
            em, Cm, sm = e[m], C[m], s[m]
            r = dict(n=int(m.sum()), ph_med=float(g['ph'][m].median()))
            for i, ax in enumerate('xyz'):
                rmse = float(em[:, i].pow(2).mean().sqrt()); cr = float(Cm[:, i].pow(2).mean().sqrt())
                r[f'rmse_{ax}_nm'] = rmse * 108.33; r[f'crlb_{ax}_nm'] = cr * 108.33
                r[f'ratio_{ax}'] = rmse / cr
                r[f'ratio_rob_{ax}'] = float(((em[:, i] / Cm[:, i]) ** 2).median().div(0.4549).sqrt())
                r[f'zs_{ax}'] = float((em[:, i] / sm[:, i]).pow(2).mean().sqrt())
                r[f'zs_rob_{ax}'] = float(((em[:, i] / sm[:, i]) ** 2).median().div(0.4549).sqrt())
                r[f'z3_{ax}'] = float(((em[:, i] / sm[:, i]).abs() > 3).float().mean())
                r[f'bias_{ax}_nm'] = float(em[:, i].mean()) * 108.33
            r['crlb_sm_xyz_nm'] = [float(g['crlb_sm'][m][:, i].pow(2).mean().sqrt()) * 108.33 for i in range(3)]
            r['dItot_rel_med'] = float(((g['I'][m].sum(1) - g['Ig'][m].sum(1)).abs() / g['Ig'][m].sum(1)).median())
            r['Itot_ratio_med'] = float((g['I'][m].sum(1) / g['Ig'][m].sum(1)).median())
            r['mod_slope'] = mod_slope(g['I'][m], g['Ig'][m])
            r['frame_mae_ph'] = eI[m].abs().mean(0).tolist()
            r['dIfr_rel_med'] = float(((g['I'][m] - g['Ig'][m]).abs() / g['Ig'][m].clamp(min=1)).median())
            mo = m & g['on']
            if mo.sum() >= 30:
                r['peff'] = float(pe[mo].median() / 0.4549); r['calibI'] = float(cal[mo].median() / 0.4549)
            R.setdefault(gname, {})[bn] = r
    return R


def main():
    from simcode.detector.model import load as load_detector
    from simcode.emitter.model import load as load_emitter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--detector', required=True)
    p.add_argument('--hold', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    det, _ = load_detector(a.detector)
    hold = torch.load(a.hold, weights_only=False, map_location='cpu')
    step = torch.load(a.ckpt, map_location='cpu', weights_only=False)['step']
    result = dict(step=step, **evaluate(load_emitter(a.ckpt), hold, det))
    tmp = a.out.with_suffix('.tmp')
    tmp.write_text(json.dumps({a.ckpt: result}, indent=1))
    tmp.replace(a.out)


if __name__ == '__main__':
    main()
