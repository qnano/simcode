"""Read-out effect of ignoring the per-angle PSF: the held-out windows' fitted model-C parameters generate (i) the
noise-free expected images (pseudo-true fits = bias) and (ii) one Poisson realisation (precision), which are then fitted
with the frozen globals of the other models (fit_angle.py). Also the template difference relative to the noise at fixed
nuisance: chi2 = sum (mu_C - mu_X)^2 / (mu_C + v) per window, and the per-angle channel fractions of the templates.
  python bias_sim.py <fit dir> [--truth C] [--models A0 A B C]"""
import argparse, json, os
import numpy as np, torch
import fit_angle as F

PX = 128.0


def mu_of(T, G, D, th, bs=192):
    out = []
    for i in range(0, len(th), bs):
        sl = slice(i, i + bs)
        fj = F.model_fj(T, G, D['doff'][sl], D['Phi0'][sl], (D['cx'][sl], D['cy'][sl]))
        with torch.no_grad():
            out.append(fj(th[sl])[0])
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('od'); ap.add_argument('--truth', default='C'); ap.add_argument('--models', nargs='+', default=['A0', 'A', 'B', 'C'])
    ap.add_argument('--test', default=os.path.expanduser('~/simcode2/out/fourpi_psf_angle/data/win_test.npz'))
    ap.add_argument('--device', default='cuda'); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args(); dev = a.device
    T = F.bank(json.load(open(F.PSF))['psf'], dev)
    D = F.to_dev(a.test, dev)
    def glob(k):
        G = F.Glob(k, dev); G.load_state_dict(torch.load(f'{a.od}/glob_{k}.pt')); return G
    Gt = glob(a.truth)
    th_t = torch.tensor(np.load(f'{a.od}/test_{a.truth}.npz')['th'], device=dev)
    mu = mu_of(T, Gt, D, th_t)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    noisy = torch.poisson((mu + F.V).clamp(min=0), generator=g) - F.V
    res = dict(truth=a.truth, n=len(th_t))
    # per-angle channel fractions of the truth templates (photons, background excluded)
    n = len(th_t)
    s = (mu.reshape(n, 6, 4, 225) - th_t[:, 9:].reshape(n, 6, 4)[..., None]).sum(-1)       # [n, 6, 4]
    sa = torch.stack([s[:, :3].sum(1), s[:, 3:].sum(1)], 1)
    fr = sa / sa.sum(-1, keepdim=True)
    res['truth_channel_fraction_angle'] = fr.mean(0).cpu().numpy().tolist()
    res['truth_pol0_fraction_angle'] = (fr[..., 0] + fr[..., 2]).mean(0).cpu().numpy().tolist()
    for k in a.models:
        G = glob(k)
        mk = mu_of(T, G, D, th_t)
        chi2 = (((mu - mk) ** 2) / (mu + F.V).clamp(min=1e-3)).sum(1).cpu().numpy()
        r = dict(template_chi2_fixed_nuisance_median=float(np.median(chi2)), template_chi2_fixed_nuisance_mean=float(chi2.mean()))
        for nm, data in (('noisefree', mu), ('poisson', noisy)):
            Dd = dict(D); Dd['d'] = data.reshape(n, 6, 4, 15, 15)
            th, ll = F.lm_all(T, G, Dd, th_t.clone(), 30)
            dx, dy, dz = ((th[:, 0] - th_t[:, 0]) * PX).cpu().numpy(), ((th[:, 1] - th_t[:, 1]) * PX).cpu().numpy(), ((th[:, 2] - th_t[:, 2]) * 1000).cpu().numpy()
            fringe = np.abs(dz) > 120
            q = lambda v: dict(mean=float(v[~fringe].mean()), sd=float(v[~fringe].std()), med=float(np.median(v[~fringe])),
                               p05=float(np.percentile(v[~fringe], 5)), p95=float(np.percentile(v[~fringe], 95)))
            r[nm] = dict(dx_nm=q(dx), dy_nm=q(dy), dz_nm=q(dz), frac_fringe=float(fringe.mean()))
            if nm == 'noisefree':
                mk2 = mu_of(T, G, Dd, th)
                dnll = (F.nll_of(mk2.reshape(n, 6, 4, 225), mu.reshape(n, 6, 4, 225)) - F.nll_of(mu.reshape(n, 6, 4, 225), mu.reshape(n, 6, 4, 225))).cpu().numpy()
                r['noisefree']['expected_nll_gain_of_truth_mean'] = float(dnll.mean())
                cr = F.crlb_xyz(T, G, Dd, th).cpu().numpy()
                r['crlb_med_nm'] = (np.median(cr, 0) * np.array([PX, PX, 1000])).tolist()
                np.savez(f'{a.od}/bias_{a.truth}_{k}.npz', dx=dx, dy=dy, dz=dz, cx=D['cx'].cpu().numpy(), cy=D['cy'].cpu().numpy(), z=th_t[:, 2].cpu().numpy(),
                         Phi0=D['Phi0'].cpu().numpy(), chi2=chi2)
        res[k] = r
        print(k, json.dumps(r), flush=True)
    json.dump(res, open(f'{a.od}/bias_truth_{a.truth}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
