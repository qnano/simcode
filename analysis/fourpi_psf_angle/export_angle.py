"""Export a fitted per-angle model of fit_angle.py as two 4Pi PSF state files (NEW files; the source PSF is not touched):
<out>/<name>_a0.json (SIM angle 0, frames 0-2: config 'psf') and <out>/<name>_a1.json (angle 1, frames 3-5: 'psf_angle1').
Each = NPC_pol's state + psf_dipole_M = M_a (trace 1), with tau x tau_rel for a free-tau model (Ct). The fitted
interference-contrast scale and per-angle phase offsets go to the top-level 'notes' (config keys fourpi.coh and
fourpi.delta_deg = delta_1 - delta_0). Check: the LUT of each file (fourpi_spline) equals the fitted model's template.
  python export_angle.py <fit dir> C <out dir> NPC_pol_angC"""
import copy, json, math, os, sys
import numpy as np, torch
import fit_angle as F
from simcode.psf import fourpi_state, fourpi_spline, fourpi_channel


def main():
    od, kind, out, name = sys.argv[1:5]
    R = json.load(open(f'{od}/fit_results.json'))[kind]
    src = json.load(open(F.PSF))
    os.makedirs(out, exist_ok=True)
    tau = np.array(src['psf']['tau']) * np.array(R['tau_rel'])
    tsum = float(tau.sum()); tau = tau / tsum                 # FourPiPSF: tau = softmax(tau_logit) (sums to 1); the scale goes into N
    files = []
    for a in range(2):
        st = copy.deepcopy(src['psf'])
        st['psf_dipole_M'] = np.asarray(R['M'][a]).tolist()      # [3, 3] (from_state does not reshape a flat list)
        st['tau'] = tau.tolist()
        if 'raw' in st and 'tau_logit' in st['raw']:
            st['raw']['tau_logit'] = np.log(tau).tolist()
        notes = dict(what=f'excitation-angle dependent 4Pi PSF, SIM angle {a} (frames {3 * a}-{3 * a + 2} of the 6-frame window)',
                     use=dict(psf=f'{name}_a0.json', psf_angle1=f'{name}_a1.json',
                              coh=round(R['s'], 4), delta_deg=round(R['delta_deg'][1] - R['delta_deg'][0], 3)),
                     source=F.PSF, model=kind, fit=os.path.abspath(od),
                     fitted=dict(s=R['s'], delta_deg=R['delta_deg'], tau_rel=R['tau_rel'], M=R['M']),
                     caution='use together with the fitted delta_deg and coh: the production delta_deg -13.9 deg largely compensated '
                             'the missing photoselection; per-angle tensors with -13.9 deg bias z by about -6 nm (RESULT.md)')
        fn = f'{out}/{name}_a{a}.json'
        if os.path.exists(fn):
            raise SystemExit(f'{fn} exists: not overwritten')
        json.dump(dict(psf=st, notes=notes), open(fn, 'w'), indent=1)
        files.append(fn)
    # check against the fitted model
    dev = 'cuda'
    T = F.bank(src['psf'], dev)
    G = F.Glob(kind, dev); G.load_state_dict(torch.load(f'{od}/glob_{kind}.pt'))
    pos = torch.tensor([[0.3, -0.2, 0.1], [-0.5, 0.4, -0.2], [1.1, 0.2, 0.35]], device=dev)
    Phi0 = torch.tensor([0.7, -1.2, 2.5], device=dev)
    doff = torch.zeros(3, 4, 2, device=dev)
    W, tr = G.coef(Phi0)
    Gm = F.template(F.basis(T, pos[:, 0], pos[:, 1], pos[:, 2], doff), W, tr)            # [n, 2, 4, 225]
    err = 0.0
    for a, fn in enumerate(files):
        L = fourpi_spline(fourpi_state(fn), 15, z_range=(-0.6, 0.6), device=dev)
        s = R['s']; ph = Phi0 + math.radians(R['delta_deg'][a])
        for c in range(4):
            from simcode.psf import fourpi_component
            inc, cr, ci = (fourpi_component(L, k, c, pos) for k in range(3))
            img = inc + s * (torch.cos(ph)[:, None, None] * cr - torch.sin(ph)[:, None, None] * ci)
            ref = Gm[:, a, c].reshape(-1, 15, 15) * float(np.exp(0))
            # Gm carries tau_rel / its geometric mean; the file carries NPC_pol tau x tau_rel
            err = max(err, float((img - ref / tsum).abs().max() / ref.abs().max()))
    print('written', files, f'max rel. LUT vs fitted-model difference {err:.2e}')


if __name__ == '__main__':
    main()
