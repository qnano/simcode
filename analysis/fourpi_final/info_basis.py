"""Information check of the 4Pi read-out bases (design of the 4Pi joint intensity solve, DESIGN_4PI_v2.md).

Fisher information of the 4Pi-SIMFLUX on-through model (x, y, z, F, residual background b_c per channel) for an isolated emitter,
from (a) all pixels of the 24 (frame, channel) patches, (b) K linear read-outs per (frame, channel): the weighted-LS
coefficients of a template basis placed at a prior position p0 (equivalently the read-outs B^T V0^-1 y), or the canonical
v10 windows (mf, cr, ci, flat). Read-out information: sum_tc J_r^T (w Sigma w^T)^-1 J_r with J_r = w dmu/dtheta.

  python analysis/fourpi_final/info_basis.py --psf <NPC_pol.json> [--N 2700] [--coh 1.0] [--out info.json]
"""
import argparse, json, math
import numpy as np
import torch
from simcode.psf import fourpi_spline, fourpi_component
from simcode.emitter.fourpi import window, VREAD

ANG = (0, 0, 0, 1, 1, 1)


def model_and_jac(lut, th, Phi, delta, coh, m, k0, eps, bg, P):
    """mu [T,4,P*P], J [T,4,P*P,np] for theta = (x, y, z, F) + b_c (4); x, y relative to the patch centre"""
    x, y, z, F = th
    pos = torch.tensor([[x, y, z]], device='cuda', dtype=torch.float32)
    comp = [[fourpi_component(lut, k, c, pos, True) for k in range(3)] for c in range(4)]
    mus, Js = [], []
    for t in range(6):
        a = ANG[t]; s = t % 3
        psi = 2 * math.pi * s / 3 + eps[a]
        r = x if a == 0 else y
        Nt = F * (1 + m * math.cos(k0 * r - psi)); dN = -F * m * k0 * math.sin(k0 * r - psi)
        ph = Phi + delta[a]
        mc, Jc = [], []
        for c in range(4):
            v = [comp[c][0][j][0] + coh * (math.cos(ph) * comp[c][1][j][0] - math.sin(ph) * comp[c][2][j][0]) for j in range(4)]
            g = v[0].reshape(-1)
            mc.append(Nt * g + bg[c])
            J = torch.zeros(P * P, 8, device='cuda')
            J[:, 0] = Nt * v[1].reshape(-1) + (dN * g if a == 0 else 0)
            J[:, 1] = Nt * v[2].reshape(-1) + (dN * g if a == 1 else 0)
            J[:, 2] = Nt * v[3].reshape(-1)
            J[:, 3] = Nt / F * g
            J[:, 4 + c] = 1.0
            Jc.append(J)
        mus.append(torch.stack(mc)); Js.append(torch.stack(Jc))
    return torch.stack(mus), torch.stack(Js)


def basis(lut, c, p0, kind, coh, P):
    """read-out functionals of channel c at p0: [K, P*P] (before the V0^-1 weighting for 'ls:' bases)"""
    pos = torch.tensor([p0], device='cuda', dtype=torch.float32)
    inc, cr, ci = (fourpi_component(lut, k, c, pos, True) for k in range(3))
    cols = {'inc': inc[0], 'cr': cr[0], 'ci': ci[0], 'flat': torch.ones_like(inc[0]),
            'dx': inc[1], 'dy': inc[2], 'dz': inc[3], 'dzc': cr[3], 'dzs': ci[3]}
    return torch.stack([cols[k][0].reshape(-1) for k in kind])


def canon(lut, c, p0, P):
    pos = torch.tensor([p0], device='cuda', dtype=torch.float32)
    inc = fourpi_component(lut, 0, c, pos).clamp(min=1e-7); cr = fourpi_component(lut, 1, c, pos); ci = fourpi_component(lut, 2, c, pos)
    o = torch.arange(P, device='cuda', dtype=torch.float32) - (P - 1) / 2
    oy, ox = torch.meshgrid(o, o, indexing='ij')
    ex, ey = ox[None] - p0[0], oy[None] - p0[1]
    wins = (('mf', 0.003), ('cr', 0.003), ('ci', 0.003), ('flat', 0.0))
    return torch.stack([window(k, par, inc, ex, ey, (cr, ci)).reshape(-1) for k, par in wins])


def info(mu, J, wfun=None):
    Sig = mu + VREAD
    I = torch.zeros(8, 8, device='cuda', dtype=torch.float64)
    for t in range(6):
        for c in range(4):
            Jt, St = J[t, c].double(), Sig[t, c].double()
            if wfun is None:
                I += Jt.T @ (Jt / St[:, None])
            else:
                w = wfun(t, c).double()
                Jr = w @ Jt; C = (w * St[None]) @ w.T
                I += Jr.T @ torch.linalg.solve(C + 1e-9 * torch.eye(len(C), device='cuda', dtype=torch.float64) * C.diagonal().mean(), Jr)
    return I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--psf', required=True); ap.add_argument('--N', type=float, default=2700.)
    ap.add_argument('--coh', type=float, default=1.0); ap.add_argument('--m', type=float, default=0.8)
    ap.add_argument('--out', default=''); ap.add_argument('--P', type=int, default=15)
    a = ap.parse_args()
    st = json.load(open(a.psf))['psf']
    P = a.P
    lut = fourpi_spline(st, P, z_range=(-0.6, 0.6), device='cuda')
    bg = (0.41, 0.93, 0.51, 1.15); delta = (0.0, math.radians(-13.9)); k0 = 3.83
    px = st['meta']['px'] * 1000 if 'px' in st['meta'] else 128.0
    bases = {'B3 inc,cr,ci': ['inc', 'cr', 'ci'], 'B4 +flat': ['inc', 'cr', 'ci', 'flat'], 'B4 +dz': ['inc', 'cr', 'ci', 'dz'],
             'B5 +dx,dy': ['inc', 'cr', 'ci', 'dx', 'dy'], 'B6 +dx,dy,dz': ['inc', 'cr', 'ci', 'dx', 'dy', 'dz'],
             'B5 +dz,flat': ['inc', 'cr', 'ci', 'dz', 'flat'], 'B6 +dx,dy,flat': ['inc', 'cr', 'ci', 'dx', 'dy', 'flat'],
             'B7 +dx,dy,dz,flat': ['inc', 'cr', 'ci', 'dx', 'dy', 'dz', 'flat'], 'B1 inc': ['inc']}
    errs = {'p0 exact': (0., 0., 0.), 'p0 off (0.2,-0.2 px, 50 nm)': (0.2, -0.2, 0.05), 'p0 off (0.3,0.3 px, -100 nm)': (0.3, 0.3, -0.1)}
    res = []
    for z in (-0.4, -0.2, 0.0, 0.2, 0.4):
        for ename, e in errs.items():
            acc = {}
            for Phi in (0.3, 1.9, 3.5, 5.1):
                for eps in ((0.4, 2.0), (1.3, 4.4)):
                    th = (0.1, -0.15, z, a.N / 6)
                    mu, J = model_and_jac(lut, th, Phi, delta, a.coh, a.m, k0, eps, bg, P)
                    p0 = (th[0] + e[0], th[1] + e[1], float(np.clip(z + e[2], -0.58, 0.58)))
                    # weights of the LS bases: the Poisson variance of the model at p0 (template at p0, the same N, Phi)
                    mu0, _ = model_and_jac(lut, (p0[0], p0[1], p0[2], th[3]), Phi, delta, a.coh, a.m, k0, eps, bg, P)
                    V0 = mu0 + VREAD
                    cand = {'pixels': None}
                    Bc = {nm: [basis(lut, c, p0, kd, a.coh, P) for c in range(4)] for nm, kd in bases.items()}
                    for nm in bases:
                        cand[nm] = (lambda B: (lambda t, c: B[c] / V0[t, c][None]))(Bc[nm])
                    Wc = [canon(lut, c, p0, P) for c in range(4)]
                    cand['v10 canonical mf,cr,ci,flat'] = lambda t, c: Wc[c]
                    for nm, wf in cand.items():
                        I = info(mu, J, wf)
                        cr = torch.sqrt(torch.linalg.pinv(I).diagonal()).cpu().numpy()
                        acc.setdefault(nm, []).append(cr[:3])
            row = dict(z=z, p0=ename)
            pixz = np.mean([v[2] for v in acc['pixels']]); pixx = np.mean([v[0] for v in acc['pixels']])
            for nm, v in acc.items():
                v = np.mean(np.array(v), 0)
                row[nm] = dict(x_nm=float(v[0] * px), y_nm=float(v[1] * px), z_nm=float(v[2] * 1000), z_ratio=float(v[2] / pixz), x_ratio=float(v[0] / pixx))
            res.append(row)
            print(f"z {z:+.1f} {ename:30s} " + '  '.join(f"{nm}: z {row[nm]['z_nm']:.2f} ({row[nm]['z_ratio']:.2f}) x {row[nm]['x_ratio']:.2f}" for nm in acc), flush=True)
    if a.out:
        json.dump(dict(args=vars(a), rows=res), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
