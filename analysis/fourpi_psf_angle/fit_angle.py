"""In-situ fit of an excitation-angle dependent 4Pi PSF on NPC emitter windows (analysis/fourpi_psf_angle).

PSF: NPC_pol (PolarizedFourPiPSF, bead-fitted: aberrations, retarders / analyser, channel phases, tau, a, gamma) as a
dipole-component spline bank (torch-psf to_spline components='dipole', the production LUT grid: catmull, oversample 4,
dz 10 nm, z -0.6..0.6 um; contracted with I / 3 it equals the production LUT to 1e-8). The emission-dipole tensor M_a
(trace 1) of SIM angle a enters linearly:
  mu_tc = N_t tau'_c G_{a(t) c}(x + doff_cx, y + doff_cy, z) + b_tc,
  G_ac = sum_d m6(M_a)_d [inc_cd + s (cos psi_a cr_cd - sin psi_a ci_cd)],  psi_a = Phi0 + delta_a,
frames 0-2 angle 0 (k along x), 3-5 angle 1 (k along y). s = interference-contrast scale (production coh 1.3), delta_a
= per-angle 4Pi phase offsets (production 0, -13.9 deg), tau'_c = exp(lt_c - mean lt) (relative channel transmission on
top of NPC_pol's tau; fixed = 1 unless the model has free tau). Per-window nuisance: x, y, z, N_t (6 frames, absorbs the
SIM pattern and blinking), b_tc (24: background per frame and channel; the background is itself photoselected per angle).
Noise: (mu + v) ~ Poisson(d + v), v = 1.14^2 + 0.2^2 e^2 (cl4pi V_PX).

Models (global parameters, fitted on the training windows, frozen for the held-out windows):
  A0  production: iso M, s = 1.3, delta = (0, -13.9 deg), NPC_pol tau (nothing fitted)
  A   iso M; s, delta fitted
  B   shared non-isotropic M (5 dof) + A
  C   per-angle M_0, M_1 (10 dof) + A
  Cf  C with a field-dependent tensor: the Cholesky entries of M_a linear in the window position (x, y) (30 dof)
  D   photoselection: M_a = (1 - g) M_s + g e_a e_a^T, e_a = (cos th_a, sin th_a, 0), M_s shared (5 + 3 dof) + A
  *t  (Bt, Ct): the same with free channel transmissions tau' (3 dof)
Training: alternating rounds of (i) per-window Levenberg-Marquardt of the 33 nuisance parameters (analytic spline
Jacobian), (ii) L-BFGS of the global parameters with the per-window N_t, b_tc (positions fixed).
Held-out: globals frozen, LM from the table start and from model A's solution (best kept), per-window NLL, the Fisher
CRLB of x, y, z (all 33 parameters), the fitted x, y, z.

  python fit_angle.py --train win_train.npz --test win_test.npz --models A0 A B C D --out <dir>
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p_ in (REPO, os.path.join(REPO, 'analysis', 'fourpi_classical')):
    if p_ not in sys.path: sys.path.insert(0, p_)
from simcode.psf import fourpi_psf, FOURPI_KIND
from torch_psf._dipole import M_to_m6
from pixel_lm import lm_poisson_j

V = 1.14 ** 2 + 0.2 ** 2
PSF = '/mnt/data/dmdsf/simcode2_out/fourpi_v5/work/psf4pi/NPC_pol.json'
ANG = torch.tensor([0, 0, 0, 1, 1, 1])
NP = 33


def bank(state, dev):
    p = fourpi_psf(state, device=dev, zmode='emitter').eval()
    with torch.no_grad():
        return p.to_spline(15, (-0.6, 0.6), **FOURPI_KIND, oversample=4, dz_um=0.01, zpad=3, chunk=128, components='dipole')


def basis(T, x, y, z, doff, grad=False):
    """[n, 4 (c), 3 (inc, cr, ci), 6 (dipole), 225] (grad: tuple value, d/dx, d/dy, d/dz)"""
    pc = torch.stack([x[:, None] + doff[..., 0], y[:, None] + doff[..., 1], z[:, None].expand(-1, 4)], -1)
    out = T._phase_components(pc.contiguous(), grad, None, None, basis=True)
    f = lambda v: v.reshape(*v.shape[:4], -1)
    return tuple(f(v) for v in out) if grad else f(out)


def tril(l):
    L = l.new_zeros(*l.shape[:-1], 3, 3)
    L[..., 0, 0], L[..., 1, 0], L[..., 1, 1], L[..., 2, 0], L[..., 2, 1], L[..., 2, 2] = (l[..., k] for k in range(6))
    M = L @ L.transpose(-1, -2)
    return M / torch.diagonal(M, dim1=-2, dim2=-1).sum(-1)[..., None, None]


class Glob(torch.nn.Module):
    def __init__(self, kind, dev):
        super().__init__()
        self.kind = kind
        P = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float32, device=dev))
        self.ls = P(math.log(1.3)); self.delta = P([0.0, math.radians(-13.9)]); self.lt = P([0.0] * 4)
        eye = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        base = kind.rstrip('t')
        if base in ('B', 'D'): self.l = P(eye)
        if base == 'C': self.l = P([eye, eye])
        if base == 'Cf': self.l = P([[eye, [0.0] * 6, [0.0] * 6]] * 2)        # per angle: constant, x, y terms of L
        if base == 'D': self.g = P(-3.0); self.th = P([math.pi / 2, 0.0])
        if kind == 'A0':
            for q in self.parameters(): q.requires_grad_(False)
        if not kind.endswith('t'):
            self.lt.requires_grad_(False)

    def M(self, cxy=None):
        base = self.kind.rstrip('t'); dev = self.ls.device
        if base == 'Cf':      # field-dependent per-angle tensor: L = l0 + ux l1 + uy l2, ux = (cx - 180) / 125, uy = (cy - 100) / 100
            if cxy is None:
                return tril(self.l[:, 0])
            u = torch.stack([(cxy[0] - 180) / 125, (cxy[1] - 100) / 100], -1)                 # [n, 2]
            l = self.l[None, :, 0] + u[:, None, 0, None] * self.l[None, :, 1] + u[:, None, 1, None] * self.l[None, :, 2]
            return tril(l)                                                                     # [n, 2, 3, 3]
        if base in ('A0', 'A'):
            return (torch.eye(3, device=dev) / 3)[None].expand(2, 3, 3)
        if base == 'B':
            return tril(self.l)[None].expand(2, 3, 3)
        if base == 'C':
            return tril(self.l)
        Ms = tril(self.l); g = torch.sigmoid(self.g)
        e = torch.stack([torch.cos(self.th), torch.sin(self.th), torch.zeros_like(self.th)], -1)       # [2, 3]
        return (1 - g) * Ms[None] + g * e[:, :, None] * e[:, None, :]

    def coef(self, Phi0, cxy=None):
        """per window and angle the weights of (inc, cr, ci) x 6 dipole components [n, 2, 3, 6], channel scale [4]
        (cxy = (cx, cy) of the windows: field-dependent model Cf)"""
        m6 = M_to_m6(self.M(cxy if self.kind.rstrip('t') == 'Cf' else None))   # [2, 6] or [n, 2, 6]
        if m6.dim() == 2: m6 = m6[None]
        s = torch.exp(self.ls)
        psi = Phi0[:, None] + self.delta[None]                              # [n, 2]
        w = torch.stack([torch.ones_like(psi), s * torch.cos(psi), -s * torch.sin(psi)], -1)   # [n, 2, 3]
        tau = torch.exp(self.lt - self.lt.mean())
        return w[..., None] * m6[:, :, None, :], tau

    def summary(self):
        M = self.M().detach().cpu().numpy()
        r = dict(kind=self.kind, s=float(torch.exp(self.ls)), delta_deg=np.degrees(self.delta.detach().cpu().numpy()).tolist(),
                 tau_rel=torch.exp(self.lt - self.lt.mean()).detach().cpu().tolist(), M=M.tolist())
        if self.kind.rstrip('t') == 'D':
            r['g'] = float(torch.sigmoid(self.g)); r['th_deg'] = np.degrees(self.th.detach().cpu().numpy()).tolist()
        return r


def template(Bv, W, tau):
    """Bv [n, 4, 3, 6, 225], W [n, 2, 3, 6] -> G [n, 2, 4, 225]"""
    return torch.einsum('ncfdp,nafd->nacp', Bv, W) * tau[None, None, :, None]


def model_fj(T, G, doff, Phi0, cxy=None):
    W, tau = G.coef(Phi0, cxy)
    W, tau = W.detach(), tau.detach()
    ai = ANG.to(Phi0.device)

    def fj(th):
        n = len(th)
        x, y, z, N, b = th[:, 0], th[:, 1], th[:, 2], th[:, 3:9], th[:, 9:].reshape(n, 6, 4)
        Bv, Bx, By, Bz = basis(T, x, y, z, doff, grad=True)
        g = [template(v, W, tau)[:, ai] for v in (Bv, Bx, By, Bz)]          # [n, 6, 4, 225]
        mu = N[:, :, None, None] * g[0] + b[..., None]
        J = th.new_zeros(n, 6, 4, 225, NP)
        for k in range(3):
            J[..., k] = N[:, :, None, None] * g[k + 1]
        for t in range(6):
            J[:, t, :, :, 3 + t] = g[0][:, t]
            for c in range(4):
                J[:, t, c, :, 9 + 4 * t + c] = 1.0
        return mu.reshape(n, -1), J.reshape(n, -1, NP)
    return fj


def bounds(dev):
    lo = torch.tensor([-3, -3, -0.58] + [1.0] * 6 + [-3.0] * 24, device=dev)
    hi = torch.tensor([3, 3, 0.58] + [1e5] * 6 + [100.0] * 24, device=dev)
    return lo, hi


def lm_all(T, G, D, th, iters, bs=192):
    """per-window LM of the nuisance (globals fixed) -> th, loglik (Poisson with shift v, up to a data constant)"""
    lo, hi = bounds(th.device); out_t, out_l = [], []
    for i in range(0, len(th), bs):
        sl = slice(i, i + bs)
        fj = model_fj(T, G, D['doff'][sl], D['Phi0'][sl], (D['cx'][sl], D['cy'][sl]))
        with torch.no_grad():
            t_, ll, _ = lm_poisson_j(fj, D['d'][sl].reshape(len(th[sl]), -1), th[sl], V, lo=lo, hi=hi, iters=iters)
        out_t.append(t_); out_l.append(ll)
    return torch.cat(out_t), torch.cat(out_l)


def nll_of(mu, d):
    mv = (mu + V).clamp(min=1e-6)
    return (mv - (d + V).clamp(min=0) * torch.log(mv)).sum((-1, -2, -3))


def global_step(T, G, D, th, iters=60, bs=512):
    """L-BFGS of the globals (+ per-window N_t, b_tc) at fixed x, y, z"""
    n = len(th)
    with torch.no_grad():
        Bs = [basis(T, th[i:i + bs, 0], th[i:i + bs, 1], th[i:i + bs, 2], D['doff'][i:i + bs]) for i in range(0, n, bs)]
    Bv = torch.cat(Bs); del Bs
    lN = torch.nn.Parameter(torch.log(th[:, 3:9].clamp(min=1.0)).clone())
    b = torch.nn.Parameter(th[:, 9:].reshape(n, 6, 4).clone())
    params = [q for q in G.parameters() if q.requires_grad] + [lN, b]
    opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, history_size=20, line_search_fn='strong_wolfe')
    ai = ANG.to(th.device)
    d = D['d'].reshape(n, 6, 4, 225)

    def loss():
        opt.zero_grad()
        W, tau = G.coef(D['Phi0'], (D['cx'], D['cy']))
        g = template(Bv, W, tau)[:, ai]
        mu = torch.exp(lN)[:, :, None, None] * g + b[..., None]
        L = nll_of(mu, d).sum()
        L.backward()
        return L
    if any(q.requires_grad for q in G.parameters()):
        opt.step(loss)
    with torch.no_grad():
        th = th.clone(); th[:, 3:9] = torch.exp(lN).clamp(1.0, 1e5); th[:, 9:] = b.reshape(n, 24).clamp(-3, 100)
    return th


def start(T, D, dev):
    d = D['d']; n = len(d)
    border = torch.ones(15, 15, dtype=torch.bool, device=dev); border[2:-2, 2:-2] = False
    b = d[..., border].median(-1).values                                            # [n, 6, 4]
    N = (d.sum((-1, -2)) - 225 * b).sum(-1).clamp(min=20)                         # [n, 6]
    # NPC_pol channel sums ~ 1.76 x per emitted photon -> rough N_t
    th = torch.cat([D['x0'][:, None], D['y0'][:, None], D['z0'][:, None].clamp(-0.55, 0.55), N / 1.76, b.reshape(n, 24)], 1)
    return th


def to_dev(fn, dev):
    Z = np.load(fn)
    return {k: torch.tensor(Z[k], device=dev, dtype=torch.float32) for k in ('d', 'doff', 'x0', 'y0', 'z0', 'Phi0', 'cx', 'cy')} | \
           {k: Z[k] for k in ('fidx', 'w', 'row')}


def crlb_xyz(T, G, D, th, bs=128):
    out = []
    for i in range(0, len(th), bs):
        sl = slice(i, i + bs)
        fj = model_fj(T, G, D['doff'][sl], D['Phi0'][sl], (D['cx'][sl], D['cy'][sl]))
        with torch.no_grad():
            mu, J = fj(th[sl])
            F = torch.einsum('nmp,nm,nmq->npq', J, 1.0 / (mu + V).clamp(min=1e-3), J)
            C = torch.linalg.pinv(F.double())
        out.append(torch.sqrt(torch.diagonal(C, dim1=1, dim2=2)[:, :3].clamp(min=0)).float())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True); ap.add_argument('--test', required=True)
    ap.add_argument('--models', nargs='+', default=['A0', 'A', 'B', 'C', 'D'])
    ap.add_argument('--rounds', type=int, default=5); ap.add_argument('--lm_iters', type=int, default=12)
    ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda')
    ap.add_argument('--ntrain', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = a.device
    torch.manual_seed(0)
    T = bank(json.load(open(PSF))['psf'], dev)
    Dtr, Dte = to_dev(a.train, dev), to_dev(a.test, dev)
    if a.ntrain:
        Dtr = {k: v[:a.ntrain] for k, v in Dtr.items()}
    t0 = time.time()
    # common start: production model LM from the table start (train and test)
    G0 = Glob('A0', dev)
    th_tr0, _ = lm_all(T, G0, Dtr, start(T, Dtr, dev), 25)
    th_te0, _ = lm_all(T, G0, Dte, start(T, Dte, dev), 25)
    print(f'start fits {time.time() - t0:.0f}s', flush=True)
    res = {}; thA_te = None
    for kind in a.models:
        G = Glob(kind, dev); th = th_tr0.clone(); hist = []
        if kind != 'A0':
            for r in range(a.rounds):
                th = global_step(T, G, Dtr, th)
                th, ll = lm_all(T, G, Dtr, th, a.lm_iters)
                hist.append(float(-ll.sum())); print(kind, 'round', r, f'train NLL {hist[-1]:.1f}', json.dumps(G.summary()), f'{time.time() - t0:.0f}s', flush=True)
        else:
            th, ll = lm_all(T, G, Dtr, th, a.lm_iters); hist.append(float(-ll.sum()))
        # held-out
        starts = [th_te0] + ([thA_te] if thA_te is not None else [])
        best = None
        for s0 in starts:
            t_, l_ = lm_all(T, G, Dte, s0.clone(), 30)
            if best is None: best = (t_, l_)
            else:
                m = l_ > best[1]
                best = (torch.where(m[:, None], t_, best[0]), torch.where(m, l_, best[1]))
        th_te, ll_te = best
        if kind == 'A': thA_te = th_te
        cr = crlb_xyz(T, G, Dte, th_te)
        np.savez(f'{a.out}/test_{kind}.npz', th=th_te.cpu().numpy(), nll=(-ll_te).cpu().numpy(), crlb=cr.cpu().numpy(),
                 fidx=Dte['fidx'], w=Dte['w'], row=Dte['row'], cx=Dte['cx'].cpu().numpy(), cy=Dte['cy'].cpu().numpy())
        np.savez(f'{a.out}/train_{kind}.npz', th=th.cpu().numpy(), nll=-ll.cpu().numpy())
        res[kind] = dict(G.summary(), train_nll=hist, test_nll=float(-ll_te.sum()), n_train=len(th), n_test=len(th_te),
                         crlb_med_nm=(np.median(cr.cpu().numpy(), 0) * np.array([128, 128, 1000])).tolist())
        torch.save(G.state_dict(), f'{a.out}/glob_{kind}.pt')
        json.dump(res, open(f'{a.out}/fit_results.json', 'w'), indent=1)
        print(kind, 'test NLL', res[kind]['test_nll'], 'crlb med nm', res[kind]['crlb_med_nm'], f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
