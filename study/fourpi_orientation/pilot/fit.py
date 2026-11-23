"""Per-event dipole orientation fit on re-cut 4Pi-SIMFLUX patches (events.py), CPU or GPU (--device).

Model of interior window j of event e, frame t (pattern angle a = t // 3), channel c, pixel p:
    mu = F_j h_t(x_j, y_j) f_a(M_e) sum_k m6_k(M_e) B_ack(x_j + doff_c, y_j + doff_c, z_j; Phi0_j + delta_a) + bg_jc
    M_e = (1 - g) I / 3 + g u u^T     (one emission tensor per event; u unit vector, g in [0, 1])
    f_a = 3 e_a^T M e_a               s-polarised excitation: e_0 = y (angle 0, k along x), e_1 = x
    h_t = 1 + m_a cos(k_a . (x, y) - psi_t)   (the file's pattern: run summary, simcode pattern_psi)
    B   = dipole-resolved 4Pi spline of the state (build like SIMCODE's table; components inc + coh (cos Phi cr - sin Phi ci))
Free per window: x, y, z (linearised around the current position, basis re-evaluated per outer pass), F, bg_c;
per event: u, g (aniso) or nothing (iso: M = I / 3, the solve's model). Poisson NLL with the read-noise shift
(mu + var vs D + var). Outputs per event: g, theta, phi (deg; camera frame, x = columns), NLL(iso) - NLL(aniso), and the
same for simulated isotropic data (the iso fit's mu, Poisson + Gaussian read noise) fitted the same way.
python fit.py --events events_010_pol.npz --state .../NPC_pol.json --coh 1.3 --summary .../locs_010.json --out fit_pol.npz
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = os.environ.get('SIMCODE_ROOT', str(Path(__file__).resolve().parents[3]))   # the simcode-dev checkout
sys.path.insert(0, ROOT)
from simcode.psf import fourpi_psf, FOURPI_KIND
from simcode.processing.fourpi_pattern_phase import pattern_psi
from torch_psf._dipole import M_to_m6

ap = argparse.ArgumentParser()
ap.add_argument('--events', required=True); ap.add_argument('--state', required=True)
ap.add_argument('--table', default='', help='take x, y, z, N, bg, Phi0 of the rows from this table (another PSF variant)')
ap.add_argument('--summary', required=True, help='locs_<file>.json of the run (pattern)')
ap.add_argument('--coh', type=float, default=1.3); ap.add_argument('--delta-deg', type=float, default=-13.9)
ap.add_argument('--var', type=float, default=1.14 ** 2)
ap.add_argument('--iters', type=int, default=300); ap.add_argument('--passes', type=int, default=2)
ap.add_argument('--batch-events', type=int, default=150); ap.add_argument('--max-events', type=int, default=0)
ap.add_argument('--sim', type=int, default=1); ap.add_argument('--threads', type=int, default=12)
ap.add_argument('--device', default='cpu'); ap.add_argument('--mem-frac', type=float, default=0.2)
ap.add_argument('--skip-events', type=int, default=0, help='resume: start at this event index (after --max-events)')
ap.add_argument('--out', required=True)
A = ap.parse_args()
torch.set_num_threads(A.threads)
DEV = torch.device(A.device)
if DEV.type == 'cuda':      # no Triton: drop torch's Triton-backed native op overrides (bmm outer product etc.)
    from torch._native import registry as _nreg; _nreg.deregister_op_overrides(disable_dsl_names=['triton', 'cutedsl'])
if DEV.type == 'cuda': torch.cuda.set_per_process_memory_fraction(A.mem_frac, DEV.index or 0)
torch.manual_seed(0); rng = np.random.default_rng(0)

E = np.load(A.events)
st = json.load(open(A.state))['psf']
t0 = time.time()
with torch.no_grad():
    SP = fourpi_psf(st, device='cpu', zmode='emitter').eval().to_spline(15, (-0.6, 0.6), **FOURPI_KIND, oversample=4, dz_um=0.01,
                                                                       zpad=3, chunk=32, components='dipole')
SP.spline.to(DEV)
IDS = SP.spline.spline_index.transpose(0, 1).to(DEV)                                  # [C, 3, 6]
print(f'dipole spline {tuple(SP.knots.shape)} ({time.time() - t0:.0f}s)', flush=True)
patf = json.load(open(A.summary))['pattern']
K2 = torch.tensor([patf[f'angle{a}']['k'] for a in range(2)], dtype=torch.float32, device=DEV)   # [2, 2] rad / px
DELTA = (0.0, math.radians(A.delta_deg))
ANG = torch.tensor([0, 0, 0, 1, 1, 1], device=DEV)
EXC = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], device=DEV)
STARTS = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=torch.float32, device=DEV)

row = E['row']
if A.table:                                    # another variant of the same candidates (same rows)
    Lt = np.load(A.table)
    src = {k: Lt[k][row] for k in ('x', 'y', 'z', 'N', 'bg', 'Phi0', 'cx', 'cy', 'w')}
    assert (src['cx'] == E['cx']).all() and (src['cy'] == E['cy']).all() and (src['w'] == E['w']).all()
else:
    src = {k: E[k] for k in ('x', 'y', 'z', 'N', 'bg', 'Phi0', 'cx', 'cy', 'w')}
ok = E['ok'] & np.isfinite(src['z'])
ev_ids = np.unique(E['ev'][ok])
cnt = np.bincount(np.searchsorted(ev_ids, E['ev'][ok]), minlength=len(ev_ids))
ev_ids = ev_ids[cnt >= 3]                                                     # >= 3 interior windows
if A.max_events: ev_ids = ev_ids[:A.max_events]
print(f'{len(ev_ids)} events with >= 3 interior windows', flush=True)


def basis(xl, yl, z, doff, Phi0):
    """-> G [n, 2 (angle), 4 (value, d/dx, d/dy, d/dz), C, 6, P*P] at the local positions (channel c at + doff_c)"""
    out = []
    for i in range(0, len(xl), 1000):
        s = slice(i, i + 1000)
        pc = torch.stack([xl[s, None] + doff[s, :, 0], yl[s, None] + doff[s, :, 1], z[s, None].expand(-1, 4)], -1)   # [n, C, 3]
        with torch.no_grad():
            V = SP.spline.evaluate_splines(pc[:, :, None, None, :].expand(-1, -1, 3, 6, -1), IDS, True)   # 4 x [n, C, 3, 6, P, P]
        V = torch.stack(V, 1).flatten(-2)                                     # [n, 4, C, 3, 6, PP]
        ga = []
        for a in range(2):
            ph = Phi0[s] + DELTA[a]
            w = torch.stack([torch.ones_like(ph), A.coh * torch.cos(ph), -A.coh * torch.sin(ph)], 1)   # [n, 3]
            ga.append(torch.einsum('nf,nvcfkp->nvckp', w, V))
        out.append(torch.stack(ga, 1))
    return torch.cat(out)


def tensor_M(u, g):
    u = u / u.norm(dim=-1, keepdim=True)
    I3 = torch.eye(3, device=u.device)
    return (1 - g)[..., None, None] * I3 / 3 + g[..., None, None] * u[..., :, None] * u[..., None, :]


def fit(D, G, x0, y0, psi, mod, evi, nev, F0, bg0, aniso, u0=None, g0=None, iters=300):
    """D [n, 6, C, PP]; G basis at (x0, y0, z0); evi [n] event index 0..nev-1. Starts: S orientation starts (aniso).
    Returns dict of per-window / per-event parameters (best start) and per-event NLL."""
    n = len(D)
    S = 1 if not aniso else (len(STARTS) if u0 is None else 1)
    d = torch.zeros(S, n, 3, device=DEV, requires_grad=True)
    lF = torch.log(F0.clamp(min=10.0))[None].repeat(S, 1).requires_grad_(True)
    lb = torch.log(bg0.clamp(min=0.02))[None].repeat(S, 1, 1).requires_grad_(True)
    params = [dict(params=[d], lr=0.01), dict(params=[lF], lr=0.01), dict(params=[lb], lr=0.02)]
    if aniso:
        if u0 is None:
            uu = (STARTS / STARTS.norm(dim=1, keepdim=True))[:, None].repeat(1, nev, 1)
            gr = torch.full((S, nev), math.log(0.3 / 0.7), device=DEV)
        else:
            uu = u0[None].clone(); gr = torch.logit(g0.clamp(0.02, 0.98))[None].clone()
        uu.requires_grad_(True); gr.requires_grad_(True)
        params += [dict(params=[uu], lr=0.03), dict(params=[gr], lr=0.05)]
    opt = torch.optim.Adam(params)
    Dv = D + A.var
    for it in range(iters + 1):
        if aniso:
            M = tensor_M(uu, torch.sigmoid(gr))                              # [S, nev, 3, 3]
        else:
            M = (torch.eye(3, device=DEV) / 3).expand(S, nev, 3, 3)
        m6 = M_to_m6(M.reshape(-1, 3, 3)).reshape(S, nev, 6)[:, evi]          # [S, n, 6]
        fa = 3 * torch.einsum('ai,seij,aj->sea', EXC, M, EXC)[:, evi]                       # [S, n, 2]
        Gm = torch.einsum('snk,navckp->snavcp', m6, G)                         # [S, n, 2, 4, C, PP]
        img = Gm[:, :, :, 0] + (d[:, :, None, :, None, None] * Gm[:, :, :, 1:]).sum(3)              # [S, n, 2, C, PP]
        xs = x0 + d[..., 0]; ys = y0 + d[..., 1]
        arg = K2[ANG, 0] * xs[..., None] + K2[ANG, 1] * ys[..., None] - psi                # [S, n, 6]
        h = 1 + mod * torch.cos(arg)
        amp = torch.exp(lF)[..., None] * h * fa[:, :, ANG]                                 # [S, n, 6]
        mu = amp[..., None, None] * img[:, :, ANG] + torch.exp(lb)[:, :, None, :, None]    # [S, n, 6, C, PP]
        mv = mu.clamp(min=1e-4) + A.var
        nll_w = (mv - Dv.clamp(min=0) * torch.log(mv)).sum((2, 3, 4))                     # [S, n]
        if it == iters: break
        opt.zero_grad(); nll_w.sum().backward(); opt.step()
        with torch.no_grad():
            d.clamp_(-0.6, 0.6)
    with torch.no_grad():
        nll_e = torch.zeros(S, nev, device=DEV).index_add_(1, evi, nll_w)
        b = nll_e.argmin(0)                                                                 # best start per event
        bw = b[evi]; ar = torch.arange(n, device=DEV)
        res = dict(d=d[bw, ar].detach(), lF=lF[bw, ar].detach(), lb=lb[bw, ar].detach(), nll_e=nll_e[b, torch.arange(nev, device=DEV)],
                   mu=mu[bw, ar].detach())
        if aniso:
            u = uu[b, torch.arange(nev, device=DEV)]; res['u'] = u / u.norm(dim=-1, keepdim=True); res['g'] = torch.sigmoid(gr[b, torch.arange(nev, device=DEV)])
            res['nll_starts'] = nll_e.T
    return res


def run_event_batch(D, w, evi, nev):
    """two-model fit with outer passes; w dict of per-window tensors (xl, yl, z, doff, Phi0, psi, mod, F0, bg0)"""
    out = {}
    for model in ('iso', 'aniso'):
        xl, yl, z = w['xl'].clone(), w['yl'].clone(), w['z'].clone()
        F0, bg0 = w['F0'], w['bg0']; u0 = g0 = None
        for p in range(A.passes):
            G = basis(xl, yl, z, w['doff'], w['Phi0'])
            r = fit(D, G, xl, yl, w['psi'], w['mod'], evi, nev, F0, bg0, model == 'aniso', u0, g0, A.iters if p == 0 else A.iters // 2)
            xl = xl + r['d'][:, 0]; yl = yl + r['d'][:, 1]; z = z + r['d'][:, 2]
            F0, bg0 = torch.exp(r['lF']), torch.exp(r['lb'])
            if model == 'aniso':
                u0, g0 = r['u'], r['g']
                if p == 0: ns0 = r['nll_starts']
        if model == 'aniso': r['nll_starts'] = ns0
        r.update(xl=xl, yl=yl, z=z)
        out[model] = r
    return out


cols = {k: [] for k in ('ev', 'nwin', 'N', 'x', 'y', 'g', 'theta', 'phi', 'dnll', 'nll_iso', 'g_sim', 'theta_sim', 'phi_sim', 'dnll_sim',
                        'start_spread', 'dz_nm', 'dxy_nm', 'dev_iso_px')}
evw = E['ev']
for bi in range(A.skip_events, len(ev_ids), A.batch_events):
    tb = time.time()
    eb = ev_ids[bi:bi + A.batch_events]
    j = np.nonzero(np.isin(evw, eb) & ok)[0]
    evi_np = np.searchsorted(eb, evw[j]); evi = torch.tensor(evi_np, device=DEV); nev = len(eb)
    D = torch.tensor(E['img'][j].astype(np.float32), device=DEV).flatten(-2)                          # [n, 6, C, PP]
    cx, cy = src['cx'][j].astype(np.float64), src['cy'][j].astype(np.float64)
    psi, mod, _ = pattern_psi(patf, cx, cy, DEV)
    W = dict(xl=torch.tensor(src['x'][j] - cx, dtype=torch.float32, device=DEV), yl=torch.tensor(src['y'][j] - cy, dtype=torch.float32, device=DEV),
             z=torch.tensor(src['z'][j], dtype=torch.float32, device=DEV), doff=torch.tensor(E['doff'][j], device=DEV), Phi0=torch.tensor(src['Phi0'][j], device=DEV),
             psi=psi, mod=mod, F0=torch.tensor(src['N'][j] / 6.0, dtype=torch.float32, device=DEV), bg0=torch.tensor(src['bg'][j], dtype=torch.float32, device=DEV))
    R = run_event_batch(D, W, evi, nev)
    ri, ra = R['iso'], R['aniso']
    dn = (ri['nll_e'] - ra['nll_e']).cpu().numpy()
    Dv = D + A.var; mv = ri['mu'].clamp(min=1e-4) + A.var
    dv = (Dv.clamp(min=1e-6) * torch.log(Dv.clamp(min=1e-6) / mv) - (Dv - mv)).sum((1, 2, 3)).cpu().numpy()   # deviance / 2 per window
    npx = D[0].numel()
    u = ra['u'].cpu().numpy(); u = u * np.sign(u[:, 2:3] + 1e-12)                                 # upper hemisphere
    th = np.degrees(np.arccos(np.clip(u[:, 2], -1, 1))); ph = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360
    ns = ra['nll_starts'].cpu().numpy(); spread = np.sort(ns, 1)[:, 1] - ns.min(1)                # second-best start minus best
    for k, v in (('ev', eb), ('nwin', np.bincount(evi_np, minlength=nev)), ('N', np.bincount(evi_np, src['N'][j], minlength=nev)),
                 ('x', np.bincount(evi_np, src['x'][j], minlength=nev) / np.bincount(evi_np, minlength=nev)),
                 ('y', np.bincount(evi_np, src['y'][j], minlength=nev) / np.bincount(evi_np, minlength=nev)),
                 ('g', ra['g'].cpu().numpy()), ('theta', th), ('phi', ph), ('dnll', dn), ('nll_iso', ri['nll_e'].cpu().numpy()), ('start_spread', spread),
                 ('dev_iso_px', np.bincount(evi_np, dv, minlength=nev) / (np.bincount(evi_np, minlength=nev) * npx)),
                 ('dz_nm', np.bincount(evi_np, ((ra['z'] - ri['z']) * 1000).cpu().numpy(), minlength=nev) / np.bincount(evi_np, minlength=nev)),
                 ('dxy_nm', np.bincount(evi_np, (torch.hypot(ra['xl'] - ri['xl'], ra['yl'] - ri['yl']) * 128).cpu().numpy(), minlength=nev) / np.bincount(evi_np, minlength=nev))):
        cols[k].append(np.asarray(v))
    if A.sim:   # isotropic control: data drawn from the iso fit's expectation, fitted the same way from the same starts
        mu = ri['mu']
        Ds = (torch.poisson(mu) + math.sqrt(A.var) * torch.randn_like(mu))
        Ws = dict(W, xl=ri['xl'], yl=ri['yl'], z=ri['z'], F0=torch.exp(ri['lF']), bg0=torch.exp(ri['lb']))
        Rs = run_event_batch(Ds, Ws, evi, nev)
        us = Rs['aniso']['u'].cpu().numpy(); us = us * np.sign(us[:, 2:3] + 1e-12)
        cols['g_sim'].append(Rs['aniso']['g'].cpu().numpy()); cols['dnll_sim'].append((Rs['iso']['nll_e'] - Rs['aniso']['nll_e']).cpu().numpy())
        cols['theta_sim'].append(np.degrees(np.arccos(np.clip(us[:, 2], -1, 1)))); cols['phi_sim'].append(np.degrees(np.arctan2(us[:, 1], us[:, 0])) % 360)
    gcat = np.concatenate(cols['g']); dcat = np.concatenate(cols['dnll'])
    msg = f'events {bi + nev}/{len(ev_ids)} ({len(j)} windows, {time.time() - tb:.0f}s): g median {np.median(gcat):.3f}, dNLL median {np.median(dcat):.1f}'
    if A.sim:
        gs = np.concatenate(cols['g_sim']); ds = np.concatenate(cols['dnll_sim'])
        msg += f' | sim iso: g median {np.median(gs):.3f}, dNLL median {np.median(ds):.1f}'
    print(msg, flush=True)
    np.savez(A.out, **{k: np.concatenate(v) for k, v in cols.items() if v}, args=json.dumps(vars(A)))
print(f'done {time.time() - t0:.0f}s -> {A.out}', flush=True)
