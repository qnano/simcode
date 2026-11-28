"""Paired simulation (DESIGN_4PI_v2 section 5.2): the v5 front (det4pi_pol detector + v10pol emitter network + FourPiSolve, the v5 resolved NPC
config) and the new joint front (4Pi detection network + joint intensity solve + FourPiSolve) on IDENTICAL simulated 4Pi-SIMFLUX scenes.

Scenes (simcode.v1net.sim4pi.Sim4Pi6 on MultiChannelAcquisitionSim): preset 'npc' (default): NPC geometry (kind 'npc': pores at the real 2.3 /
um^2, ON emitters on random corners, real density 0.1-0.6 ON emitters / um^2 / frame), NPC cell registration, the wide brightness / z / background ranges, no PSF bank (one PSF: the truth is known),
truth 'angle' (default): the per-angle photoselected PSF Ct (both angles rendered with their own PSF, 4Pi offset +2.846 deg, coherence
1.2209 x the model, photoselected per-angle background) = the real-data model of the new front; truth 'iso': the v5 model (NPC_pol,
-13.9 deg, coherence 1.3). Preset 'wide': the training preset of the live args (PSF bank: model mismatch for both fronts).
Each front uses ITS OWN settings, as on real data: v5 = its networks, iso PSF, delta -13.9 deg, coh 1.3; the new front = the joint solve's
PSF(s) (per-angle LUTs in the templates and FourPiSolve's per-frame windows), --delta_deg / --coh (default the PSF's notes.use).
Pattern: the true per-scene SIM pattern (k, phases, depth) at every localization. 4Pi phase: --phase 'offset' (default): the true phase
field plus ONE constant per front, fitted on its bright isolated localizations (FourPiSolve fit_phi, circular mean of fitted - true), i.e.
what the per-file phase-field estimation absorbs of a front's model offset; 'true': the true phase field. The estimated per-file pattern /
phase field is the job of the SI movie simulations through the full pipeline (DESIGN 5.3).
FourPiSolve: stage D of the pipeline (on-through with z starts -0.5 / 0 / 0.5 periods, kinetics from two starts kept when chi2 drops by
> dnll, good = chi2 / dof < chi2_max), the v5 config's iters / sb / dnll / chi2_max / min_photons / p_min for both fronts.

Matching: per window, Hungarian on the lateral distance (<= 1 px, no z gate: hops are a metric) between GOOD localizations and the
labels (Sim4Pi6.labels: >= 150 detected photons, on >= 1 frame) whose candidate pixel lies inside the patch-valid area of both fronts.
Reported per front and per bin of true z (edges -0.5 .. 0.5, the +-0.4 um edges included), true detected photons and nearest-neighbour
distance (density): n_gt, recall, localizations (good), false positives (good, unmatched; binned by their own z / photons), lateral /
axial precision (robust SD of the non-hop errors) and bias, fringe-hop rate (|dz| > period / 2), z-scores (dz / sz). Paired (emitters
localized by both fronts): z SD ratio new / v5 with a window bootstrap 95 % upper bound, hop difference (percentage points), lateral RMSE
ratio, localization ratio; and the gates of section 5.2 (z SD ratio <= 1.05 per z bin with upper bound <= 1.08, hops <= v5 + 0.2 pp,
lateral RMSE ratio <= 1.03, localizations >= 0.97 x v5) as PASS / FAIL. Photon scale (section 5.2 check): (a) on the emitters localized by
both fronts, sum_tc Y[..., 0] of the new front against v10's mf read-out and against the true detected photons; (b) on the SAME detections
(the v5 candidates with v10's prior positions fed to the joint solve, network-free median background start): median ratio, ratio of sums, and
the ratio of sums per (frame, channel) of Y[..., 0] joint / v10 (independent of the detection network's quality).

Smoke test with untrained networks: --det <any 4Pi detection network v1net.pt> and no --jsolve (an untrained JointFourPi with
--solve field / local = the Poisson-weighted solve, PSFs from the live args). Real numbers after training:
  python analysis/fourpi_final/paired_sim.py --det RUN/det_recal/v1net.pt --sigma_scale RUN/det_recal/sigma_scale.json \
      --jsolve RUN/jsolve/jsolve4pi.pt --n_batches 64 --out OUT
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch

V5CFG = '/mnt/data/dmdsf/simcode2_out/fourpi_v5/work/pipeline/NPC/config_resolved.json'
RUN = Path.home()/'simcode2/out/4pi_final/runs/final'
Z_EDGES = (-0.5, -0.4, -0.2, 0.0, 0.2, 0.4, 0.5)
N_EDGES = (150, 500, 1000, 2000, 4000, 1e9)
NN_EDGES = (0, 3, 5, 8, 1e9)
dev = 'cuda'


# ---------------------------------------------------------------------------------------------------- scenes
def scene_live(a):
    """live args of the scenes"""
    from simcode.v1net.sim4pi import wide_preset, PSF_ANGLE, DELTA_ANGLE_DEG, COH_ANGLE
    if a.preset == 'wide':
        return json.loads(Path(a.live).read_text())
    work = json.loads(Path(a.live).read_text())['work']
    if a.truth == 'angle':
        L = wide_preset(PSF_ANGLE[0], work, psf_angle1=PSF_ANGLE[1], coh=COH_ANGLE, delta_deg=DELTA_ANGLE_DEG)
        coh, delta = COH_ANGLE, DELTA_ANGLE_DEG
    else:
        v5 = json.load(open(a.v5_config))['fourpi']
        L = wide_preset(v5['psf'], work); coh, delta = v5['coh'], v5['delta_deg']
    # the truth has the in-situ coherence: PSF states with gamma x coh (one PSF, no bank)
    out = Path(a.out)/'truth_psf'; out.mkdir(parents=True, exist_ok=True)
    for key in ('psf', 'psf_angle1'):
        if key not in L: continue
        st = json.loads(Path(L[key]).read_text())
        st['psf']['gamma'] = float(min(st['psf']['gamma']*coh, 0.98))
        f = out/f'{key}.json'; f.write_text(json.dumps(st)); L[key] = str(f)
    L['sim'].update(n_psf=1, cells=['NPC'])
    L['sim'].pop('gamma_rng', None)
    L['sample'].update(kind='npc', dens=[0.1, 0.6], delta_deg=delta)
    L['sample'].pop('delta_rng', None)
    L['_note'] = f'paired simulation truth {a.truth}: coherence {coh} x model, delta {delta} deg, NPC rings at real density'
    return L


def true_pattern(sc, b, cx, cy):
    """per localization (window b, candidate ch0 pixel cx, cy) the FourPiSolve pattern arguments: m [n, 6], psi [n, 6] (relative to the
    candidate pixel) and the k2 wave vectors of the scenes"""
    s = sc['scene']
    k = s['k'][b]                                                                         # [n, 2, 2]
    X = cx.float() + sc['ox'][b]; Y = cy.float() + sc['oy'][b]
    psi, m = [], []
    for t in range(6):
        aa, st = t//3, t % 3
        psi.append(s['psi'][b, aa, st] - (k[:, aa, 0]*X + k[:, aa, 1]*Y)); m.append(s['m'][b])
    return torch.stack(m, 1), torch.stack(psi, 1), k


def true_phase(sim, sc, b, x, y):
    """the scene's 4Pi phase field at window positions x, y (ch0 px)"""
    s = sc['scene']; H, W = sim.H, sim.W; c = s['cxy'][b]
    return s['phi_off'][b] + math.radians(sim.phase_field_deg)*(c[:, 0]*x/W + c[:, 1]*y/H + c[:, 2]*(x/W)*(y/H))


# ---------------------------------------------------------------------------------------------------- fronts
class V5Front:
    def __init__(self, cfg):
        from simcode.emitter.fourpi import load as load_emitter
        from simcode.detector.model import load as dload
        from simcode.detector.select import select_points
        from simcode.solve.fourpi import FourPiSolve
        from simcode.setups import get
        self.f = cfg['fourpi']
        self.net, _ = load_emitter(self.f['emitter']); self.net.use_cs = self.f['learned_cs']
        self.det, _ = dload(self.f['detector']); self.sel = select_points
        self.sv = FourPiSolve(self.net.lut, self.net.wins, **get(cfg['setup']).solve_kw(cfg, self.net)); self.sv.tab_lim = None
        self.sv.coh_scale = self.f['coh']
        self.K = self.net.K

    @torch.no_grad()
    def readouts(self, S, sc, P=15):
        from simcode.v1net.joint_fourpi import gather_patches
        f = self.f; h = P//2; H = sc['img'].shape[-1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            dout = self.det(sc['det_in'].float())
        cc = self.sel({k: v.float() for k, v in dout.items()}, k=2048, p_min=f['p_min'])
        ok = torch.isfinite(cc['logit']) & (cc['ix'] >= h + 1) & (cc['ix'] < H - h - 1) & (cc['iy'] >= h + 1) & (cc['iy'] < H - h - 1)
        b, cy, cx = cc['b'][ok].long(), cc['iy'][ok].long(), cc['ix'][ok].long()
        _, ctr, doff = S.native_centres(sc, b, cx, cy)
        img, valid = gather_patches(sc['img'].float(), b, ctr, P)
        v = valid.reshape(len(b), -1).all(1)
        b, cx, cy, ctr, doff, img = b[v], cx[v], cy[v], ctr[v], doff[v], img[v]
        outs = [self.net(img[i:i + 1500], doff[i:i + 1500], learned=f['learned']) for i in range(0, len(b), 1500)]
        o = {k: torch.cat([u[k] for u in outs]) if outs else torch.zeros(0) for k in ('Y', 'Lb', 'dxy', 'z', 'ls', 'W', 'Wsum')}
        kp = o['Y'][..., 0].sum((1, 2)) >= f['min_photons'] if len(b) else torch.zeros(0, dtype=torch.bool, device=dev)
        o = {k: v[kp] for k, v in o.items()}
        return dict(b=b[kp], cx=cx[kp], cy=cy[kp], doff=doff[kp], oo=dict(o, sb=torch.full((int(kp.sum()), 4), f['sb'], device=dev)))


class JointFront:
    def __init__(self, a, live):
        from simcode.v1net.train_pint import load_base
        from simcode.v1net.sigma_scale import load as load_scale
        from simcode.v1net import joint_fourpi as J4
        from simcode.v1net.train_jsolve4pi import lut_of, load_jsolve4pi, psf_use
        from simcode.solve.fourpi import FourPiSolve
        if a.jsolve:
            _, self.J, M = load_jsolve4pi(a.jsolve, dev); use = M.get('psf_use') or {}
            psf = M['psf']; self.bg_start = M.get('bg_start', 'auto')
        else:          # untrained: the Poisson-weighted solve (smoke test), the live args' PSFs
            self.J = J4.JointFourPi(solve=a.solve).to(dev).eval()
            self.J.lut = lut_of(live['psf'], live.get('work'), dev)
            if live.get('psf_angle1'):
                self.J.luts_angle = [self.J.lut, lut_of(live['psf_angle1'], live.get('work'), dev)]
            use = psf_use(live['psf']) or {}; psf = live['psf']; self.bg_start = 'auto'
        self.A, _ = load_base(a.det, dev)
        self.cal = load_scale(a.sigma_scale) if a.sigma_scale else None
        delta = a.delta_deg if a.delta_deg is not None else use.get('delta_deg', -13.9)
        self.coh = a.coh if a.coh is not None else use.get('coh', 1.3)
        self.sv = FourPiSolve(self.J.lut, (('inc', 0.0),)*self.J.K, delta=(0.0, math.radians(delta))); self.sv.tab_lim = None
        self.sv.coh_scale = self.coh; self.sv.luts_angle = self.J.luts_angle
        self.K = self.J.K; self.p_nb = a.p_nb
        self.info = dict(psf=psf, per_angle=self.J.luts_angle is not None, delta_deg=delta, coh=self.coh, solve=self.J.solve_mode,
                         trained=bool(a.jsolve))

    @torch.no_grad()
    def readouts(self, S, sc, f, P=15):
        from simcode.v1net.train_jsolve4pi import detections, det_native
        from simcode.v1net import joint_fourpi as J4
        h = P//2; H = sc['img'].shape[-1]
        r, out = detections(self.A, sc['frames'].float(), self.p_nb, self.cal)
        if len(r['p']) == 0:
            return None
        det = det_native(S, sc, r)
        b0 = J4.bg_start(self.A, out, S.native_grids(sc), sc['img'].float(), stacked=S.input == 'stacked', mode=self.bg_start)
        o = self.J(sc['img'].float(), b0, det)
        cx, cy = torch.round(det['x']).long(), torch.round(det['y']).long()
        valid = o['patches']['valid'].reshape(len(cx), -1).all(1)
        kp = (det['p'] >= f['p_min']) & (cx >= h + 1) & (cx < H - h - 1) & (cy >= h + 1) & (cy < H - h - 1) & valid & \
            (o['Y'][..., 0].sum((1, 2)) >= f['min_photons'])
        sig = torch.stack([det['sx'], det['sy'], det['sz']], 1).clamp(min=1e-6)
        W = o['W']; Ws = o['Wsum']
        oo = dict(Y=o['Y'][kp], Lb=o['Lb'][kp], dxy=det['dxy'][kp], z=det['z'][kp], ls=sig.log()[kp], W=W[kp], Wsum=Ws[kp],
                  sb=torch.full((int(kp.sum()), 4), f['sb'], device=dev))
        return dict(b=det['b'][kp], cx=cx[kp], cy=cy[kp], doff=det['doff'][kp], oo=oo)


@torch.no_grad()
def same_detection_photons(J, S, sc, R, P=15):
    """photon-scale check on the SAME detections: the v5 front's candidates with v10's prior positions as the joint solve's detections
    (network-free background start: the median of every frame / channel crop) -> per detection sum_tc Y[..., 0] of the joint solve and of
    v10 ([n] each), and per (frame, channel) [n, T, C] both"""
    from simcode.v1net.joint_fourpi import paint
    if R is None or not len(R['b']):
        return None
    o = R['oo']; b = R['b']
    _, ctr, doff = S.native_centres(sc, b, R['cx'], R['cy'])
    sig = torch.exp(o['ls'])
    det = dict(b=b, x=R['cx'].float() + o['dxy'][:, 0], y=R['cy'].float() + o['dxy'][:, 1], dxy=o['dxy'], z=o['z'], ctr=ctr, doff=doff,
               p=torch.ones(len(b), device=dev), N=o['Y'][..., 0].sum((1, 2)), sx=sig[:, 0], sy=sig[:, 1], sz=sig[:, 2])
    img = sc['img'].float()
    b0 = img.flatten(-2).median(-1).values[..., None, None].expand_as(img).contiguous()
    oj = J(img, b0, det)
    return oj['Y'][..., 0], o['Y'][..., 0]


def stage_d(sv, oo, Phi0, doff, m, psi, f, T=6):
    """the pipeline's final solve (processing.fourpi.solve_file stage D) -> th [n, 3], sig [n, 3], good [n], N [n]"""
    from simcode.solve.fourpi import kin_starts, best_of
    cols = {k: [] for k in ('th', 'sig', 'good', 'N')}
    n = len(Phi0)
    for i in range(0, n, f['batch']):
        j = slice(i, i + f['batch'])
        o = {k: v[j] for k, v in oo.items()}
        arg = (Phi0[j], doff[j], m[j], psi[j])
        ron = sv.solve(o, *arg, mode='on', iters=f['iters'], Lam=f['z_period_um'], zstarts=tuple(f['zstarts']))
        o2 = dict(o, z0=ron['th'][:, 2], xy0=ron['th'][:, :2])
        k1, k2 = kin_starts({'th': torch.cat([ron['th'][:, :3], o['Y'][..., 0].sum(2).clamp(min=0)/0.85], 1)}, m[j], psi[j], sv)
        rk = best_of(sv.solve(o2, *arg, mode='kin', kin0=k1, iters=f['iters'], zstarts=(0.0,)),
                     sv.solve(o2, *arg, mode='kin', kin0=k2, iters=f['iters'], zstarts=(0.0,)))
        usek = (ron['chi2'] - rk['chi2']) > f['dnll']
        pick = lambda A, B: torch.where(usek.reshape(-1, *([1]*(A.dim() - 1))), A, B)
        nY = T*4*o['Y'].shape[-1]; dof = torch.where(usek, torch.tensor(nY - 10.0, device=dev), torch.tensor(nY - 8.0, device=dev))
        chi2 = pick(rk['chi2'], ron['chi2'])
        tw = (torch.minimum(rk['th'][:, 5], torch.tensor(float(T), device=dev)) - torch.maximum(rk['th'][:, 4], torch.tensor(0.0, device=dev))).clamp(min=0)
        cols['th'].append(pick(rk['th'][:, :3], ron['th'][:, :3])); cols['sig'].append(pick(rk['sig'][:, :3], ron['sig'][:, :3]))
        cols['good'].append(chi2/dof < f['chi2_max']); cols['N'].append(torch.where(usek, rk['th'][:, 3]*tw, ron['th'][:, 3]*T))
    return {k: torch.cat(v) if v else torch.zeros(0, device=dev) for k, v in cols.items()}


def phase_offset(sv, R, sc_list, f):
    """one constant 4Pi phase offset per front: fit_phi on bright isolated localizations, circular mean of (fitted - true)"""
    d = []
    for R1, sc in zip(R, sc_list):
        if R1 is None: continue
        k = (R1['oo']['Y'][..., 0].sum((1, 2)) > 1500).nonzero()[:, 0][:400]
        if len(k) < 5: continue
        o = {kk: v[k] for kk, v in R1['oo'].items()}
        rp = sv.solve(o, torch.zeros(len(k), device=dev), R1['doff'][k], R1['m'][k], R1['psi'][k], mode='free', fit_phi=True, iters=f['iters'],
                      Lam=f['z_period_um'])
        d.append(rp['th'][:, -5] - R1['Phi_true'][k])
    if not d: return 0.0
    d = torch.cat(d)
    return float(torch.atan2(torch.sin(d).mean(), torch.cos(d).mean()))


# ---------------------------------------------------------------------------------------------------- evaluation
def match(lab, b, x, y, nwin, max_d=1.0):
    """per window Hungarian on the lateral distance -> (index into localizations, index into labels)"""
    from scipy.optimize import linear_sum_assignment
    li, gi = [], []
    lb, lx, ly = lab['b'], lab['x'], lab['y']
    for w in range(nwin):
        a = np.nonzero(b == w)[0]; g = np.nonzero(lb == w)[0]
        if not len(a) or not len(g): continue
        D = np.hypot(x[a, None] - lx[None, g], y[a, None] - ly[None, g])
        r, c = linear_sum_assignment(np.where(D <= max_d, D, 1e6))
        k = D[r, c] <= max_d
        li += a[r[k]].tolist(); gi += g[c[k]].tolist()
    return np.asarray(li, int), np.asarray(gi, int)


def rsd(v): return float(1.4826*np.median(np.abs(v - np.median(v)))) if len(v) > 5 else float('nan')


def binstats(ex, ey, ez, sz, hop):
    ok = ~hop
    return dict(n=int(len(ez)), hop_pct=float(100*hop.mean()) if len(ez) else float('nan'),
                x_sd_nm=108.33*rsd(ex[ok]), y_sd_nm=108.33*rsd(ey[ok]), x_bias_nm=108.33*float(np.median(ex[ok])) if ok.sum() else float('nan'),
                z_sd_nm=1000*rsd(ez[ok]), z_bias_nm=1000*float(np.median(ez[ok])) if ok.sum() else float('nan'),
                lat_rmse_nm=108.33*float(np.sqrt(np.mean(ex[ok]**2 + ey[ok]**2)/2)) if ok.sum() else float('nan'),
                zscore_sd=rsd(ez[ok]/np.maximum(sz[ok], 1e-6)))


def evaluate(F, edges_of, a):
    """F[front] = dict of concatenated arrays (localizations: lb, lx, ly, lz, lsz, lgood, lN, lY0, matched gt index; labels: gb, gx, gy, gz, gN,
    gnn, gin) -> per-front binned metrics, paired metrics and gates"""
    out = {}
    Lam = a.z_period_um
    for name, D in F.items():
        g = D['gt']; L = D['loc']
        res = dict(n_gt=int(g['inside'].sum()), n_loc_good=int(L['good'].sum()))
        mi, gi = L['mi'], L['gi']
        ex = L['x'][mi] - g['x'][gi]; ey = L['y'][mi] - g['y'][gi]; ez = L['z'][mi] - g['z'][gi]
        hop = np.abs(ez) > Lam/2
        res['all'] = binstats(ex, ey, ez, L['sz'][mi], hop); res['all']['recall'] = len(mi)/max(res['n_gt'], 1)
        fp = np.setdiff1d(np.nonzero(L['good'])[0], mi)
        res['all']['fp'] = int(len(fp))
        for key, edges, gv, lv in (('z', Z_EDGES, g['z'], L['z']), ('photons', N_EDGES, g['N'], L['N']), ('nn_px', NN_EDGES, g['nn'], None)):
            res[key] = {}
            for lo, hi in zip(edges[:-1], edges[1:]):
                kg = g['inside'] & (gv >= lo) & (gv < hi)
                km = (gv[gi] >= lo) & (gv[gi] < hi)
                st = binstats(ex[km], ey[km], ez[km], L['sz'][mi][km], hop[km])
                st['n_gt'] = int(kg.sum()); st['recall'] = float(km.sum()/max(kg.sum(), 1))
                if lv is not None: st['fp'] = int(((lv[fp] >= lo) & (lv[fp] < hi)).sum())
                res[key][f'{lo:g}..{hi:g}'] = st
        out[name] = res
    # paired: emitters localized (good) by both fronts
    if {'v5', 'new'} <= set(F):
        A, B = F['v5'], F['new']
        common, ia, ib = np.intersect1d(A['loc']['gi'], B['loc']['gi'], return_indices=True)
        g = A['gt']
        def err(D, ii):
            L = D['loc']; m = L['mi'][ii]; gg = L['gi'][ii]
            return L['x'][m] - g['x'][gg], L['y'][m] - g['y'][gg], L['z'][m] - g['z'][gg], L['Y0'][m]
        xa, ya, za, Ya = err(A, ia); xb, yb, zb, Yb = err(B, ib)
        rng = np.random.default_rng(1)
        win = g['b'][common]
        P = dict(n_common=int(len(common)), loc_ratio_good=out['new']['n_loc_good']/max(out['v5']['n_loc_good'], 1),
                 tp_ratio=len(B['loc']['mi'])/max(len(A['loc']['mi']), 1), z_bins={})
        okb = (np.abs(za) <= Lam/2) & (np.abs(zb) <= Lam/2)
        P['hop_pp_new_minus_v5'] = float(100*(np.mean(np.abs(zb) > Lam/2) - np.mean(np.abs(za) > Lam/2))) if len(common) else float('nan')
        P['lat_rmse_ratio'] = float(np.sqrt(np.mean(xb[okb]**2 + yb[okb]**2))/max(np.sqrt(np.mean(xa[okb]**2 + ya[okb]**2)), 1e-9)) if okb.sum() else float('nan')
        gates = []
        uw = np.unique(win)
        for lo, hi in zip(Z_EDGES[:-1], Z_EDGES[1:]):
            k = okb & (g['z'][common] >= lo) & (g['z'][common] < hi)
            if k.sum() < 20: P['z_bins'][f'{lo:g}..{hi:g}'] = dict(n=int(k.sum())); continue
            ratio = rsd(zb[k])/max(rsd(za[k]), 1e-12)
            bs = []
            for _ in range(a.n_boot):      # window bootstrap
                ws = rng.choice(uw, len(uw), replace=True)
                cnt = np.bincount(np.searchsorted(uw, ws), minlength=len(uw))
                wt = cnt[np.searchsorted(uw, win[k])]
                idx = np.repeat(np.nonzero(k)[0], wt)
                if len(idx) > 20: bs.append(rsd(zb[idx])/max(rsd(za[idx]), 1e-12))
            up = float(np.quantile(bs, 0.95)) if bs else float('nan')
            P['z_bins'][f'{lo:g}..{hi:g}'] = dict(n=int(k.sum()), z_sd_ratio=ratio, z_sd_ratio_up95=up)
            gates.append((f'z SD ratio, z {lo:g}..{hi:g}', ratio <= 1.05 and up <= 1.08, f'{ratio:.3f} (95 % up {up:.3f}); gate <= 1.05 / 1.08'))
        gates.append(('fringe hops', P['hop_pp_new_minus_v5'] <= 0.2, f"{P['hop_pp_new_minus_v5']:+.2f} pp; gate <= +0.2"))
        gates.append(('lateral RMSE ratio', P['lat_rmse_ratio'] <= 1.03, f"{P['lat_rmse_ratio']:.3f}; gate <= 1.03"))
        gates.append(('localizations (good)', P['loc_ratio_good'] >= 0.97, f"{P['loc_ratio_good']:.3f} x v5; gate >= 0.97"))
        P['gates'] = [dict(gate=n, passed=bool(p), value=v) for n, p, v in gates]
        # photon scale: sum_tc Y[..., 0] of the new front vs v10's mf on the same emitters, and against the true detected photons
        Nt = g['N'][common]
        ok = (Ya > 0) & (Yb > 0)
        P['photon_scale'] = dict(n=int(ok.sum()), median_ratio_new_over_v5=float(np.median(Yb[ok]/Ya[ok])) if ok.sum() else float('nan'),
                                 slope_new_on_v5=float((Yb[ok]*Ya[ok]).sum()/max((Ya[ok]**2).sum(), 1e-9)) if ok.sum() else float('nan'),
                                 median_ratio_v5_over_true=float(np.median(Ya[ok]/Nt[ok])) if ok.sum() else float('nan'),
                                 median_ratio_new_over_true=float(np.median(Yb[ok]/Nt[ok])) if ok.sum() else float('nan'))
        out['paired'] = P
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--v5_config', default=V5CFG)
    ap.add_argument('--live', default=str(RUN/'live_4pi_wide.json'), help='live args (work folder; the scenes for --preset wide)')
    ap.add_argument('--preset', default='npc', choices=('npc', 'wide'))
    ap.add_argument('--truth', default='angle', choices=('angle', 'iso'))
    ap.add_argument('--det', default=str(RUN/'det_recal/v1net.pt'))
    ap.add_argument('--sigma_scale', default=None)
    ap.add_argument('--jsolve', default=None, help='jsolve4pi.pt (none: untrained JointFourPi, smoke test)')
    ap.add_argument('--solve', default='field', choices=('field', 'local'), help='untrained JointFourPi only')
    ap.add_argument('--delta_deg', type=float, default=None); ap.add_argument('--coh', type=float, default=None)
    ap.add_argument('--p_nb', type=float, default=0.3)
    ap.add_argument('--phase', default='offset', choices=('offset', 'true'))
    ap.add_argument('--n_batches', type=int, default=16); ap.add_argument('--batch', type=int, default=8); ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--n_boot', type=int, default=300)
    ap.add_argument('--seed', type=int, default=777001)
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); lg = lambda s: print(f'[{time.time() - t0:6.0f}s] {s}', flush=True)
    from simcode.v1net.sim4pi import Sim4Pi6
    cfg = json.load(open(a.v5_config)); f = cfg['fourpi']; a.z_period_um = f['z_period_um']
    L = scene_live(a); lf = a.out/'scenes_live.json'; lf.write_text(json.dumps(L, indent=1))
    S = Sim4Pi6(str(lf), a.seed, a.batch, size=a.size)
    fronts = {'v5': V5Front(cfg), 'new': JointFront(a, json.loads(Path(a.live).read_text()))}
    lg(f"fronts: v5 ({f['emitter']}, delta {f['delta_deg']}, coh {f['coh']}), new {fronts['new'].info}")
    P = 15; h = P//2
    raw = {k: [] for k in fronts}; scenes = []; labs = []; same_ph = []
    for bi, sc in enumerate(S.scenes(a.n_batches, seed=a.seed)):
        lab = S.labels(sc)
        labs.append(lab); scenes.append(sc)
        for name, Fr in fronts.items():
            R = Fr.readouts(S, sc) if name == 'v5' else Fr.readouts(S, sc, f)
            if R is not None and len(R['b']):
                R['m'], R['psi'], R['k'] = true_pattern(sc, R['b'], R['cx'], R['cy'])
                R['Phi_true'] = true_phase(S.sim, sc, R['b'], R['cx'].float() + R['oo']['dxy'][:, 0], R['cy'].float() + R['oo']['dxy'][:, 1])
            raw[name].append(R)
        ph = same_detection_photons(fronts['new'].J, S, sc, raw['v5'][-1])
        if ph is not None: same_ph.append([v.cpu() for v in ph])
        if (bi + 1) % 4 == 0: lg(f'{bi + 1}/{a.n_batches} batches read out')
    F = {}
    for name, Fr in fronts.items():
        sv = Fr.sv
        kk = [R['k'] for R in raw[name] if R is not None and len(R['b'])]
        k2 = torch.cat(kk).mean(0) if kk else torch.zeros(2, 2, device=dev)
        sv.k2 = tuple(tuple(float(v) for v in k2[i]) for i in range(2))
        off = phase_offset(sv, raw[name], scenes, f) if a.phase == 'offset' else 0.0
        lg(f'{name}: 4Pi phase offset {math.degrees(off):.1f} deg, k2 {sv.k2}')
        locs = {k: [] for k in ('b', 'x', 'y', 'z', 'sz', 'good', 'N', 'Y0')}
        for bi, R in enumerate(raw[name]):
            if R is None or not len(R['b']): continue
            r = stage_d(sv, R['oo'], R['Phi_true'] + off, R['doff'], R['m'], R['psi'], f)
            for k, v in (('b', R['b'] + bi*a.batch), ('x', R['cx'].float() + r['th'][:, 0]), ('y', R['cy'].float() + r['th'][:, 1]),
                         ('z', r['th'][:, 2]), ('sz', r['sig'][:, 2]), ('good', r['good']), ('N', r['N']), ('Y0', R['oo']['Y'][..., 0].sum((1, 2)))):
                locs[k].append(v.detach().cpu().numpy())
        L_ = {k: np.concatenate(v) if v else np.zeros(0) for k, v in locs.items()}
        L_['good'] = L_['good'].astype(bool)
        F[name] = dict(loc=L_)
        lg(f'{name}: {len(L_["b"])} localizations, {int(L_["good"].sum())} good')
    # labels (common): inside the patch-valid area of both fronts
    g = {k: [] for k in ('b', 'x', 'y', 'z', 'N')}
    for bi, lab in enumerate(labs):
        g['b'].append((lab['fov'] + bi*a.batch).cpu().numpy()); g['x'].append(lab['x'].cpu().numpy()); g['y'].append(lab['y'].cpu().numpy())
        g['z'].append(lab['z'].cpu().numpy()); g['N'].append(lab['N'].cpu().numpy())
    g = {k: np.concatenate(v) for k, v in g.items()}
    rx, ry = np.round(g['x']), np.round(g['y'])
    g['inside'] = (rx >= h + 1) & (rx < a.size - h - 1) & (ry >= h + 1) & (ry < a.size - h - 1)
    from scipy.spatial import cKDTree
    tr = cKDTree(np.c_[g['x'], g['y'], g['b']*1e4]); d, _ = tr.query(np.c_[g['x'], g['y'], g['b']*1e4], k=2)
    g['nn'] = d[:, 1]
    nwin = a.n_batches*a.batch
    gin = {k: v[g['inside']] for k, v in g.items()}
    inside_idx = np.nonzero(g['inside'])[0]
    for name, D in F.items():
        L_ = D['loc']; good = np.nonzero(L_['good'])[0]
        li, gi = match(gin, L_['b'][good], L_['x'][good], L_['y'][good], nwin)
        L_['mi'] = good[li]; L_['gi'] = inside_idx[gi]
        D['gt'] = g
    res = evaluate(F, None, a)
    res['config'] = dict(vars(a), out=str(a.out), z_period_um=a.z_period_um, new_front=fronts['new'].info,
                         v5_front=dict(emitter=f['emitter'], detector=f['detector'], delta_deg=f['delta_deg'], coh=f['coh']),
                         note='untrained networks: a smoke test only' if not a.jsolve else '')
    if same_ph:     # photon scale on the same detections (v5 candidates, v10 prior positions)
        Yj = torch.cat([u[0] for u in same_ph]); Yv = torch.cat([u[1] for u in same_ph])
        sj, sv_ = Yj.sum((1, 2)), Yv.sum((1, 2)); ok = (sj > 0) & (sv_ > 300)
        tc = Yj[ok].sum(0)/Yv[ok].sum(0).clamp(min=1e-9)          # ratio of sums (no regression dilution by the read-out noise)
        res['photon_scale_same_detections'] = dict(n=int(ok.sum()), median_ratio_joint_over_v10=float((sj[ok]/sv_[ok]).median()),
                                                    ratio_of_sums=float(sj[ok].sum()/sv_[ok].sum()),
                                                    ratio_of_sums_per_frame_channel=tc.numpy().round(4).tolist())
        lg(f"photon scale on the same detections: {res['photon_scale_same_detections']}")
    (a.out/'paired_sim.json').write_text(json.dumps(res, indent=1, default=float))
    for name in ('v5', 'new'):
        r = res[name]['all']
        lg(f"{name}: recall {r['recall']:.3f}, good {res[name]['n_loc_good']}, fp {r['fp']}, z sd {r['z_sd_nm']:.2f} nm, x sd {r['x_sd_nm']:.2f} nm, "
           f"hops {r['hop_pct']:.2f} %, z-score sd {r['zscore_sd']:.2f}")
    if 'paired' in res:
        for gt in res['paired']['gates']: lg(f"gate {gt['gate']}: {'PASS' if gt['passed'] else 'FAIL'} ({gt['value']})")
        lg(f"photon scale {res['paired']['photon_scale']}")
    lg(f"-> {a.out/'paired_sim.json'}")


if __name__ == '__main__':
    main()
