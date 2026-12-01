"""Unified 4Pi-SIMCODE processing (4Pi-SIMFLUX and plain 4Pi).

Single unified front-end matching widefield SIMCODE v2:
  1. Detection (simcode.detector.DetectorNet) on registered 4-channel sum or stacked channels -> offset-aware merge + sigma_scale.
  2. Joint intensity solve (simcode.intensity_solve.fourpi.FourPiJointIntensitySolve) -> K read-outs per frame & channel with per-frame effective windows.
  3. SIM pattern estimation (4Pi-SIMFLUX; skipped for plain 4Pi) + spatiotemporal 4Pi phase field Phi_0(x, y, t).
  4. Explicit 4Pi 3D position solve (simcode.position_solve.fourpi.FourPiSolve) + optional structural period unwrapping.

Supports any window length T (fourpi.window: e.g. 6 for 2x3 4Pi-SIMFLUX, 1 for plain 4Pi, or any custom T / pattern_frames).
"""
import argparse
import json
import os
import time
from types import SimpleNamespace
import numpy as np
import torch
from simcode.channels.front import nn_dist
from simcode.processing import fourpi_pattern_phase as PP
from simcode.position_solve.fourpi import FourPiSolve, kin_starts, best_of
from simcode.io.movie import Prefetch
from simcode.io.work import Units, atomic_json

dev = 'cuda'


def settings(c):
    """Processing settings of a resolved config: its 'fourpi' section + acquisition name."""
    return SimpleNamespace(**c['fourpi'], cell=c['name'])


def setup_of(c):
    from simcode.setups import get
    return get(c['setup'])


def context(c):
    """Load DetectorNet + 0-parameter FourPiJointIntensitySolve + z-only sigma_scale + FourPiSolve for a 4Pi acquisition."""
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve, lut_of, psf_use
    from simcode.detector.infer import load_base
    from simcode.detector.sigma_scale import load as load_scale
    f = c['fourpi']
    det_path = f.get('detector') or f.get('detection_network')
    if not det_path:
        raise ValueError(f"{c['name']}: fourpi.detector is required")
    if not f.get('psf'):
        raise ValueError(f"{c['name']}: fourpi.psf is required")
    A, _ = load_base(det_path, dev)
    T = int(f['window'])
    if A.window not in (T, 4 * T):
        raise ValueError(f"{c['name']}: DetectorNet window {A.window} incompatible with fourpi.window={T}")
    J = FourPiJointIntensitySolve(
        T=T, P=int(f['patch']),
        solve=f.get('solve', 'field'),
        residual_sigma=float(f.get('residual_sigma', 1.5)),
        lam_max=float(f.get('lam_max', 20.0)),
        huber_tau=float(f.get('huber_tau', 3.5)),
        vread=float(c['camera']['readnoise_e']) ** 2 + 0.2 ** 2,
    ).to(dev).eval()
    J.lut = lut_of(f['psf'], dev=dev)
    if f.get('psf_angle1'):
        J.luts_angle = [J.lut, lut_of(f['psf_angle1'], dev=dev)]
    cal = f.get('sigma_scale')
    pat0 = json.load(open(f['pattern_ref'])) if f.get('pattern') and f.get('pattern_ref') else None
    sv = FourPiSolve(J.lut, (('inc', 0.0),) * J.K, **setup_of(c).solve_kw(c, None))
    sv.tab_lim = None
    sv.coh_scale = f['coh']
    sv.luts_angle = J.luts_angle
    use = psf_use(f['psf']) or {}
    for k in ('delta_deg', 'coh'):
        if k in use and abs(float(f.get(k, use[k])) - float(use[k])) > 1e-3:
            print(f"{c['name']}: WARNING fourpi.{k} = {f.get(k)} but PSF prescribes {use[k]}", flush=True)
    int_net = None
    if f.get('intensity_net'):
        from simcode.intensity_solve.fourpi_emitter_net import load_fourpi_intensity_net
        int_net, int_meta = load_fourpi_intensity_net(f['intensity_net'], dev=dev)
        print(f"{c['name']}: loaded 4Pi intensity net {int_meta['arch']} from {f['intensity_net']}", flush=True)
    M = dict(bg_start='auto', psf=f['psf'], psf_use=use, intensity_net=f.get('intensity_net'))
    return dict(A=A, J=J, int_net=int_net, meta=M, calib=load_scale(cal) if cal else None, stacked=(A.window == 4 * T),
                pat0=pat0, sv=sv, px_nm=c['optics']['pixel_um'] * 1000)


def process_file(rd, fr, ctx, a, fi, nfr):
    """Run unified DetectorNet + FourPiJointIntensitySolve + pattern/phase + FourPiSolve on one 4Pi file."""
    from simcode.intensity_solve import templates as PI, fourpi as J4
    A, J, calib, stacked = ctx['A'], ctx['J'], ctx['calib'], ctx['stacked']
    P, XLIM, H, W, C = fr.P, fr.xlim, fr.H, fr.W, fr.C
    if P != J.P:
        raise ValueError(f'fourpi.patch {P} != FourPiJointIntensitySolve patch {J.P}')
    T = int(a.window); h = P // 2; Q = P * P
    p_nb = getattr(a, 'p_nb', 0.3); jb = int(getattr(a, 'joint_batch', 4))
    plan = [(a0, min(a0 + a.chunk, nfr)) for a0 in range(0, nfr, a.chunk)]
    pf = Prefetch(rd, plan)
    field = getattr(J, 'solve_mode', 'local') == 'field'
    if field:
        keys = ('w', 'cx', 'cy', 'doff', 'Y', 'Lb', 'Wq', 'Wscale', 'Wsum', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc')
    else:
        keys = ('w', 'cx', 'cy', 'doff', 'img', 'bt', 'Wp', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc',
                'nb_dxy', 'nb_z', 'nb_doff', 'nb_shift', 'nb_have')
    acc = {k: [] for k in keys}
    grids = fr.native_grids()
    t0 = time.time()
    for a0, a1 in plan:
        raw = pf.read(a0, a1)
        with torch.no_grad():
            E = fr.to_e(raw); nW = E.shape[0] // T
            if nW == 0:
                continue
            En = E[:nW * T].reshape(nW, T, C, H, W)
            for s0 in range(0, nW, jb):
                Eb = En[s0:s0 + jb]; nb = len(Eb)
                X = Eb.reshape(nb * T, C, H, W)
                Rf = fr.registered_stack(X).reshape(nb, T * C, H, W) if stacked else fr.registered_sum(X).reshape(nb, T, H, W)
                out = A(Rf)
                r = PI.calibrated_rows(out, A, p_nb, calib)
                if not len(r['p']):
                    continue
                b = r['b'].long(); x, y = r['x'].float(), r['y'].float()
                cx = torch.round(x).long().clamp(0, W - 1); cy = torch.round(y).long().clamp(0, H - 1)
                _, ctr, doff = fr.native_centres(cy, cx)
                det = dict(b=b, x=x, y=y, dxy=torch.stack([x - cx.float(), y - cy.float()], 1), z=r['z'].float(), ctr=ctr.long(), doff=doff,
                           p=r['p'].float(), N=r['N'].float(), sx=r['sx'].float(), sy=r['sy'].float(), sz=r['sz'].float())
                b0 = J4.bg_start(A, out, grids[None].expand(nb, -1, -1, -1, -1), Eb, stacked, mode=ctx['meta'].get('bg_start', 'auto'))
                o = J(Eb, b0, det)
                if ctx.get('int_net') is not None:
                    o = ctx['int_net'].refine_out(o, det)
                dd = nn_dist(b, cx, cy)
                valid = o['patches']['valid'].reshape(len(b), -1).all(1)
                kp = ((det['p'] >= a.p_min) & (cx >= XLIM[0]) & (cx < XLIM[1]) & (cy >= h + 1) & (cy < H - h - 1) & valid
                      & (o['Y'][..., 0].sum((1, 2)) >= a.min_photons))
                k = torch.nonzero(kp)[:, 0]
                if not len(k):
                    continue
                sig = torch.stack([det['sx'], det['sy'], det['sz']], 1).clamp(min=1e-6)
                common = (('w', b + s0 + a0 // T), ('cx', cx), ('cy', cy), ('doff', doff), ('ah', o['a_head']), ('dxy', det['dxy']), ('z', det['z']),
                          ('ls', sig.log()), ('I', o['Y'][..., 0].sum(2)), ('pdet', det['p']), ('nn', dd), ('bgc', o['bt'].mean((1, 3))))
                if field:
                    Wx = o['W'] if o['W'].dim() == 6 else o['W'][:, None].expand(-1, T, -1, -1, -1, -1)
                    Wsx = o['Wsum'] if o['Wsum'].dim() == 4 else o['Wsum'][:, None].expand(-1, T, -1, -1)
                    wsc = Wx.abs().amax((-1, -2)).clamp(min=1e-30)
                    vals = common + (('Y', o['Y']), ('Lb', o['Lb']), ('Wq', (Wx / wsc[..., None, None]).half()), ('Wscale', wsc), ('Wsum', Wsx))
                else:
                    rec = J4.neighbour_record(det, o['nbr'])
                    vals = common + (('img', o['patches']['y'].half()), ('bt', o['bt'].half()), ('Wp', o['Wp'].half()),
                                     *[(kk, rec[kk]) for kk in ('nb_dxy', 'nb_z', 'nb_doff', 'nb_shift', 'nb_have')])
                for kk, v in vals:
                    acc[kk].append(v[k].cpu().numpy())
    pf.close()
    R = {k: np.concatenate(v) if v else np.zeros(0) for k, v in acc.items()}; del acc
    n = len(R['w'])
    tA = time.time() - t0
    mem = sum(R[k].nbytes for k in (('Y', 'Lb', 'Wq', 'Wscale', 'Wsum') if field else ('img', 'bt', 'Wp'))) / 1e9
    print(f'{a.cell} {fi}: {n} candidates ({n / max(nfr // T, 1):.1f} per window), patches {mem:.2f} GB in RAM, read + detector + intensity_solve {tA:.0f}s', flush=True)

    def chunk_out(j):
        g = lambda k: torch.tensor(R[k][j], device=dev)
        m = len(j)
        if field:
            Wx = g('Wq').float() * g('Wscale')[..., None, None]
            o = dict(bgc=g('bgc').float(), cs=torch.exp(g('ah').float()).mean(1))
            return dict(Y=g('Y'), Lb=g('Lb'), dxy=g('dxy').float(), z=g('z').float(), ls=g('ls').float(), W=Wx, Wsum=g('Wsum'),
                        sb=torch.full((m, 4), a.sb, device=dev)), o
        rec = dict(nb_dxy=g('nb_dxy').float(), nb_z=g('nb_z').float(), nb_doff=g('nb_doff').float(), nb_shift=g('nb_shift'), nb_have=g('nb_have'))
        det, nbr = J4.stored_det(J, g('dxy').float(), g('z').float(), g('doff').float(), rec)
        with torch.no_grad():
            o = J.solve_core(det, nbr, g('img').float().reshape(m, T, C, Q), g('bt').float().reshape(m, T, C, Q),
                             g('Wp').float().reshape(m, T, C, Q), a_head=g('ah').float())
        o['bgc'] = g('bgc').float(); o['cs'] = torch.exp(g('ah').float()).mean(1)
        return dict(Y=o['Y'], Lb=o['Lb'], dxy=det['dxy'], z=det['z'], ls=g('ls').float(), W=o['W'], Wsum=o['Wsum'],
                    sb=torch.full((m, 4), a.sb, device=dev)), o

    return solve_file(R, chunk_out, J.K, ctx, a, fi, nfr, t0, tA, (H, W))


def solve_file(R, chunk_out, K, ctx, a, fi, nfr, t0, tA, HW=None):
    """Stages B-E of a 4Pi file: pattern estimation, phase field, explicit 4Pi position solve, optional unwrapping."""
    sv, pat0 = ctx['sv'], ctx['pat0']
    T = int(a.window); H, W = HW
    n = len(R['w']); cx, cy = R['cx'].astype(np.float64), R['cy'].astype(np.float64)
    I = R['I']; mI = I.mean(1); Tsum = I.sum(1)
    Xp = np.stack([cx + R['dxy'][:, 0], cy + R['dxy'][:, 1]], 1)
    if a.pattern:
        selp = (mI * T > 1500) & (R['nn'] > 6) & (I.min(1) > 0.25 * mI)
        pdm = getattr(a, 'pattern_depth', 'median')
        patf = PP.repattern_xy(I, Xp, pat0, selp, depth=pdm, w=R['w'] if pdm == 'cross' else None)
        psi, m, _ = PP.pattern_psi(patf, cx, cy, dev)
        sv.k2 = tuple(tuple(patf[f'angle{i}']['k']) for i in range(len([k for k in patf if k.startswith('angle')])))
    else:
        psi = m = torch.zeros(n, T, device=dev); patf = None
    tdoff = torch.tensor(R['doff'], device=dev)

    def _resolve_at(j, z0):
        oo, o = chunk_out(j); jt = torch.tensor(j, device=dev)
        r = sv.solve(dict(oo, z0=torch.tensor(z0, device=dev, dtype=torch.float32)), Phi0[jt], tdoff[jt], m[jt], psi[jt], mode='on',
                     iters=a.iters, zstarts=(0.0,))
        return {k: v.cpu().numpy() for k, v in r.items()}, o['bgc'].cpu().numpy()

    cand = np.nonzero((Tsum > 800) & (R['nn'] > 4))[0]
    if len(cand) > a.nphi:
        cand = np.sort(np.random.default_rng(0).choice(cand, a.nphi, replace=False))
    phi = np.zeros(len(cand)); sphi = np.zeros(len(cand))
    for i in range(0, len(cand), a.batch):
        j = cand[i:i + a.batch]; oo, _ = chunk_out(j); jt = torch.tensor(j, device=dev)
        rp = sv.solve(oo, torch.zeros(len(j), device=dev), tdoff[jt], m[jt], psi[jt], mode='free', fit_phi=True, iters=a.iters, Lam=a.z_period_um)
        phi[i:i + len(j)] = rp['th'][:, -5].cpu().numpy(); sphi[i:i + len(j)] = rp['sig'][:, -5].cpu().numpy()
    gphi = sphi < 0.8
    f, diag = PP.phase_field(Xp[cand, 0], Xp[cand, 1], R['w'][cand], phi, gphi / np.maximum(sphi, 0.05) ** 2, tile=a.tile, tblk=a.tblk, H=H, Wd=W)
    Phi0 = torch.tensor(f(Xp[:, 0], Xp[:, 1], R['w']), device=dev, dtype=torch.float32)
    tC = time.time() - t0 - tA
    pmsg = (f'pattern psi {[np.round(patf[f"angle{i}"]["psi_deg"], 1).tolist() for i in range(2)]} '
            f'm {patf["angle0"].get("m", patf["angle0"]["m_median"]):.2f}/{patf["angle1"].get("m", patf["angle1"]["m_median"]):.2f} '
            f'R {patf["angle0"]["R"]:.2f}/{patf["angle1"]["R"]:.2f} ({int(selp.sum())} emitters); ') if a.pattern else ''
    print(f'{a.cell} {fi}: {pmsg}phase field R {diag["R"]:.3f} ({int(gphi.sum())} used), {tC:.0f}s', flush=True)
    if a.regions:
        bx = [b for b in json.load(open(a.regions))['boxes'] if b.get('save', True)]
        inb = np.zeros(n, bool)
        for b in bx:
            inb |= (R['cx'] >= b['x0']) & (R['cx'] < b['x1']) & (R['cy'] >= b['y0']) & (R['cy'] < b['y1'])
        ii = np.nonzero(inb)[0]
        R = {k: v[ii] for k, v in R.items()}; n = len(ii); cx, cy = cx[ii], cy[ii]; Xp = Xp[ii]; Tsum = Tsum[ii]; I = I[ii]
        jt_ = torch.tensor(ii, device=dev); psi, m, Phi0, tdoff = psi[jt_], m[jt_], Phi0[jt_], tdoff[jt_]
        print(f'{a.cell} {fi}: {n} candidates inside the {len(bx)} boxes', flush=True)

    cols = {k: [] for k in ('th', 'sig', 'chi2', 'kin', 'chi2_on', 'chi2_kin', 'N', 'ton', 'toff', 'bg', 'cs')}
    for i in range(0, n, a.batch):
        j = np.arange(i, min(i + a.batch, n)); oo, o = chunk_out(j); jt = torch.tensor(j, device=dev)
        arg = (Phi0[jt], tdoff[jt], m[jt], psi[jt])
        ron = sv.solve(oo, *arg, mode='on', iters=a.iters, Lam=a.z_period_um, zstarts=tuple(a.zstarts))
        if T > 1:
            o2 = dict(oo, z0=ron['th'][:, 2], xy0=ron['th'][:, :2])
            k1, k2 = kin_starts({'th': torch.cat([ron['th'][:, :3], oo['Y'][..., 0].sum(2).clamp(min=0) / 0.85], 1)}, m[jt], psi[jt], sv)
            rk = best_of(sv.solve(o2, *arg, mode='kin', kin0=k1, iters=a.iters, zstarts=(0.0,)),
                         sv.solve(o2, *arg, mode='kin', kin0=k2, iters=a.iters, zstarts=(0.0,)))
        else:
            nan = torch.full((len(j),), float('nan'), device=dev)
            rk = dict(th=torch.cat([ron['th'][:, :4], nan[:, None], nan[:, None], ron['th'][:, 4:]], 1), sig=ron['sig'], chi2=nan)
        usek = (ron['chi2'] - rk['chi2']) > a.dnll
        pick = lambda A_, B_: torch.where(usek.reshape(-1, *([1] * (A_.dim() - 1))), A_, B_)
        tw = (torch.minimum(rk['th'][:, 5], torch.tensor(float(T), device=dev)) - torch.maximum(rk['th'][:, 4], torch.tensor(0.0, device=dev))).clamp(min=0)
        for k, v in (('th', pick(rk['th'][:, :3], ron['th'][:, :3])), ('sig', pick(rk['sig'][:, :3], ron['sig'][:, :3])),
                     ('chi2', pick(rk['chi2'], ron['chi2'])), ('kin', usek), ('chi2_on', ron['chi2']), ('chi2_kin', rk['chi2']),
                     ('N', torch.where(usek, rk['th'][:, 3] * tw, ron['th'][:, 3] * T)), ('ton', rk['th'][:, 4]), ('toff', rk['th'][:, 5]),
                     ('bg', o['bgc'] + pick(rk['th'][:, -4:], ron['th'][:, -4:])), ('cs', o['cs'])):
            cols[k].append(v.cpu().numpy())
        if (i // a.batch) % 10 == 0:
            print(f'{a.cell} {fi}: solved {i + len(j)}/{n}, {time.time() - t0:.0f}s', flush=True)
    C = {k: np.concatenate(v) for k, v in cols.items()}
    C['wrap'] = np.zeros(n, np.int8)
    if a.unwrap_r_px > 0:
        C['wrap'] = unwrap(C, cx, cy, R['z'], Tsum, a, lambda j, z0: _resolve_at(j, z0), T)
    nY = T * 4 * K; dof = np.where(C['kin'], nY - 10.0, nY - 8.0); good = C['chi2'] / dof < a.chi2_max
    ss = a.sig_scale
    out = dict(x=cx + C['th'][:, 0], y=cy + C['th'][:, 1], z=C['th'][:, 2], sx=C['sig'][:, 0] * ss[0], sy=C['sig'][:, 1] * ss[1],
               sz=C['sig'][:, 2] * ss[2], N=C['N'], on=np.ones(n, bool), kin=C['kin'], ton=C['ton'], toff=C['toff'], chi2=C['chi2'],
               dof=dof, good=good, chi2_on=C['chi2_on'], chi2_free=C['chi2_kin'], Phi0=Phi0.cpu().numpy(), zprior=R['z'],
               szprior=np.exp(R['ls'][:, 2]), xprior=Xp[:, 0], yprior=Xp[:, 1], cx=R['cx'], cy=R['cy'], w=R['w'], frame=R['w'] * T,
               nn=R['nn'], Tsum=Tsum, pdet=R['pdet'], bg=C['bg'], cs=C['cs'], file_index=fi)
    if a.unwrap_r_px > 0:
        out['wrap'] = C['wrap']; out['zref'] = C['zref']
    g2 = good & (Tsum > 2000) & (Tsum < 4000)
    px = ctx['px_nm']
    summ = dict(n=n, per_window=n / max(nfr // T, 1), good_frac=float(good.mean()), kin_frac=float(C['kin'].mean()), field_R=diag['R'],
                chi2_dof_median=float(np.median(C['chi2'] / dof)), pattern={k: patf[k] for k in ('angle0', 'angle1')} if a.pattern else None,
                sig_med_nm_2_4k=[float(np.median(out['sx'][g2]) * px), float(np.median(out['sy'][g2]) * px), float(np.median(out['sz'][g2]) * 1000)],
                coh=a.coh, t_read_network=tA, t_field=tC, t_total=time.time() - t0)
    return out, dict(M=diag['M'], d=diag['d']), summ


def unwrap(C, cx, cy, zprior, Tsum, a, resolve, T):
    """4Pi period unwrapping from local structure."""
    from scipy.spatial import cKDTree
    th = C['th']; X = cx + th[:, 0]; Y = cy + th[:, 1]; z = th[:, 2]; L = a.z_period_um
    ref = (np.abs(z - zprior) < a.unwrap_tol) & (Tsum > 1000) & ~C['kin']
    k = np.zeros(len(z), np.int8); C['zref'] = np.full(len(z), np.nan)
    if ref.sum() < 50:
        return k
    d, q = cKDTree(np.c_[X[ref], Y[ref]]).query(np.c_[X, Y], k=31, distance_upper_bound=a.unwrap_r_px)
    zr = z[ref]; ok = np.isfinite(d) & (d > 1e-6)
    zz = np.where(ok, zr[np.minimum(q, len(zr) - 1)], np.nan)
    cnt = ok.sum(1); zref = np.where(cnt >= 5, np.nanmedian(np.where(cnt[:, None] >= 5, zz, 0.0), 1), np.nan)
    C['zref'] = zref
    kk = np.where(np.isfinite(zref), np.round((zref - z) / L), 0).astype(int)
    kk = np.where(np.abs(kk) <= a.unwrap_kmax, kk, 0)
    redo = np.nonzero((kk != 0) & ~C['kin'] & (np.abs(z - zprior) > a.unwrap_tol))[0]
    for i in range(0, len(redo), a.batch):
        j = redo[i:i + a.batch]
        r, bgc = resolve(j, np.clip(z[j] + kk[j] * L, -0.98, 0.98))
        C['th'][j] = r['th'][:, :3]; C['sig'][j] = r['sig'][:, :3]; C['chi2'][j] = r['chi2']; C['chi2_on'][j] = r['chi2']
        C['N'][j] = r['th'][:, 3] * T; C['bg'][j] = bgc + r['th'][:, -4:]
        k[j] = kk[j]
    print(f'{a.cell}: unwrap: {len(redo)} rows ({len(redo) / max(len(z), 1):.3f}) solved again one or more 4Pi periods over', flush=True)
    return k


def output_units(c, out=None, claim=None, redo=None):
    f = c['fourpi']
    return Units(out or os.path.join(c['out'], 'process'), 'locs', pattern='{stage}_{key:03d}{tag}.npz', tag=f['tag'],
                 claim=f['claim'] if claim is None else claim, redo=f['redo'] if redo is None else redo,
                 min_free_gb=f['min_free_gb'], title=f'4pi {c["name"]}')


def merge_summary(U, keys, path):
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update({str(k): v for k, v in U.records(keys).items()})
    atomic_json(path, old, indent=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('config', help='resolved config json of the pipeline or an acquisition config')
    p.add_argument('--only', default='', help='acquisition name (for configs with multiple acquisitions)')
    p.add_argument('--work', default=None)
    p.add_argument('--data', default=None)
    p.add_argument('--files', type=int, nargs='+', default=None)
    p.add_argument('--nframes', type=int, default=None)
    p.add_argument('--claim', type=int, default=None); p.add_argument('--redo', type=int, default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--set', nargs='*', default=[], help='overrides of the fourpi section: key=value (json values)')
    a = p.parse_args(argv)
    from simcode.util.proctitle import set_title; set_title('4pi-process')
    from simcode.pipeline import acquisition_config as AC
    sets = dict((kv.split('=', 1)[0], json.loads(kv.split('=', 1)[1])) for kv in a.set)
    L = AC.load_all(a.config, {k: v for k, v in (('work', a.work), ('data', a.data)) if v is not None},
                    overrides={'fourpi': sets} if sets else None)        # --set before validation (required keys can be given)
    if a.only: L = [c for c in L if c['name'] == a.only]
    if len(L) != 1: raise SystemExit(f'{a.config}: {len(L)} acquisitions; give --only <name>')
    c = L[0]
    if a.nframes is not None: c['fourpi']['nframes'] = a.nframes
    S = setup_of(c)
    files = a.files or S.files(c)
    U = output_units(c, a.out, a.claim, a.redo)
    fs = os.path.join(U.out, f'locs{c["fourpi"]["tag"]}_summary.json')
    st = settings(c); ctx = None
    for fi in U.todo(files, order=c['fourpi']['order']):
        if ctx is None: ctx = context(c)
        rd = S.reader(c, S.movie_file(c, fi))
        fr = S.front(c, fi, dev)
        nfr = c['fourpi']['nframes'] or rd.n
        torch.cuda.reset_peak_memory_stats()
        out, fld, summ = process_file(rd, fr, ctx, st, fi, nfr)
        import resource
        summ.update(gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                    cpu_maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        fo = U.save(fi, **out, **fld)
        U.record(fi, summ); merge_summary(U, files, fs)
        print(f'{st.cell} {fi}: good {summ["good_frac"]:.3f}, kinetics {summ["kin_frac"]:.3f}, chi2/dof median {summ["chi2_dof_median"]:.2f}, '
              f'sigma 2-4k e {np.round(summ["sig_med_nm_2_4k"], 2).tolist()} nm, total {summ["t_total"]:.0f}s -> {fo}', flush=True)
        del out, rd
    if ctx is not None:
        merge_summary(U, files, fs)


if __name__ == '__main__':
    main()
