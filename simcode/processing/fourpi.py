"""4Pi-SIMCODE processing of the files of a 4Pi acquisition (the process stage of the fourpi / fourpi_plain set-ups,
simcode/setups/fourpi.py): the learned-window emitter network (v10 ...), one read per file, all candidate patches in host
memory. Network intensities -> explicit solve; no pixel fit. Windows of T frames (fourpi.window: 4Pi-SIMFLUX 6 = 2
angles x 3 steps; plain 4Pi 1); fourpi.pattern = false (plain 4Pi): no SIM pattern (stage B skipped, pattern factor 1).

Per file (process_file):
  A. read (prefetched in a background thread) -> camera offset / gain -> 4Pi detector candidates on the registered
     4-channel sum (T planes per window; the file's registration map) -> unwarped P x P channel patches (host RAM,
     float16; never written to disk) -> emitter network: prior, intensities
  B. SIM pattern of the file from the per-frame photon read-outs at the prior positions (slot DFT; patterns only)
  C. 4Pi phase field: per-candidate phase (z held by the prior) on bright isolated candidates -> tile map + time blocks
  D. per chunk from RAM: network (intensities Y, windows W', covariance) -> explicit solve with the window model and a
     residual background per channel: on-through vs kinetics (T > 1; kept if chi2 drops by > dnll; no free fallback)

fourpi.front (2026-11-27): 'v10' (default; the above) | 'joint' (DESIGN_4PI_v2: SIMCODE detection network on the registered sum ->
offset-aware merge -> 4Pi joint intensity solve (simcode/v1net/joint_fourpi.py, K read-outs per frame and channel with per-frame effective
windows) -> the same stages B - D; keys fourpi.joint_solve, detection_network, sigma_scale, p_nb, joint_batch; process_file_joint).

Files are the units of the shared work driver (simcode/io/work.py): finished files are skipped, outputs are written
atomically, the disk is checked before a file starts, and with --claim 1 several workers (one per GPU, python -m
simcode.io.launch) share the files.

  python -m simcode.processing.fourpi <config_resolved.json | acquisition config --work <dir> --data <dir>> [--files 5 6] [--nframes 3600]
         [--claim 1] [--redo 1] [--out DIR] [--set fourpi.coh=1.56 ...]
Output: <out>/process/locs_<file>.npz (<out> of the config, or --out), a record locs_<file>.json per file and the merged
locs_summary.json. Normally started by the pipeline: python -m simcode.pipeline simcode/pipeline/configs/fourpi.py --only fourpi_MT
"""
import argparse, json, os, time
from types import SimpleNamespace
import numpy as np, torch
from simcode.channels.front import nn_dist
from simcode.processing import fourpi_pattern_phase as PP
from simcode.solve.fourpi import FourPiSolve, kin_starts, best_of
from simcode.io.movie import Prefetch
from simcode.io.work import Units, atomic_json

dev = 'cuda'


def settings(c):
    """the processing settings of a resolved config: its 'fourpi' section + the acquisition name (log prefix)"""
    return SimpleNamespace(**c['fourpi'], cell=c['name'])


def setup_of(c):
    from simcode.setups import get
    return get(c['setup'])


def context(c):
    """networks and solver of an acquisition (the same for every file)"""
    if c['fourpi'].get('front', 'v10') == 'joint':
        return context_joint(c)
    from simcode.emitter.fourpi import load as load_emitter
    from simcode.detector.model import load as dload
    from simcode.detector.select import select_points as dselect
    f = c['fourpi']
    net, ck = load_emitter(f['emitter'])
    net.use_cs = f['learned_cs']
    if f.get('lut_psf'):          # the network's PSF table from another PSF json (fourpi.lut_psf)
        from simcode.psf import fourpi_spline
        zr = tuple(ck['args']['zlut']) if ck['args'].get('zlut') else (-0.6, 0.6)
        net.lut = fourpi_spline(json.load(open(f['lut_psf']))['psf'], 15, z_range=zr, device=dev)
    det, _ = dload(f['detector'])
    if net.T != f['window'] or det.T != f['window']:
        raise ValueError(f"{c['name']}: networks for {net.T} / {det.T} frames, config fourpi.window = {f['window']}")
    pat0 = json.load(open(f['pattern_ref'])) if f['pattern'] else None
    sv = FourPiSolve(net.lut, net.wins, **setup_of(c).solve_kw(c, net)); sv.tab_lim = None; sv.coh_scale = f['coh']
    return dict(net=net, det=det, dselect=dselect, pat0=pat0, sv=sv, px_nm=c['optics']['pixel_um'] * 1000)


def process_file(rd, fr, ctx, a, fi, nfr):
    """one file: rd = channel reader (read(f0, f1) -> [n, 4, H, W] ADU), fr = its ChannelFront (camera, registration),
    nfr frames -> (table dict, phase-field arrays dict(M, d), summary dict)"""
    if ctx.get('front') == 'joint':
        return process_file_joint(rd, fr, ctx, a, fi, nfr)
    net, det, dselect, pat0, sv = (ctx[k] for k in ('net', 'det', 'dselect', 'pat0', 'sv'))
    P, XLIM, H, W = fr.P, fr.xlim, fr.H, fr.W
    T = a.window
    h = P // 2
    plan = [(a0, min(a0 + a.chunk, nfr)) for a0 in range(0, nfr, a.chunk)]
    pf = Prefetch(rd, plan)
    acc = {k: [] for k in ('w', 'cx', 'cy', 'doff', 'img', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn')}
    orientation_keys = ()
    if getattr(net, "orientation", None) is not None:
        orientation_keys = ("g", "theta", "phi", "orientation_cov", "orientation_moments", "orientation_moment_cov")
        acc.update({k: [] for k in orientation_keys})
    t0 = time.time()
    # ---- A: read, detect, patches, network (prior + photon read-outs)
    for a0, a1 in plan:
        raw = pf.read(a0, a1)
        with torch.no_grad():
            E = fr.to_e(raw); nW = E.shape[0] // T
            if nW == 0: continue
            Rs = fr.registered_sum(E[:nW * T])
            Rf = Rs.reshape(nW, T, H, W); ccs = []
            for b0 in range(0, nW, a.det_batch):             # detector in batches of det_batch windows (memory)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    dout = det(Rf[b0:b0 + a.det_batch])
                c1 = dselect({k: v.float() for k, v in dout.items()}, k=2048, p_min=a.p_min)
                c1['b'] = c1['b'] + b0; ccs.append(c1)
            cc = {k: torch.cat([c1[k] for c1 in ccs]) for k in ('b', 'iy', 'ix', 'logit')}
            okc = torch.isfinite(cc['logit']) & (cc['ix'] >= XLIM[0]) & (cc['ix'] < XLIM[1]) & (cc['iy'] >= h + 1) & (cc['iy'] < H - h - 1)
            w, cy, cx, pd = cc['b'][okc], cc['iy'][okc], cc['ix'][okc], torch.sigmoid(cc['logit'][okc])
            if len(w) == 0: continue
            dd = nn_dist(w, cx, cy)
            img, doff, ok = fr.patches(E, w, cy, cx, window=T)
            sel = torch.nonzero(ok)[:, 0]
            img = img[sel]; doff = doff[sel]
            if not len(sel): continue
            outs = [net(img[i:i + a.batch], doff[i:i + a.batch], learned=a.learned) for i in range(0, len(sel), a.batch)]
            o = {k: torch.cat([u[k] for u in outs]) for k in ('Y', 'dxy', 'z', 'ls')}
            if orientation_keys:
                from simcode.emitter.orientation import table_fields
                decoded = [table_fields(u) for u in outs]
                o.update({k: torch.cat([u[k] for u in decoded]) for k in orientation_keys})
            kp = o['Y'][..., 0].sum((1, 2)) >= a.min_photons
            o = {k: v[kp] for k, v in o.items()}; img = img[kp]; doff = doff[kp]; sel = sel[kp]
        for k in orientation_keys:
            acc[k].append(o[k].cpu().numpy())
        for k, v in (('w', w[sel] + a0 // T), ('cx', cx[sel]), ('cy', cy[sel]), ('doff', doff), ('img', img.half()), ('dxy', o['dxy']), ('z', o['z']),
                     ('ls', o['ls']), ('I', o['Y'][..., 0].sum(2)), ('pdet', pd[sel]), ('nn', dd[sel])):
            acc[k].append(v.cpu().numpy())
    pf.close()
    R = {k: np.concatenate(v) for k, v in acc.items()}; del acc
    n = len(R['w']); cx, cy = R['cx'].astype(np.float64), R['cy'].astype(np.float64)
    tA = time.time() - t0
    print(f'{a.cell} {fi}: {n} candidates ({n / (nfr // T):.1f} per window), patches {R["img"].nbytes / 1e9:.2f} GB in RAM, read + network {tA:.0f}s', flush=True)
    tdoff_ = torch.tensor(R['doff'], device=dev)

    def chunk_out(j, at=None):
        with torch.no_grad():
            o = net(torch.tensor(R['img'][j].astype(np.float32), device=dev), tdoff_[j], learned=a.learned, at=at)
        return dict(Y=o['Y'], Lb=o['Lb'], dxy=o['dxy'], z=o['z'], ls=o['ls'], W=o['W'], Wsum=o['Wsum'],
                    sb=torch.full((len(j), 4), a.sb, device=dev)), o
    return solve_file(R, chunk_out, net.K, ctx, a, fi, nfr, t0, tA, orientation_keys, (H, W))


def solve_file(R, chunk_out, K, ctx, a, fi, nfr, t0, tA, orientation_keys=(), HW=None):
    """stages B - D (+ E) of a file from the candidate arrays R of stage A; chunk_out(j, at=None) -> (solve inputs, read-out dict)
    of candidates j (the emitter network, or the stored joint intensity solve); K read-outs per (frame, channel)"""
    sv, pat0 = ctx['sv'], ctx['pat0']
    T = a.window; H, W = HW
    n = len(R['w']); cx, cy = R['cx'].astype(np.float64), R['cy'].astype(np.float64)
    I = R['I']; mI = I.mean(1); Tsum = I.sum(1)
    Xp = np.stack([cx + R['dxy'][:, 0], cy + R['dxy'][:, 1]], 1)
    # ---- B: pattern
    if a.pattern:
        selp = (mI * 6 > 1500) & (R['nn'] > 6) & (I.min(1) > 0.25 * mI)
        pdm = getattr(a, 'pattern_depth', 'median')
        patf = PP.repattern_xy(I, Xp, pat0, selp, depth=pdm, w=R['w'] if pdm == 'cross' else None)
        psi, m, _ = PP.pattern_psi(patf, cx, cy, dev)
        sv.k2 = tuple(tuple(patf[f'angle{i}']['k']) for i in range(2))
    else:   # plain 4Pi: pattern factor 1 (the solve ignores m, psi)
        psi = m = torch.zeros(n, T, device=dev); patf = None
    tdoff = torch.tensor(R['doff'], device=dev)

    def _resolve_at(j, z0):
        """on-through solve of rows j started at z0 only (the 4Pi period of z0)"""
        oo, o = chunk_out(j); jt = torch.tensor(j, device=dev)
        r = sv.solve(dict(oo, z0=torch.tensor(z0, device=dev, dtype=torch.float32)), Phi0[jt], tdoff[jt], m[jt], psi[jt], mode='on',
                     iters=a.iters, zstarts=(0.0,))
        return {k: v.cpu().numpy() for k, v in r.items()}, o['bgc'].cpu().numpy()


    # ---- C: phase field from bright isolated candidates
    cand = np.nonzero((Tsum > 800) & (R['nn'] > 4))[0]
    if len(cand) > a.nphi: cand = np.sort(np.random.default_rng(0).choice(cand, a.nphi, replace=False))
    phi = np.zeros(len(cand)); sphi = np.zeros(len(cand))
    for i in range(0, len(cand), a.batch):
        j = cand[i:i + a.batch]; oo, _ = chunk_out(j); jt = torch.tensor(j, device=dev)
        rp = sv.solve(oo, torch.zeros(len(j), device=dev), tdoff[jt], m[jt], psi[jt], mode='free', fit_phi=True, iters=a.iters, Lam=a.z_period_um)
        phi[i:i + len(j)] = rp['th'][:, -5].cpu().numpy(); sphi[i:i + len(j)] = rp['sig'][:, -5].cpu().numpy()
    gphi = sphi < 0.8
    f, diag = PP.phase_field(Xp[cand, 0], Xp[cand, 1], R['w'][cand], phi, gphi / np.maximum(sphi, 0.05) ** 2, tile=a.tile, tblk=a.tblk, H=H, Wd=W)
    Phi0 = torch.tensor(f(Xp[:, 0], Xp[:, 1], R['w']), device=dev, dtype=torch.float32)
    tC = time.time() - t0 - tA
    pmsg = (f'pattern psi {[np.round(patf[f"angle{i}"]["psi_deg"], 1).tolist() for i in range(2)]} m {patf["angle0"].get("m", patf["angle0"]["m_median"]):.2f}/{patf["angle1"].get("m", patf["angle1"]["m_median"]):.2f}'
            f' R {patf["angle0"]["R"]:.2f}/{patf["angle1"]["R"]:.2f} ({int(selp.sum())} emitters); ') if a.pattern else ''
    print(f'{a.cell} {fi}: {pmsg}phase field R {diag["R"]:.3f} ({int(gphi.sum())} used), {tC:.0f}s', flush=True)
    if a.regions:   # keep only the candidates inside the boxes for the final solve
        bx = [b for b in json.load(open(a.regions))['boxes'] if b.get('save', True)]
        inb = np.zeros(n, bool)
        for b in bx: inb |= (R['cx'] >= b['x0']) & (R['cx'] < b['x1']) & (R['cy'] >= b['y0']) & (R['cy'] < b['y1'])
        ii = np.nonzero(inb)[0]
        R = {k: v[ii] for k, v in R.items()}; n = len(ii); cx, cy = cx[ii], cy[ii]; Xp = Xp[ii]; Tsum = Tsum[ii]; I = I[ii]
        jt_ = torch.tensor(ii, device=dev); psi, m, Phi0, tdoff = psi[jt_], m[jt_], Phi0[jt_], tdoff[jt_]
        print(f'{a.cell} {fi}: {n} candidates inside the {len(bx)} boxes', flush=True)
    # ---- D: final solve
    cols = {k: [] for k in ('th', 'sig', 'chi2', 'kin', 'chi2_on', 'chi2_kin', 'N', 'ton', 'toff', 'bg', 'cs')}
    for i in range(0, n, a.batch):
        j = np.arange(i, min(i + a.batch, n)); oo, o = chunk_out(j); jt = torch.tensor(j, device=dev)
        arg = (Phi0[jt], tdoff[jt], m[jt], psi[jt])
        ron = sv.solve(oo, *arg, mode='on', iters=a.iters, Lam=a.z_period_um, zstarts=tuple(a.zstarts))
        for _ in range(a.refine):   # windows re-placed at the solved position, solved again from there (prior unchanged)
            oo, o = chunk_out(j, at=ron['th'][:, :3])
            rr = sv.solve(dict(oo, z0=ron['th'][:, 2]), *arg, mode='on', iters=a.iters, zstarts=(0.0,))
            ron = best_of(ron, rr) if a.refine_keep_best else rr
        if T > 1:
            o2 = dict(oo, z0=ron['th'][:, 2], xy0=ron['th'][:, :2])     # free / kinetics start at the on-through solution (one z start)
            # kinetics starts from the per-frame photon read-outs (matched-filter read-out summed over channels); no free solve
            k1, k2 = kin_starts({'th': torch.cat([ron['th'][:, :3], oo['Y'][..., 0].sum(2).clamp(min=0) / 0.85], 1)}, m[jt], psi[jt], sv)
            rk = best_of(sv.solve(o2, *arg, mode='kin', kin0=k1, iters=a.iters, zstarts=(0.0,)), sv.solve(o2, *arg, mode='kin', kin0=k2, iters=a.iters, zstarts=(0.0,)))
        else:   # one frame: no kinetics model (the on fraction is part of F)
            nan = torch.full((len(j),), float('nan'), device=dev)
            rk = dict(th=torch.cat([ron['th'][:, :4], nan[:, None], nan[:, None], ron['th'][:, 4:]], 1), sig=ron['sig'], chi2=nan)
        usek = (ron['chi2'] - rk['chi2']) > a.dnll
        pick = lambda A, B: torch.where(usek.reshape(-1, *([1] * (A.dim() - 1))), A, B)
        tw = (torch.minimum(rk['th'][:, 5], torch.tensor(float(T), device=dev)) - torch.maximum(rk['th'][:, 4], torch.tensor(0.0, device=dev))).clamp(min=0)
        for k, v in (('th', pick(rk['th'][:, :3], ron['th'][:, :3])), ('sig', pick(rk['sig'][:, :3], ron['sig'][:, :3])), ('chi2', pick(rk['chi2'], ron['chi2'])),
                     ('kin', usek), ('chi2_on', ron['chi2']), ('chi2_kin', rk['chi2']), ('N', torch.where(usek, rk['th'][:, 3] * tw, ron['th'][:, 3] * T)),
                     ('ton', rk['th'][:, 4]), ('toff', rk['th'][:, 5]), ('bg', o['bgc'] + pick(rk['th'][:, -4:], ron['th'][:, -4:])), ('cs', o['cs'])):
            cols[k].append(v.cpu().numpy())
        if (i // a.batch) % 10 == 0:
            print(f'{a.cell} {fi}: solved {i + len(j)}/{n}, {time.time() - t0:.0f}s', flush=True)
    C = {k: np.concatenate(v) for k, v in cols.items()}
    C['wrap'] = np.zeros(n, np.int8)
    if a.unwrap_r_px > 0:   # ---- E: 4Pi period from the structure (continuous samples, e.g. the nuclear envelope)
        C['wrap'] = unwrap(C, cx, cy, R['z'], Tsum, a, lambda j, z0: _resolve_at(j, z0), T)
    nY = T * 4 * K; dof = np.where(C['kin'], nY - 10.0, nY - 8.0); good = C['chi2'] / dof < a.chi2_max
    ss = a.sig_scale
    out = dict(x=cx + C['th'][:, 0], y=cy + C['th'][:, 1], z=C['th'][:, 2], sx=C['sig'][:, 0] * ss[0], sy=C['sig'][:, 1] * ss[1], sz=C['sig'][:, 2] * ss[2], N=C['N'],
               on=np.ones(n, bool), kin=C['kin'], ton=C['ton'], toff=C['toff'], chi2=C['chi2'], dof=dof, good=good, chi2_on=C['chi2_on'], chi2_free=C['chi2_kin'],
               Phi0=Phi0.cpu().numpy(), zprior=R['z'], szprior=np.exp(R['ls'][:, 2]), xprior=Xp[:, 0], yprior=Xp[:, 1], cx=R['cx'], cy=R['cy'],
               w=R['w'], frame=R['w'] * T, nn=R['nn'], Tsum=Tsum, pdet=R['pdet'], bg=C['bg'], cs=C['cs'], file_index=fi)
    out.update({k: R[k] for k in orientation_keys})
    if a.unwrap_r_px > 0: out['wrap'] = C['wrap']; out['zref'] = C['zref']
    g2 = good & (Tsum > 2000) & (Tsum < 4000)
    px = ctx['px_nm']
    summ = dict(n=n, per_window=n / (nfr // T), good_frac=float(good.mean()), kin_frac=float(C['kin'].mean()), field_R=diag['R'],
                chi2_dof_median=float(np.median(C['chi2'] / dof)), pattern={k: patf[k] for k in ('angle0', 'angle1')} if a.pattern else None,
                sig_med_nm_2_4k=[float(np.median(out['sx'][g2]) * px), float(np.median(out['sy'][g2]) * px), float(np.median(out['sz'][g2]) * 1000)],
                coh=a.coh, t_read_network=tA, t_field=tC, t_total=time.time() - t0)
    return out, dict(M=diag['M'], d=diag['d']), summ


# ---------------------------------------------------------------------------------------------------- front 'joint' (2026-11-27)
def context_joint(c):
    """fourpi.front 'joint' (DESIGN_4PI_v2): the SIMCODE detection network (fourpi.detection_network, default the joint solve's base) +
    the 4Pi joint intensity solve (fourpi.joint_solve: jsolve4pi.pt) + the z-only sigma calibration (fourpi.sigma_scale, default the
    joint solve's); FourPiSolve on the solve's K read-outs with their per-frame effective windows"""
    from simcode.v1net.train_jsolve4pi import load_jsolve4pi
    from simcode.v1net.train_pint import load_base
    from simcode.v1net.sigma_scale import load as load_scale
    f = c['fourpi']
    if not f.get('joint_solve'): raise ValueError(f"{c['name']}: fourpi.front 'joint' needs fourpi.joint_solve (jsolve4pi.pt)")
    if c['setup'] != 'fourpi': raise ValueError(f"{c['name']}: fourpi.front 'joint' is implemented for 4Pi-SIMFLUX (setup fourpi)")
    if f.get('refine'): raise ValueError(f"{c['name']}: fourpi.refine is not supported with fourpi.front 'joint'")
    A, J, M = load_jsolve4pi(f['joint_solve'], dev)
    if f.get('detection_network'):
        A, _ = load_base(f['detection_network'], dev)
    cal = f.get('sigma_scale') or M.get('sigma_scale')
    if A.window not in (f['window'], 4 * f['window']):
        raise ValueError(f"{c['name']}: detection network for {A.window} planes, fourpi.window = {f['window']}")
    pat0 = json.load(open(f['pattern_ref'])) if f['pattern'] else None
    sv = FourPiSolve(J.lut, (('inc', 0.0),) * J.K, **setup_of(c).solve_kw(c, None)); sv.tab_lim = None; sv.coh_scale = f['coh']
    sv.luts_angle = J.luts_angle
    use = M.get('psf_use') or {}
    for k in ('delta_deg', 'coh'):     # the per-angle PSFs are only valid with their fitted 4Pi offset and coherence (notes.use)
        if k in use and abs(float(f.get(k, use[k])) - float(use[k])) > 1e-3:
            print(f"{c['name']}: WARNING fourpi.{k} = {f.get(k)} but the joint solve's PSF prescribes {use[k]} (its notes.use); "
                  f"set fourpi.{k}={use[k]}", flush=True)
    return dict(front='joint', A=A, J=J, meta=M, calib=load_scale(cal) if cal else None, stacked=A.window == 4 * f['window'],
                pat0=pat0, sv=sv, px_nm=c['optics']['pixel_um'] * 1000)


def process_file_joint(rd, fr, ctx, a, fi, nfr):
    """stage A of fourpi.front 'joint': per chunk the registered sum (or the stacked channels) -> detection network -> merge (p >= p_nb,
    z-only calibrated sigmas) -> native centres -> background start -> joint intensity solve on the chunk's native frames; per candidate
    (p >= p_min, inside xlim, patches inside the crops, Y[..., 0] sum >= min_photons) the data / background / weight patches (float16),
    the covariance-head output and the neighbours' geometry are kept in host RAM; stages B - D re-solve from them (solve_core).
    Field-wide solve (the joint solve's model.solve 'field'): a candidate's solve needs its whole window, so stage A keeps the solve
    outputs instead (Y, Lb, the per-frame windows on the patch as float16 with a float32 scale per row, Wsum; ~80 kB per candidate)."""
    from simcode.v1net import patch_int as PI, joint_fourpi as J4
    A, J, calib, stacked = ctx['A'], ctx['J'], ctx['calib'], ctx['stacked']
    P, XLIM, H, W, C = fr.P, fr.xlim, fr.H, fr.W, fr.C
    if P != J.P: raise ValueError(f'fourpi.patch {P} != the joint solve\'s patch {J.P}')
    T = a.window; h = P // 2; Q = P * P
    p_nb = getattr(a, 'p_nb', 0.3); jb = int(getattr(a, 'joint_batch', 4))
    plan = [(a0, min(a0 + a.chunk, nfr)) for a0 in range(0, nfr, a.chunk)]
    pf = Prefetch(rd, plan)
    field = getattr(J, 'solve_mode', 'local') == 'field'
    if field:   # field-wide solve: the solve outputs themselves are stored (a candidate's solve needs its whole window)
        keys = ('w', 'cx', 'cy', 'doff', 'Y', 'Lb', 'Wq', 'Wscale', 'Wsum', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc')
    else:
        keys = ('w', 'cx', 'cy', 'doff', 'img', 'bt', 'Wp', 'ah', 'dxy', 'z', 'ls', 'I', 'pdet', 'nn', 'bgc', 'nb_dxy', 'nb_z', 'nb_doff',
                'nb_shift', 'nb_have')
    acc = {k: [] for k in keys}
    grids = fr.native_grids()
    t0 = time.time()
    for a0, a1 in plan:
        raw = pf.read(a0, a1)
        with torch.no_grad():
            E = fr.to_e(raw); nW = E.shape[0] // T
            if nW == 0: continue
            En = E[:nW * T].reshape(nW, T, C, H, W)
            for s0 in range(0, nW, jb):
                Eb = En[s0:s0 + jb]; nb = len(Eb)
                X = Eb.reshape(nb * T, C, H, W)
                Rf = fr.registered_stack(X).reshape(nb, T * C, H, W) if stacked else fr.registered_sum(X).reshape(nb, T, H, W)
                out = A(Rf)
                r = PI.calibrated_rows(out, A, p_nb, calib)
                if not len(r['p']): continue
                b = r['b'].long(); x, y = r['x'].float(), r['y'].float()
                cx = torch.round(x).long().clamp(0, W - 1); cy = torch.round(y).long().clamp(0, H - 1)
                _, ctr, doff = fr.native_centres(cy, cx)
                det = dict(b=b, x=x, y=y, dxy=torch.stack([x - cx.float(), y - cy.float()], 1), z=r['z'].float(), ctr=ctr.long(), doff=doff,
                           p=r['p'].float(), N=r['N'].float(), sx=r['sx'].float(), sy=r['sy'].float(), sz=r['sz'].float())
                b0 = J4.bg_start(A, out, grids[None].expand(nb, -1, -1, -1, -1), Eb, stacked, mode=ctx['meta'].get('bg_start', 'auto'))
                o = J(Eb, b0, det)
                dd = nn_dist(b, cx, cy)
                valid = o['patches']['valid'].reshape(len(b), -1).all(1)
                kp = ((det['p'] >= a.p_min) & (cx >= XLIM[0]) & (cx < XLIM[1]) & (cy >= h + 1) & (cy < H - h - 1) & valid
                      & (o['Y'][..., 0].sum((1, 2)) >= a.min_photons))
                k = torch.nonzero(kp)[:, 0]
                if not len(k): continue
                sig = torch.stack([det['sx'], det['sy'], det['sz']], 1).clamp(min=1e-6)
                common = (('w', b + s0 + a0 // T), ('cx', cx), ('cy', cy), ('doff', doff), ('ah', o['a_head']), ('dxy', det['dxy']), ('z', det['z']),
                          ('ls', sig.log()), ('I', o['Y'][..., 0].sum(2)), ('pdet', det['p']), ('nn', dd), ('bgc', o['bt'].mean((1, 3))))
                if field:
                    Wx = o['W'] if o['W'].dim() == 6 else o['W'][:, None].expand(-1, T, -1, -1, -1, -1)
                    Wsx = o['Wsum'] if o['Wsum'].dim() == 4 else o['Wsum'][:, None].expand(-1, T, -1, -1)
                    wsc = Wx.abs().amax((-1, -2)).clamp(min=1e-30)                                   # per-row scale: float16 windows
                    vals = common + (('Y', o['Y']), ('Lb', o['Lb']), ('Wq', (Wx/wsc[..., None, None]).half()), ('Wscale', wsc), ('Wsum', Wsx))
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
    print(f'{a.cell} {fi}: {n} candidates ({n / max(nfr // T, 1):.1f} per window), patches {mem:.2f} GB in RAM, read + detection network + joint solve {tA:.0f}s', flush=True)

    def chunk_out(j, at=None):
        if at is not None: raise NotImplementedError("fourpi.front 'joint': no re-placed windows (fourpi.refine)")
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
    return solve_file(R, chunk_out, J.K, ctx, a, fi, nfr, t0, tA, (), (H, W))


def unwrap(C, cx, cy, zprior, Tsum, a, resolve, T):
    """4Pi period from the structure: reference z = median z of the nearest (<= 30) bright rows within unwrap_r_px whose z
    agrees with their own astigmatic prior (|z - zprior| < unwrap_tol um); a row whose z is more than half a period
    (z_period_um) from its reference and does not agree with its own prior is solved again started one or more periods over (on-through rows only; the new
    solution is kept). C is updated in place (and C['zref'] = the reference z, NaN without 5 references: the table column
    zref; |z - zref| > half a period marks a localization whose period the structure contradicts); -> the period shift k per row (int8)"""
    from scipy.spatial import cKDTree
    th = C['th']; X = cx + th[:, 0]; Y = cy + th[:, 1]; z = th[:, 2]; L = a.z_period_um
    ref = (np.abs(z - zprior) < a.unwrap_tol) & (Tsum > 1000) & ~C['kin']
    k = np.zeros(len(z), np.int8); C['zref'] = np.full(len(z), np.nan)
    if ref.sum() < 50: return k
    d, q = cKDTree(np.c_[X[ref], Y[ref]]).query(np.c_[X, Y], k=31, distance_upper_bound=a.unwrap_r_px)
    zr = z[ref]; ok = np.isfinite(d) & (d > 1e-6)                                     # not the row itself
    zz = np.where(ok, zr[np.minimum(q, len(zr) - 1)], np.nan)
    cnt = ok.sum(1); zref = np.where(cnt >= 5, np.nanmedian(np.where(cnt[:, None] >= 5, zz, 0.0), 1), np.nan)
    C['zref'] = zref
    kk = np.where(np.isfinite(zref), np.round((zref - z) / L), 0).astype(int)
    kk = np.where(np.abs(kk) <= a.unwrap_kmax, kk, 0)                               # farther: not a period slip, left as is
    redo = np.nonzero((kk != 0) & ~C['kin'] & (np.abs(z - zprior) > a.unwrap_tol))[0]     # rows that agree with their own prior stay
    for i in range(0, len(redo), a.batch):
        j = redo[i:i + a.batch]
        r, bgc = resolve(j, np.clip(z[j] + kk[j] * L, -0.98, 0.98))
        C['th'][j] = r['th'][:, :3]; C['sig'][j] = r['sig'][:, :3]; C['chi2'][j] = r['chi2']; C['chi2_on'][j] = r['chi2']
        C['N'][j] = r['th'][:, 3] * T; C['bg'][j] = bgc + r['th'][:, -4:]
        k[j] = kk[j]
    print(f'{a.cell}: unwrap: {len(redo)} rows ({len(redo) / max(len(z), 1):.3f}) solved again one or more 4Pi periods over', flush=True)
    return k


def output_units(c, out=None, claim=None, redo=None):
    """the file driver of the process stage: <out>/process/locs_<file><tag>.npz"""
    f = c['fourpi']
    return Units(out or os.path.join(c['out'], 'process'), 'locs', pattern='{stage}_{key:03d}{tag}.npz', tag=f['tag'],
                 claim=f['claim'] if claim is None else claim, redo=f['redo'] if redo is None else redo,
                 min_free_gb=f['min_free_gb'], title=f'4pi {c["name"]}')


def merge_summary(U, keys, path):
    """merged summary json = its previous content + the per-file records (so that workers never rewrite each other's entry)"""
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update({str(k): v for k, v in U.records(keys).items()})
    atomic_json(path, old, indent=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('config', help='resolved config json of the pipeline (<out>/config_resolved.json) or an acquisition config')
    p.add_argument('--only', default='', help='acquisition name (a config file with several acquisitions)')
    p.add_argument('--work', default=None, help='an acquisition config file with configs(work, data) (simcode/pipeline/configs/fourpi*.py): the work folder')
    p.add_argument('--data', default=None, help='such a config file: the folder of the raw movies')
    p.add_argument('--files', type=int, nargs='+', default=None, help='file numbers (default: fourpi.files of the config)')
    p.add_argument('--nframes', type=int, default=None)
    p.add_argument('--claim', type=int, default=None); p.add_argument('--redo', type=int, default=None)
    p.add_argument('--out', default=None, help='output directory (default <out>/process)')
    p.add_argument('--set', nargs='*', default=[], help='overrides of the fourpi section: key=value (json values)')
    a = p.parse_args(argv)
    from simcode.util.proctitle import set_title; set_title('4pi-process')
    from simcode.pipeline import acquisition_config as AC
    L = AC.load_all(a.config, {k: v for k, v in (('work', a.work), ('data', a.data)) if v is not None})
    if a.only: L = [c for c in L if c['name'] == a.only]
    if len(L) != 1: raise SystemExit(f'{a.config}: {len(L)} acquisitions; give --only <name>')
    c = L[0]
    for kv in a.set:
        k, v = kv.split('=', 1); c['fourpi'][k] = json.loads(v)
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
        import resource      # cost of the file (2026-11-28, front comparison): peak GPU memory of this file, peak RSS of the process so far
        summ.update(gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, cpu_maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                    front=c['fourpi'].get('front', 'v10'))
        fo = U.save(fi, **out, **fld)
        U.record(fi, summ); merge_summary(U, files, fs)
        print(f'{st.cell} {fi}: good {summ["good_frac"]:.3f}, kinetics {summ["kin_frac"]:.3f}, chi2/dof median {summ["chi2_dof_median"]:.2f}, sigma 2-4k e {np.round(summ["sig_med_nm_2_4k"], 2).tolist()} nm, total {summ["t_total"]:.0f}s -> {fo}', flush=True)
        del out, rd
    if ctx is not None: merge_summary(U, files, fs)


if __name__ == '__main__':
    main()
