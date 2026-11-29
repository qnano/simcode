"""The pattern solve of stored pass-1 rows (stage pass1_solve of processing/run_uncalibrated.py): the network's per-frame intensities
with covariance, background and pattern-free position prior of every 'out' row -> the explicit intensity-domain pattern solve
(solve/solve_fast.solve_emitters_fast: fringe starts, non-kinetic / kinetic models, posterior sd) with the run's pattern
(pattern_est.pt, incl. the per-orientation intensity map) and the model's solve calibration + the run's brightness noise c, and the
network's own result (locs_p1_net: position, sd, z from its 3D prior). Results stay on the GPU until the end of the chunk."""
import json, time
import numpy as np, torch
from simcode.processing.common import pattern_frames

T = 6


def _np(r):
    """Queue the columns on their producing stream, then wait once before exposing the host arrays."""
    cpu = {k: (v.float() if v.is_floating_point() else v).to('cpu', non_blocking=True) for k, v in r.items()}
    for dev in {v.device for v in r.values() if v.is_cuda}:
        torch.cuda.current_stream(dev).synchronize()
    return {k: v.numpy() for k, v in cpu.items()}


def z_inputs(R, idx, tt):
    """the head's z outputs of stored pass-1 rows (columns z, sz, bzx, bzy) -> z, lsz, bz of the solve input"""
    return dict(z=tt(R['z'][idx]), lsz=torch.log(tt(R['sz'][idx])), bz=torch.stack([tt(R['bzx'][idx]), tt(R['bzy'][idx])], 1))


def run_chunk_pattern_solve(R, info, pattern, solve_cal, dev='cuda', solve_batch=16384, timing=None, compile='auto'):
    """pattern solve (solve_fast.solve_emitters_fast) of the stored pass-1 head outputs of the `out` rows, results kept on the GPU until the
    end of the chunk"""
    from simcode.solve import solve_fast as MF
    timing = timing if timing is not None else {}
    t_ = time.time()
    cal = json.load(open(solve_cal)) if isinstance(solve_cal, str) else dict(solve_cal)
    keep = R['out'].astype(bool)
    X0, Y0 = info['X0'], info['Y0']
    ws = R['wstart'][keep]
    idx_all = np.flatnonzero(keep)
    n = len(idx_all)
    def tt(a):
        return torch.from_numpy(np.asarray(a)).to(dev, dtype=torch.float32, non_blocking=True)
    uw, inv = np.unique(ws, return_inverse=True)
    PW = pattern_frames(pattern, (uw[:, None] + np.arange(T)[None]).reshape(-1), X0, Y0, dev).reshape(len(uw), T, 5)
    G = {k: tt(R[k][idx_all]) for k in ('I', 'L', 'C', 'x', 'y', 'sx', 'sy', 'x_det', 'y_det')}
    from simcode.solve import z_conditioning as ZC
    G.update(z_inputs(R, idx_all, tt))
    if 'cov_xyz' in R:
        G['cov_xyz'] = tt(R['cov_xyz'][idx_all])
    binv = torch.tensor(inv, device=dev)
    from simcode.solve.pattern import relmap_factors
    RG = relmap_factors(pattern.get('relmap'), G['x'], G['y'])      # the pattern's per-orientation intensity map (2026-11-19; None: none)
    acc = {k: [] for k in ('r', 's_cal', 'kin', 'p', 'q', 'dnll', 'r_map', 'z_hy0', 'sz_cal', 'cov_xz', 'cov_yz', 'z_prior')}
    if 'cov_xyz' in G:
        acc['cov_xy'] = []
    for c0 in range(0, n, solve_batch):
        sl = slice(c0, c0 + solve_batch)
        o = dict(I=G['I'][sl], L=G['L'][sl], C=G['C'][sl], x=G['x'][sl] - X0, y=G['y'][sl] - Y0, lsxy=torch.log(torch.stack([G['sx'][sl], G['sy'][sl]], 1)),
                 x_det=G['x_det'][sl] - X0, y_det=G['y_det'][sl] - Y0, z=G['z'][sl], lsz=G['lsz'][sl], bz=G['bz'][sl])
        if 'cov_xyz' in G:
            o['cov_xyz'] = G['cov_xyz'][sl]
        if RG is not None: o['relg'] = RG[sl]
        so = MF.solve_emitters_fast(o, PW, binv[sl], cal, compile=compile)
        so.update(ZC.z_columns(o, so))
        if 'dnll' not in so: so['dnll'] = torch.full_like(so['q'], float('nan'))
        for k in acc: acc[k].append(so.get(k, so['r']))
    # the pass-1 emitter network's own result (table locs_p1_net): position with the calibration's prior_off removed (the solve's
    # prior centre), its sd, z = the network's 3D prior at that position (z_given_xy at r = r0: z prior, sd incl. b^2 s^2)
    r0 = torch.stack([G['x'], G['y']], 1) - torch.tensor(cal['prior_off'], device=dev, dtype=torch.float32)[None]
    sp = torch.stack([G['sx'], G['sy']], 1)
    zn, szn, cvn = ZC.z_given_xy(dict(z=G['z'], lsz=G['lsz'], bz=G['bz']), r0, r0, sp)
    if 'cov_xyz' in G:
        szn = G['cov_xyz'][:, 2, 2].sqrt()
        cvn[:, 1:] = G['cov_xyz'][:, 2, :2]
    net = dict(x_net=r0[:, 0], y_net=r0[:, 1], sx_net=sp[:, 0], sy_net=sp[:, 1], z_net=zn, sz_net=szn,
               cov_xz_net=cvn[:, 1], cov_yz_net=cvn[:, 2])
    if 'cov_xyz' in G:
        net['cov_xy_net'] = G['cov_xyz'][:, 0, 1]
    solved = {k: torch.cat(v).float() if v else torch.empty((0, 2) if k in ('r', 's_cal', 'r_map') else (0,), device=dev)
              for k, v in acc.items()}
    A = _np(dict(solved, **net))
    out = {}
    out['x_hy0'] = A['r'][:, 0] + X0; out['y_hy0'] = A['r'][:, 1] + Y0
    out['sig_hy0'] = A['s_cal'].mean(1) if n else np.zeros(0, np.float32)
    out['kin_hy'] = A['kin'].astype(np.float32)
    out['fringe_hy'] = np.full(n, np.nan, np.float32)
    out['pf_hy'] = A['p'].astype(np.float32)
    out['chi2_hy'] = A['q'].astype(np.float32)
    out['B_hy'] = np.full(n, np.nan, np.float32); out['Klin_hy'] = np.full(n, np.nan, np.float32)
    out['sx_cal'] = A['s_cal'][:, 0]; out['sy_cal'] = A['s_cal'][:, 1]
    out['q_dof'] = A['q'].astype(np.float32)
    out['phot'] = R['phot'][idx_all].astype(np.float32)
    out['x_prior'] = R['x'][idx_all].astype(np.float32); out['y_prior'] = R['y'][idx_all].astype(np.float32)
    out['dnll'] = A['dnll'].astype(np.float32)
    out['x_map'] = A['r_map'][:, 0] + X0; out['y_map'] = A['r_map'][:, 1] + Y0
    for k in ('z_hy0', 'sz_cal', 'cov_xz', 'cov_yz', 'z_prior'): out[k] = A[k]
    if 'cov_xy' in A:
        out['cov_xy'] = A['cov_xy']
    out.update({k: A[k] for k in net})
    out = {k: np.asarray(v, np.float32) for k, v in out.items()}
    if str(dev).startswith('cuda'):
        torch.cuda.synchronize()
    timing['solve'] = timing.get('solve', 0) + time.time() - t_
    out.update(wstart=ws, frame=R['frame'][keep], p=R['p'][keep], I_net=R['I'][keep])
    return out
