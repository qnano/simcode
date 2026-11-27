"""Local vs field-wide 4Pi joint intensity solve on synthetic 4Pi scenes (DESIGN_4PI_v2 section 3.2c): the solve itself (step-0 weights =
Poisson-weighted solve, no training), the same detections for both variants.

Scenes: 6-frame windows, 4 channels, per-window sub-pixel channel offsets (consistent for all emitters of a window), per-frame photons
Nt ~ U(lo, hi), 4Pi phase uniform, delta (0, -13.9 deg), z ~ U(-0.35, 0.35), flat background bg e/px, Poisson + read noise.
The images are rendered with a LARGER table (--render_px, default 17 = the simulator's render support) than the 15 x 15 solve patch,
so the true PSF has tails beyond the patch (the only place where the field-wide window truncation can matter).
  * pairs: two emitters at separation s (px, continuous) per window, s in --seps;
  * dense: uniform emitters at --dens emitters / um^2 per window (6.93 um crops of 64 px), binned by nearest-neighbour distance.
Detections = the true emitters, positions perturbed by N(0, --pos_err px) laterally and N(0, --z_err um) axially (the detection network's
prior errors; also the neighbours' template positions). FourPiSolve (mode 'free': per-frame photons free, true 4Pi phase, z starts
-0.5 / 0 / 0.5 periods, the perturbed position as prior with sd = the errors) on each variant's read-outs.

Reported per separation / NN bin and variant: FourPiSolve lateral / axial SD (robust: 1.4826 MAD) and bias, fringe-hop rate (|dz| > period/2),
read-out calibration (sd / mean of the whitened residuals Y - W . own under the sandwich), photon read-out SD (sqrt S_00) ratio, and for
the field-wide variant the truncation diagnostics: fraction of each window's L2 energy outside its patch (trunc_l2), L1 mass outside
(explicit full windows, first --n_full windows), and the response of the full window to the emitter's own image outside its patch
(tail error, relative to the read-out SD). Speed / peak memory: a training-like batch (16 x 64 px, forward + backward) and a pipeline-like
window (200 x 360 px, --pipe_det detections, forward without gradients).

  python analysis/fourpi_final/field_vs_local.py --psf <NPC_pol.json> --out <dir> [--n_pairs 400] [--seps 1 1.5 2 3 4 6] [--dens 1 2]
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch

ANG = (0, 0, 0, 1, 1, 1)
DELTA = (0.0, math.radians(-13.9))
LAM = 0.257


def luts(psf, render_px, dev='cuda'):
    from simcode.psf import fourpi_spline
    st = json.load(open(psf))['psf']
    return fourpi_spline(st, 15, device=dev), fourpi_spline(st, render_px, device=dev)


def render(lut, pos_c, Phi, Nt, C=4):
    """own images [n, T, C, P, P] at the per-channel patch-relative positions pos_c [n, C, 3]"""
    from simcode.psf import fourpi_component
    n = len(Phi); P = lut.spline.roisize if hasattr(lut.spline, 'roisize') else None
    out = []
    for c in range(C):
        inc, cr, ci = (fourpi_component(lut, k, c, pos_c[:, c]) for k in range(3))
        fr = []
        for t in range(6):
            ph = (Phi + DELTA[ANG[t]])[:, None, None]
            fr.append(Nt[:, t, None, None]*(inc + torch.cos(ph)*cr - torch.sin(ph)*ci))
        out.append(torch.stack(fr, 1))
    return torch.stack(out, 2)


def make_scene(lut15, lutr, g, nw, H, W, xy_fn, F=(300., 900.), bg=1.0, pos_err=0.1, z_err=0.03, noise=True):
    """xy_fn(nw, g) -> list per window of emitter positions [k, 2] (ch0 px). Returns frames, b0, det, own15 (true own image on the
    detection's 15 x 15 patch), ownfull (painted field of each emitter's full render, per emitter: list of fields), gt"""
    from simcode.v1net.joint_fourpi import paint
    dev = 'cuda'
    pts = xy_fn(nw, g)
    b = torch.cat([torch.full((len(p),), i, dtype=torch.long, device=dev) for i, p in enumerate(pts)])
    xy = torch.cat(pts).to(dev)
    n = len(b)
    u = lambda *s: torch.rand(*s, device=dev, generator=g)
    z = -0.35 + 0.7*u(n); Phi = 2*math.pi*u(n); Nt = F[0] + (F[1] - F[0])*u(n, 6)
    choff = torch.tensor([[0., 0.], [3.3, -2.1], [-4.2, 1.4], [2.6, 3.2]], device=dev)
    woff = 0.5*(u(nw, 4, 2) - 0.5); woff[:, 0] = 0
    chpos = xy[:, None] + choff[None] + woff[b]                                                     # true channel positions [n, C, 2]
    cx = torch.round(xy[:, 0]); cy = torch.round(xy[:, 1])
    mxy = torch.stack([cx, cy], 1)[:, None] + choff[None] + woff[b]                                  # candidate pixel mapped
    ctr = torch.round(mxy).long(); doff = mxy - ctr
    rel = chpos - ctr.float()                                                                        # emitter relative to the patch centre
    pos_c = torch.cat([rel, z[:, None, None].expand(n, 4, 1)], 2)
    own_r = render(lutr, pos_c, Phi, Nt)
    Pr = own_r.shape[-1]; d = (Pr - 15)//2
    own15 = own_r[..., d:d + 15, d:d + 15]
    frames = torch.full((nw, 6, 4, H, W), bg, device=dev) + paint((nw, 6, 4, H, W), b, ctr, own_r, dev)
    if noise:
        frames = torch.poisson(frames, generator=g) + 1.14*torch.randn(frames.shape, device=dev, generator=g)
    ex = pos_err*torch.randn(n, 2, device=dev, generator=g); ez = z_err*torch.randn(n, device=dev, generator=g)
    dxy_t = xy - torch.stack([cx, cy], 1)
    det = dict(b=b, x=xy[:, 0] + ex[:, 0], y=xy[:, 1] + ex[:, 1], dxy=dxy_t + ex, z=z + ez, ctr=ctr, doff=doff, p=torch.ones(n, device=dev),
               N=Nt.sum(1), sx=torch.full((n,), max(pos_err, 0.02), device=dev), sy=torch.full((n,), max(pos_err, 0.02), device=dev),
               sz=torch.full((n,), max(z_err, 0.01), device=dev))
    return frames, torch.full_like(frames, bg), det, own15, own_r, dict(dxy=dxy_t, z=z, Phi=Phi, Nt=Nt, b=b, xy=xy)


def nn_dist(b, xy):
    d = torch.cdist(xy, xy) + 1e9*(b[:, None] != b[None]) + 1e9*torch.eye(len(b), device=xy.device)
    return d.min(1).values


def fourpi(o, det, gt, lut, J, pos_err, z_err):
    from simcode.solve.fourpi import FourPiSolve
    n = len(det['z'])
    sv = FourPiSolve(lut, wins=(('inc', 0),)*J.K, delta=DELTA)
    ls = torch.log(torch.tensor([max(pos_err, 0.02)]*2 + [max(z_err, 0.01)], device='cuda')).expand(n, 3)
    oo = dict(Y=o['Y'], Lb=o['L0'], W=o['W'], Wsum=o['Wsum'], sb=torch.full((n, 4), 0.2, device='cuda'), dxy=det['dxy'], z=det['z'], ls=ls)
    m = torch.zeros(n, 6, device='cuda'); psi = torch.zeros(n, 6, device='cuda')
    out = []
    for i in range(0, n, 2000):
        j = slice(i, i + 2000)
        r = sv.solve({k: v[j] for k, v in oo.items()}, gt['Phi'][j], det['doff'][j], m[j], psi[j], mode='free', iters=30, Lam=LAM,
                     zstarts=(-0.5, 0.0, 0.5))
        out.append(r['th'][:, :3])
    th = torch.cat(out)
    return th[:, :2] - gt['dxy'], th[:, 2] - gt['z']


def rsd(v):
    v = np.asarray(v)
    return float(1.4826*np.median(np.abs(v - np.median(v)))) if len(v) > 3 else float('nan')


def stats(ex, ez, keep):
    ex, ez = ex[keep].cpu().numpy(), ez[keep].cpu().numpy()
    hop = np.abs(ez) > LAM/2
    ok = ~hop
    return dict(n=int(len(ez)), hop_pct=float(100*hop.mean()) if len(ez) else float('nan'), z_sd_nm=1000*rsd(ez[ok]), z_bias_nm=1000*float(np.median(ez[ok])) if ok.any() else float('nan'),
                x_sd_nm=108.33*rsd(ex[ok, 0]), x_bias_nm=108.33*float(np.median(ex[ok, 0])) if ok.any() else float('nan'),
                z_rmse_nm=1000*float(np.sqrt(np.mean(ez[ok]**2))) if ok.any() else float('nan'))


def calib(o, own15, keep):
    from simcode.v1net.joint_fourpi import project
    r = o['Y'] - project(o['W'], own15)
    z = torch.linalg.solve_triangular(o['L0'], r[..., None], upper=False)[..., 0][keep].reshape(-1, o['Y'].shape[-1])
    return dict(z_sd=[round(float(v), 3) for v in z.std(0)], z_mean=[round(float(v), 3) for v in z.mean(0)],
                sig_Y0_median=float(o['S'][keep][..., 0, 0].clamp(min=0).sqrt().median()))


def full_window_l1(J, o, j_list):
    """L1 mass of the full-field windows outside the own patch, for detections j_list (explicit painting of all columns)"""
    from simcode.v1net.joint_fourpi import paint
    g = o['geo']; Vf = o['Vf'].detach(); Ai = o['Ainv'].detach()
    B, T, C, H, W = Vf.shape
    P = J.P; res = []
    for j in j_list:
        bj = int(g['b'][j]); same = torch.nonzero(g['b'] == bj)[:, 0]
        for kr, gr in enumerate(g['Rexp'][j].tolist()):
            coef = Ai[bj, :, :, gr]                                                             # [T, C, U]
            st = torch.zeros(len(same), T, C, P, P, device='cuda')
            for ii, i in enumerate(same.tolist()):
                ci = coef[..., g['R'][i]]                                                       # [T, C, kd]
                st[ii] = (ci[..., None]*g['Bj'][i].expand(T, C, -1, -1)).sum(2).reshape(T, C, P, P)
            f = paint((1, T, C, H, W), torch.zeros(len(same), dtype=torch.long, device='cuda'), g['ctr'][same], st, 'cuda')[0]
            f = f + torch.einsum('tcp,pq->tcq', coef[..., g['Pi']], g['fp']).reshape(T, C, H, W)
            f = f*Vf[bj]
            tot = f.abs().sum((-1, -2))
            m = torch.zeros(C, H, W, dtype=torch.bool, device='cuda')
            for c in range(C):
                x0, y0 = int(g['ctr'][j, c, 0]) - P//2, int(g['ctr'][j, c, 1]) - P//2
                m[c, max(y0, 0):y0 + P, max(x0, 0):x0 + P] = True
            inside = (f.abs()*m[None]).sum((-1, -2))
            res.append(float(((tot - inside)/tot.clamp(min=1e-30)).median()))
    return res


def chunk_views(o, det):
    """(sub-output with geo / Ainv / Vf / S / Y, detection indices) per window chunk of a field-wide output"""
    if 'geo' in o:
        return [(o, torch.arange(len(det['z']), device='cuda'))]
    out = []
    for ch in o['chunks']:
        sel = torch.nonzero(torch.isin(det['b'], ch['windows']))[:, 0]
        out.append((dict(geo=ch['geo'], Ainv=ch['Ainv'], Vf=ch['Vf'], S=o['S'][sel], Y=o['Y'][sel]), sel))
    return out


def tail_error(J, o, det, own_r, gt):
    err = torch.zeros_like(o['Y'])
    for oc, sel in chunk_views(o, det):
        err[sel] = _tail_error(J, oc, own_r[sel])
    return err


def _tail_error(J, o, own_r):
    """field-wide: response of the full windows to each emitter's own image OUTSIDE its 15 x 15 patch (per emitter of every window,
    one emitter slot at a time), relative to the read-out SD -> [n, T, C, K] / sigma"""
    from simcode.v1net.joint_fourpi import paint, window_slots
    g = o['geo']
    B, T, C, H, W = o['Vf'].shape
    Pr = own_r.shape[-1]; d = (Pr - 15)//2
    tail = own_r.clone(); tail[..., d:d + 15, d:d + 15] = 0
    slot, D = window_slots(g['b'], B)
    err = torch.zeros_like(o['Y'])
    for s in range(D):
        k = slot == s
        X = paint((B, T, C, H, W), g['b'][k], g['ctr'][k], tail[k], 'cuda')
        e = J.field_response(o, X)
        err[k] = e[k]
    sig = o['S'].diagonal(dim1=-2, dim2=-1).clamp(min=1e-12).sqrt()
    return err/sig


def run_set(name, Js, lut15, lutr, args, xy_fn, nw, H, W, bin_key, bins):
    g = torch.Generator(device='cuda').manual_seed(args.seed)
    res = {}
    frames, b0, det, own15, own_r, gt = make_scene(lut15, lutr, g, nw, H, W, xy_fn, bg=args.bg, pos_err=args.pos_err, z_err=args.z_err)
    nnd = nn_dist(gt['b'], gt['xy']).cpu().numpy()
    inner = ((det['ctr'] >= 8) & (det['ctr'] < torch.tensor([W - 8, H - 8], device='cuda'))).all(-1).all(-1)
    for vname, J in Js.items():
        J.field_diag = True
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            o = J(frames, b0, det)
        torch.cuda.synchronize(); dt = time.time() - t0
        ex, ez = fourpi(o, det, gt, lut15, J, args.pos_err, args.z_err)
        rv = dict(t_solve_s=dt)
        for lo, hi in zip(bins[:-1], bins[1:]):
            keep = inner & torch.as_tensor((nnd >= lo) & (nnd < hi), device='cuda')
            if int(keep.sum()) < 10: continue
            st = stats(ex, ez, keep); st.update(calib(o, own15, keep))
            if J.solve_mode == 'field':
                st['trunc_l2_median'] = [round(float(v), 4) for v in o['trunc_l2'][keep].reshape(-1, J.K).median(0).values]
                st['trunc_l2_p95'] = [round(float(v), 4) for v in o['trunc_l2'][keep].reshape(-1, J.K).quantile(0.95, 0)]
            rv[f'{bin_key} {lo:g}-{hi:g}'] = st
        if J.solve_mode == 'field':
            te = tail_error(J, o, det, own_r, gt)
            rv['tail_error_over_sigma'] = dict(median_abs=[round(float(v), 4) for v in te[inner].abs().reshape(-1, J.K).median(0).values],
                                               p99_abs=[round(float(v), 4) for v in te[inner].abs().reshape(-1, J.K).quantile(0.99, 0)])
            oc, sel = chunk_views(o, det)[0]
            jl = torch.nonzero(inner[sel])[:, 0][:args.n_full].tolist()
            rv['l1_mass_outside_patch_median'] = float(np.median(full_window_l1(J, oc, jl))) if jl else None
        res[vname] = rv
        del o; torch.cuda.empty_cache()
    return res


def speed(Js, lut15, lutr, args):
    out = {}
    g = torch.Generator(device='cuda').manual_seed(args.seed + 1)
    def dense_fn(dens, W, H):
        def f(nw, g):
            k = int(round(dens*(W*0.10833)*(H*0.10833)))
            return [torch.stack([8 + (W - 16)*torch.rand(k, device='cuda', generator=g), 8 + (H - 16)*torch.rand(k, device='cuda', generator=g)], 1) for _ in range(nw)]
        return f
    from simcode.v1net.joint_fourpi import fourpi_jsolve_loss
    for case, (nw, H, W, dens, grad) in {'train 16 x 64 px, 0.8 / um^2 (fwd + bwd)': (16, 64, 64, 0.8, True),
                                          'train 16 x 64 px, 1.6 / um^2 (fwd + bwd)': (16, 64, 64, 1.6, True),
                                          f'pipeline 1 window 200 x 360 px, {args.pipe_det} det (fwd)': (1, 200, 360, args.pipe_det/(200*360*0.10833**2), False)}.items():
        frames, b0, det, own15, own_r, gt = make_scene(lut15, lutr, g, nw, H, W, dense_fn(dens, W, H), bg=args.bg, pos_err=args.pos_err, z_err=args.z_err)
        out[case] = {'detections': len(det['z'])}
        for vname, J in Js.items():
            J.field_diag = False
            J.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
            ts = []
            for rep in range(2):
                torch.cuda.synchronize(); t0 = time.time()
                with torch.set_grad_enabled(grad):
                    o = J(frames, b0, det)
                    if grad:
                        loss, _ = fourpi_jsolve_loss(o, torch.arange(len(det['z']), device='cuda'), own15, bg_true=b0, slope_chan='linear')
                        loss.backward()
                torch.cuda.synchronize(); ts.append(time.time() - t0)
                del o
            out[case][vname] = dict(s=round(min(ts), 3), peak_gb=round((torch.cuda.max_memory_allocated() - m0)/1e9, 2),
                                    **({'unknowns': None} if J.solve_mode == 'local' else {}))
            torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--psf', default='/mnt/data/dmdsf/simcode2_out/fourpi_v5/work/psf4pi/NPC_pol.json')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--render_px', type=int, default=17)
    ap.add_argument('--n_pairs', type=int, default=400)
    ap.add_argument('--seps', type=float, nargs='*', default=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0])
    ap.add_argument('--dens', type=float, nargs='+', default=[1.0, 2.0])
    ap.add_argument('--n_dense', type=int, default=32)
    ap.add_argument('--pos_err', type=float, default=0.1); ap.add_argument('--z_err', type=float, default=0.03)
    ap.add_argument('--bg', type=float, default=1.0)
    ap.add_argument('--n_full', type=int, default=6)
    ap.add_argument('--pipe_det', type=int, default=160)
    ap.add_argument('--no_speed', action='store_true')
    ap.add_argument('--seed', type=int, default=20261127)
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    from simcode.v1net.joint_fourpi import JointFourPi
    lut15, lutr = luts(a.psf, a.render_px)
    Js = {}
    for v in ('local', 'field'):
        J = JointFourPi(solve=v).cuda(); J.lut = lut15; Js[v] = J
    R = dict(args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()})
    for s in a.seps:
        def pair_fn(nw, g, s=s):
            th = 2*math.pi*torch.rand(nw, device='cuda', generator=g)
            c = torch.stack([20 + torch.rand(nw, device='cuda', generator=g), 20 + torch.rand(nw, device='cuda', generator=g)], 1)
            return [torch.stack([c[i], c[i] + s*torch.stack([torch.cos(th[i]), torch.sin(th[i])])]) for i in range(nw)]
        R[f'pairs sep {s:g} px'] = run_set('pairs', Js, lut15, lutr, a, pair_fn, a.n_pairs, 44, 44, 'nn', [0, 100])
        print(json.dumps({f'sep {s:g}': {v: {k: (x if not isinstance(x, dict) else {kk: x[kk] for kk in ('hop_pct', 'z_sd_nm', 'z_bias_nm', 'x_sd_nm', 'z_sd', 'sig_Y0_median') if kk in x})
                                          for k, x in R[f'pairs sep {s:g} px'][v].items()} for v in Js}}), flush=True)
    for d in a.dens:
        def dense_fn(nw, g, d=d):
            k = int(round(d*(64*0.10833)**2))
            return [torch.stack([2 + 60*torch.rand(k, device='cuda', generator=g), 2 + 60*torch.rand(k, device='cuda', generator=g)], 1) for _ in range(nw)]
        R[f'dense {d:g} / um^2'] = run_set('dense', Js, lut15, lutr, a, dense_fn, a.n_dense, 64, 64, 'nn', [0, 2, 3, 4, 6, 100])
        print(json.dumps({f'dense {d:g}': {v: {k: (x if not isinstance(x, dict) else {kk: x[kk] for kk in ('n', 'hop_pct', 'z_sd_nm', 'x_sd_nm') if kk in x})
                                            for k, x in R[f'dense {d:g} / um^2'][v].items()} for v in Js}}), flush=True)
    if not a.no_speed:
        R['speed_memory'] = speed(Js, lut15, lutr, a)
        print(json.dumps(R['speed_memory'], indent=1), flush=True)
    (a.out/'field_vs_local.json').write_text(json.dumps(R, indent=1))
    print('wrote', a.out/'field_vs_local.json')


if __name__ == '__main__':
    main()
