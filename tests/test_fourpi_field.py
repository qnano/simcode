"""Tests of the FIELD-WIDE 4Pi joint intensity solve (FourPiJointIntensitySolve(solve='field'), simcode/v1net/joint_fourpi.py).
GPU; needs the 4Pi PSF <4Pi work folder>/psf4pi/NPC_pol.json (skipped without it). Scenes from tests/test_fourpi_joint.py.
Run: CUDA_VISIBLE_DEVICES=<gpu> python tests/test_fourpi_field.py <4Pi work folder>  (or pytest tests/test_fourpi_field.py --work4pi <dir>)

  test_dense_reference   the stamp-assembled field system equals an explicit dense weighted LS over all crop pixels (float64): read-outs,
                         patch-restricted effective windows, full-field sandwich covariance
  test_exact_pair        noise-free close pairs (1.6 px): Y = W_patch . own (identity response, neighbour removed); Wsum = (0, .., 0, 1)
  test_noise_zscores     Poisson + read noise, close pairs: z-scores under the sandwich ~ N(0, 1); bias of Y[..., 0]
  test_solve_truth       FourPiSolve on the field-wide outputs (noise free) returns the true x, y, z
  test_gradients         loss -> weight / background network and covariance head (finite)
  test_shared_and_angle  w_frames 'shared' -> 5-D windows; per-angle LUTs (same LUT twice) -> identical read-outs
  test_chunks            windows solved in memory chunks (field_mem_gb) give the same outputs as one batch
  test_coincident        two detections at the same pixel (a merge failure): finite covariance blocks, FourPiSolve inputs finite
  test_local_equivalence isolated emitters (no overlaps): field-wide and local read-outs agree to the noise level of the background model
"""
import math, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path: sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
import torch
from test_fourpi_joint import _lut, _scene, DELTA


def _field(lut, **kw):
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve
    J = FourPiJointIntensitySolve(solve='field', **kw).cuda(); J.lut = lut
    return J


def _dense_reference(J, g, Vf, bt, mu1f, frames):
    """explicit dense field-wide weighted LS (float64) with the solve's weights Vf, background bt and model mu1f (sandwich)"""
    from simcode.intensity_solve.fourpi import paint
    B, T, C, H, W = frames.shape
    n, kd, U, P = g['n'], g['kd'], g['U'], J.P
    cols = torch.zeros(B, U, T, C, H, W, dtype=torch.float64, device='cuda')
    for j in range(n):
        for k in range(kd):
            st = g['Bj'][j, :, :, k].reshape(-1, C, P, P).expand(T, C, P, P)[None].contiguous()
            f = paint((1, T, C, H, W), torch.zeros(1, dtype=torch.long, device='cuda'), g['ctr'][j:j + 1], st, 'cuda')[0]
            cols[int(g['b'][j]), int(g['R'][j, k])] = f.double()
    for p in range(3):
        cols[:, U - 3 + p] = g['fp'][p].reshape(H, W).double()
    Gm = cols.permute(0, 2, 3, 1, 4, 5).reshape(B, T, C, U, H*W)
    V = Vf.double().reshape(B, T, C, 1, H*W)
    A = (Gm*V) @ Gm.transpose(-1, -2)
    A = A + torch.diag_embed((A.diagonal(dim1=-2, dim2=-1) < 1e-20).double())
    rhs = ((Gm*V) @ (frames.double() - bt.double()).reshape(B, T, C, H*W, 1))[..., 0]
    Ai = torch.linalg.inv(A)
    u = (Ai @ rhs[..., None])[..., 0]
    Wfull = Ai @ (Gm*V)                                                      # [B, T, C, U, HW]
    Sfull = Ai @ ((Gm*V*V*(mu1f.double().reshape(B, T, C, 1, H*W) + J.vread)) @ Gm.transpose(-1, -2)) @ Ai
    return u, Wfull, Sfull


def test_dense_reference(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve.fourpi import gather_patches
    frames, mu, b0, det, own, gt = _scene(lut, nw=2, sep=1.6, noise=True, seed=21, H=40)
    J = _field(lut)
    with torch.no_grad():
        o = J(frames, b0, det)
        g = o['geo']
        A, r = J.field_system(g, o['Vf'], o['Vf']*(frames - o['bgmap']))
        u, _ = J.field_ls(A, r, inverse=False)
        m1, _ = J.field_model(g, u, frames.shape)
        ud, Wfull, Sfull = _dense_reference(J, g, o['Vf'], o['bgmap'], o['bgmap'] + m1, frames)
    B, T, C, H, W = frames.shape
    n, P, K = g['n'], J.P, J.K
    Yref = ud.permute(0, 3, 1, 2)[g['b'][:, None], g['Rexp']].permute(0, 2, 3, 1)
    eY = float((o['Y'].double() - Yref).abs().max()/Yref.abs().max())
    Wf = Wfull.permute(0, 3, 1, 2, 4)[g['b'][:, None], g['Rexp']].reshape(n, K, T, C, H, W)            # [n, K, T, C, H, W]
    Wp, _ = gather_patches(Wf.reshape(n, K*T, C, H, W).float(), torch.arange(n, device='cuda'), g['ctr'], P)
    Wp = Wp.reshape(n, K, T, C, P, P).permute(0, 2, 3, 1, 4, 5)
    eW = float((o['W'] - Wp).abs().max()/Wp.abs().amax())
    Sref = Sfull.permute(0, 3, 4, 1, 2)[g['b'][:, None, None], g['Rexp'][:, :, None], g['Rexp'][:, None, :]].permute(0, 3, 4, 1, 2)
    dS = o['S'].double().diagonal(dim1=-2, dim2=-1); dR = Sref.diagonal(dim1=-2, dim2=-1)
    eS = float(((dS - dR)/dR).abs().max())
    print(f'  field system vs dense reference ({n} detections, U = {g["U"]}, {len(g["pj"])} ordered pairs): Y {eY:.2e}, W(patch) {eW:.2e}, '
          f'diag S {eS:.2e}')
    assert eY < 1e-3 and eW < 2e-3 and eS < 3e-3, (eY, eW, eS)      # float32 (Jacobi-scaled Cholesky, relative ridge 1e-6) vs float64
    print('  ok dense reference')


def test_exact_pair(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve.fourpi import project
    frames, mu, b0, det, own, gt = _scene(lut, nw=4, sep=1.6)
    J = _field(lut)
    with torch.no_grad():
        o = J(frames, b0, det)
    Ys = project(o['W'], own)
    rel = float((o['Y'] - Ys).abs().max()/Ys.abs().max())
    flat = o['Wsum'][..., -1]; others = o['Wsum'][..., :-1]
    print(f'  noise-free pair (1.6 px), field-wide: max |Y - W_patch own| / max = {rel:.2e}; Wsum flat {float(flat.mean()):.4f}, '
          f'others max {float(others.abs().max()):.2e}; unknowns {o["n_unknowns"]}')
    assert rel < 2e-3 and float((flat - 1).abs().max()) < 1e-2 and float(others.abs().max()) < 1e-2
    print('  ok exact pair')


def test_noise_zscores(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    frames, mu, b0, det, own, gt = _scene(lut, nw=300, sep=2.2, noise=True, seed=3)
    J = _field(lut)
    with torch.no_grad():
        o = J(frames, b0, det)
        Ys = torch.einsum('ntckuv,ntcuv->ntck', o['W'], own)
        r = o['Y'] - Ys
        z = torch.linalg.solve_triangular(o['L0'], r[..., None], upper=False)[..., 0]
    zs = z.reshape(-1, z.shape[-1]); sd, mean = zs.std(0), zs.mean(0)
    bias = (o['Y'][..., 0] - Ys[..., 0]).mean()/Ys[..., 0].mean()
    print(f'  field-wide z-scores: sd {[round(v, 3) for v in sd.tolist()]}, mean {[round(v, 3) for v in mean.tolist()]}; bias Y0 {float(bias):.2e}')
    # the derivative rows are ~7 % above 1 in BOTH variants (local: test_fourpi_joint.test_noise_zscores): data-dependent IRLS weights
    assert float((sd - 1).abs().max()) < 0.1 and float(mean.abs().max()) < 0.05 and abs(float(bias)) < 3e-3
    print('  ok noise z-scores')


def test_solve_truth(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.position_solve.fourpi import FourPiSolve
    frames, mu, b0, det, own, gt = _scene(lut, nw=20, sep=3.0, seed=5)
    J = _field(lut)
    with torch.no_grad():
        o = J(frames, b0, det)
    n = len(det['z'])
    sv = FourPiSolve(lut, wins=(('inc', 0),)*J.K, delta=DELTA)
    g = torch.Generator(device='cuda').manual_seed(2)
    oo = dict(Y=o['Y'], Lb=o['L0'], W=o['W'], Wsum=o['Wsum'], sb=torch.full((n, 4), 0.2, device='cuda'),
              dxy=det['dxy'] + 0.05*torch.randn(n, 2, device='cuda', generator=g), z=det['z'] + 0.01*torch.randn(n, device='cuda', generator=g),
              ls=torch.log(torch.tensor([0.2, 0.2, 0.05], device='cuda')).expand(n, 3))
    m = torch.zeros(n, 6, device='cuda'); psi = torch.zeros(n, 6, device='cuda')
    r = sv.solve(oo, gt['Phi'], det['doff'], m, psi, mode='free', iters=30, zstarts=(0.0,))
    e = (r['th'][:, :3] - torch.cat([det['dxy'], det['z'][:, None]], 1)).abs()
    print(f'  FourPiSolve (free) on field-wide read-outs: max |err| x, y px / z um {[round(v, 4) for v in e.max(0).values.tolist()]}')
    assert float(e[:, :2].max()) < 0.02 and float(e[:, 2].max()) < 0.004
    print('  ok solve truth')


def test_gradients(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve.fourpi import fourpi_intensity_solve_loss
    frames, mu, b0, det, own, gt = _scene(lut, nw=30, sep=2.0, noise=True, seed=7)
    J = _field(lut)
    o = J(frames, b0, det)
    ie = torch.arange(len(det['z']), device='cuda')
    loss, parts = fourpi_intensity_solve_loss(o, ie, own, bg_true=b0, slope_bins=(0, 2000, 4000), slope_chan='linear')
    loss.backward()
    gw, gh = J.wout.weight.grad, J.head.out.weight.grad
    print(f'  field-wide loss {float(loss.detach()):.3f} parts {parts}; |grad| wout {float(gw.abs().sum()):.3e}, head {float(gh.abs().sum()):.3e}')
    assert torch.isfinite(loss) and float(loss.detach()) < 50 and float(gw.abs().sum()) > 0 and float(gh.abs().sum()) > 0
    # the 'fraction' channel slope is unstable here (noisy per-frame channel sums of close pairs): 'linear' is the robust form
    _, pf = fourpi_intensity_solve_loss({k: (v.detach() if torch.is_tensor(v) else v) for k, v in o.items()}, ie, own, bg_true=b0,
                               slope_bins=(0, 2000, 4000), slope_chan='fraction')
    print(f'  (channel slope, fraction form: {pf.get("slope_chan_2000", float("nan")):.3g}; linear form: {parts.get("slope_chan_2000", float("nan")):.3g})')
    assert all(bool(torch.isfinite(p.grad).all()) for p in J.parameters() if p.grad is not None)
    print('  ok gradients')


def test_shared_and_angle(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve.fourpi import project
    frames, mu, b0, det, own, gt = _scene(lut, nw=3, sep=2.0)
    J = _field(lut, w_frames='shared')
    with torch.no_grad():
        o = J(frames, b0, det)
    rel = float((o['Y'] - project(o['W'], own)).abs().max()/o['Y'].abs().max())
    assert o['W'].dim() == 5 and o['Wsum'].dim() == 3 and rel < 2e-3, rel
    J = _field(lut)
    with torch.no_grad():
        o1 = J(frames, b0, det); J.luts_angle = [lut, lut]; o2 = J(frames, b0, det)
    d = float((o1['Y'] - o2['Y']).abs().max()/o1['Y'].abs().max())
    print(f'  shared: W {tuple(o["W"].shape)} rel {rel:.2e}; per-angle diff {d:.2e}')
    assert o2['Bt'].shape[1] == 6 and d < 1e-4      # float32 round-off of the larger (Tg = 6) template path
    print('  ok shared / per angle')


def test_local_equivalence(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve
    frames, mu, b0, det, own, gt = _scene(lut, nw=40, sep=30.0, seed=13, H=64)        # second emitter 30 px away: no overlaps
    k = (det['ctr'] >= 8).all(-1).all(-1) & (det['ctr'] < 56).all(-1).all(-1)
    det = {kk: v[k] for kk, v in det.items()}; own = own[k]
    from simcode.intensity_solve.fourpi import paint
    frames = torch.full_like(frames, 2.0) + paint(frames.shape, det['b'], det['ctr'], own, 'cuda')
    Jl = FourPiJointIntensitySolve(solve='local', n_irls0=3).cuda(); Jl.lut = lut
    Jf = _field(lut)
    with torch.no_grad():
        ol = Jl(frames, b0, det); of = Jf(frames, b0, det)
    d = float((ol['Y'][..., :6] - of['Y'][..., :6]).abs().max()/ol['Y'][..., 0].abs().max())
    print(f'  isolated emitters, noise free: local vs field-wide max |dY| / max Y0 = {d:.2e} (pairs {of["n_pairs"]})')
    assert of['n_pairs'] == 0 and d < 2e-3
    print('  ok local equivalence')


def test_chunks(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    frames, mu, b0, det, own, gt = _scene(lut, nw=7, sep=2.0, noise=True, seed=17)
    J = _field(lut)
    with torch.no_grad():
        o1 = J(frames, b0, det)
        J.field_mem_gb = 1e-6                # one window per chunk
        o2 = J(frames, b0, det)
    assert len(o2['chunks']) == 7
    e = max(float((o1[k] - o2[k]).abs().max()/o1[k].abs().max()) for k in ('Y', 'W', 'Lb'))
    ew = float((o1['Wsum'] - o2['Wsum']).abs().max())
    print(f'  7 chunks vs one batch: max rel diff Y / W / Lb {e:.2e}, max abs diff Wsum {ew:.2e} (float32 round-off of the batched '
          f'Cholesky on close pairs; Wsum of the template rows is a near-cancelling sum)')
    assert e < 1e-3 and ew < 2e-2
    print('  ok chunks')


def test_coincident(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    frames, mu, b0, det, own, gt = _scene(lut, nw=3, sep=2.0, noise=True, seed=19)
    k = torch.arange(len(det['z']), device='cuda')[0::2]           # duplicate the first emitter of every window
    det2 = {kk: torch.cat([v, v[k] + (0.01 if kk in ('x', 'y', 'dxy') else 0)]) if kk != 'b' else torch.cat([v, v[k]]) for kk, v in det.items()}
    J = _field(lut)
    with torch.no_grad():
        o = J(frames, b0, det2)
    ok = all(bool(torch.isfinite(o[kk]).all()) for kk in ('Y', 'W', 'Wsum', 'S', 'L0', 'Lb'))
    print(f'  coincident detections: all outputs finite {ok}; sd(Y0) of a duplicate / of a single {float(o["S"][-1, 0, 0, 0, 0].sqrt()):.0f} / '
          f'{float(o["S"][1, 0, 0, 0, 0].sqrt()):.0f}')
    assert ok
    print('  ok coincident')


if __name__ == '__main__':
    w = sys.argv[1] if len(sys.argv) > 1 else None
    for f in (test_dense_reference, test_exact_pair, test_noise_zscores, test_solve_truth, test_gradients, test_shared_and_angle, test_chunks, test_coincident, test_local_equivalence):
        print(f.__name__, flush=True); f(w)
    print('ALL OK')
