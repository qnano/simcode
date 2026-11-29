"""Tests of the 4Pi joint intensity solve (simcode/v1net/joint_fourpi.py) and FourPiSolve's per-frame window path.
GPU; needs the 4Pi PSF <4Pi work folder>/psf4pi/NPC_pol.json (skipped without it).
Run: CUDA_VISIBLE_DEVICES=<gpu> python tests/test_fourpi_joint.py <4Pi work folder>  (or pytest tests/test_fourpi_joint.py --work4pi <dir>)

  test_perframe_windows   FourPiSolve: per-frame windows equal to frame-shared ones give the same model and Jacobian
  test_exact_and_pair     noise-free scene with two overlapping emitters (1.6 px): the exported read-outs equal W_eff . (own image)
                          (identity response; neighbour removed), Y[..., 0] = the incoherent photons of the patch, Wsum = (0, .., 1)
  test_noise_zscores      Poisson + read noise, 300 windows with close pairs: z-scores of Y - W_eff . mu under the sandwich
                          covariance have sd ~ 1, mean ~ 0 (unbiased solve)
  test_solve_truth        FourPiSolve on the joint-solve outputs (noise free, per-frame windows) returns the true x, y, z
  test_gradients          the loss reaches the weight / background network and the covariance head; finite
  test_stored_resolve     the pipeline's re-solve from stored patches + neighbour geometry equals the forward solve
  test_shared_weights     w_frames 'shared': one window per channel for all frames (FourPiSolve's frame-shared path)
  test_per_angle          per-angle LUTs: templates per frame (Tg = 6); with the same LUT for both angles identical read-outs
"""
import json, math, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path: sys.path.insert(0, REPO)
import torch

ANG = (0, 0, 0, 1, 1, 1)
DELTA = (0.0, math.radians(-13.9))


def _lut(work4pi):
    f = f'{work4pi}/psf4pi/NPC_pol.json' if work4pi else ''
    if not f or not os.path.exists(f) or not torch.cuda.is_available():
        print(f'  skip (needs a GPU and {f or "--work4pi"})'); return None
    from simcode.psf import fourpi_spline
    return fourpi_spline(json.load(open(f))['psf'], 15, device='cuda')


def _scene(lut, nw=1, sep=1.6, seed=0, bg=2.0, noise=False, P=15, H=48):
    """nw windows, each with two emitters (ch0 offsets), native centres = candidate pixel + per-channel integer offset"""
    from simcode.psf import fourpi_component
    g = torch.Generator(device='cuda').manual_seed(seed)
    dev = 'cuda'
    u = lambda *s, lo=0., hi=1.: lo + (hi - lo)*torch.rand(*s, device=dev, generator=g)
    n = 2*nw
    b = torch.arange(nw, device=dev).repeat_interleave(2)
    cx = torch.full((n,), 20, device=dev); cy = torch.full((n,), 22, device=dev)
    th = u(nw, hi=2*math.pi)
    cx[1::2] = 20 + torch.round(sep*torch.cos(th)).long(); cy[1::2] = 22 + torch.round(sep*torch.sin(th)).long()
    dxy = u(n, 2, lo=-0.45, hi=0.45)
    z = u(n, lo=-0.35, hi=0.35); Phi = u(n, hi=2*math.pi)
    Nt = u(n, 6, lo=300., hi=900.)
    choff = torch.tensor([[0, 0], [3, -2], [-4, 1], [2, 3]], device=dev)
    ctr = torch.stack([cx, cy], 1)[:, None] + choff[None]                         # [n, 4, 2]
    doff = u(n, 4, 2, lo=-0.5, hi=0.5); doff[:, 0] = 0
    frames = torch.full((nw, 6, 4, H, H), bg, device=dev)
    own = torch.zeros(n, 6, 4, P, P, device=dev)
    for c in range(4):
        pos = torch.stack([dxy[:, 0] + doff[:, c, 0], dxy[:, 1] + doff[:, c, 1], z], 1)
        inc, cr, ci = (fourpi_component(lut, k, c, pos) for k in range(3))
        for t in range(6):
            ph = (Phi + DELTA[ANG[t]])[:, None, None]
            own[:, t, c] = Nt[:, t, None, None]*(inc + torch.cos(ph)*cr - torch.sin(ph)*ci)
    from simcode.intensity_solve.fourpi import paint
    frames = frames + paint(frames.shape, b, ctr, own, dev)
    mu = frames.clone()
    if noise:
        frames = torch.poisson(frames, generator=g) + 1.14*torch.randn(frames.shape, device=dev, generator=g)
    x = cx.float() + dxy[:, 0]; y = cy.float() + dxy[:, 1]
    det = dict(b=b, x=x, y=y, dxy=dxy, z=z, ctr=ctr, doff=doff, p=torch.ones(n, device=dev), N=Nt.sum(1),
               sx=torch.full((n,), 0.1, device=dev), sy=torch.full((n,), 0.1, device=dev), sz=torch.full((n,), 0.03, device=dev))
    return frames, mu, torch.full_like(frames, bg), det, own, dict(Phi=Phi, Nt=Nt)


def _net(lut, **kw):
    """the LOCAL variant (this file's tests); the field-wide default is tested in tests/test_fourpi_field.py"""
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve
    J = FourPiJointIntensitySolve(**dict(dict(solve='local'), **kw)).cuda(); J.lut = lut
    return J


def test_perframe_windows(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.position_solve.fourpi import FourPiSolve
    g = torch.Generator(device='cuda').manual_seed(1)
    n, K, P = 7, 5, 15
    W = torch.randn(n, 4, K, P, P, device='cuda', generator=g)
    Ws = torch.randn(n, 4, K, device='cuda', generator=g)
    sv = FourPiSolve(lut, wins=(('inc', 0),)*K)
    th = torch.cat([0.3*torch.randn(n, 2, device='cuda', generator=g), 0.2*torch.randn(n, 1, device='cuda', generator=g),
                    torch.full((n, 1), 500., device='cuda'), 0.1*torch.randn(n, 4, device='cuda', generator=g)], 1)
    doff = 0.3*torch.randn(n, 4, 2, device='cuda', generator=g); Phi0 = torch.rand(n, device='cuda', generator=g)*6
    m = torch.full((n, 6), 0.7, device='cuda'); psi = torch.rand(n, 6, device='cuda', generator=g)*6
    sv._ctx = dict(W=W, Wsum=Ws); p1, J1 = sv.model(th, 'on', Phi0, doff, m, psi)
    sv._ctx = dict(W=W[:, None].expand(n, 6, 4, K, P, P).contiguous(), Wsum=Ws[:, None].expand(n, 6, 4, K).contiguous())
    p2, J2 = sv.model(th, 'on', Phi0, doff, m, psi)
    e = max(float((p1 - p2).abs().max()/p1.abs().max()), float((J1 - J2).abs().max()/J1.abs().max()))
    print(f'  per-frame vs shared windows: max rel diff {e:.2e}')
    assert e < 1e-5
    print('  ok per-frame windows')


def test_exact_and_pair(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    frames, mu, b0, det, own, gt = _scene(lut, nw=4, sep=1.6)
    J = _net(lut)
    with torch.no_grad():
        o = J(frames, b0, det)
    from simcode.intensity_solve.fourpi import project
    Ys = project(o['W'], own)
    rel = float((o['Y'] - Ys).abs().max()/Ys.abs().max())
    # Y[..., 0] = incoherent photons of the patch (template sum)
    flat = o['Wsum'][..., -1]; others = o['Wsum'][..., :-1]
    print(f'  noise-free pair (1.6 px): max |Y - W_eff own| / max = {rel:.2e}; Wsum flat {float(flat.mean()):.4f}, others max {float(others.abs().max()):.2e}; '
          f'neighbours per target {float((o["nbr"] >= 0).sum(1).float().mean()):.1f}')
    assert rel < 2e-3, rel
    assert float((flat - 1).abs().max()) < 1e-2 and float(others.abs().max()) < 1e-2      # exact up to the relative ridge 1e-6
    assert bool((o['nbr'] >= 0).sum(1).min() >= 1)
    # without the neighbour columns the pair leaks
    J0 = _net(lut, M=0)
    with torch.no_grad():
        o0 = J0(frames, b0, det)
    rel0 = float((o0['Y'] - torch.einsum('ntckuv,ntcuv->ntck', o0['W'], own)).abs().max()/Ys.abs().max())
    print(f'  without neighbour columns: {rel0:.2e} (leakage)')
    assert rel0 > 10*rel
    print('  ok exact read-outs, pair')


def test_noise_zscores(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    frames, mu, b0, det, own, gt = _scene(lut, nw=300, sep=2.2, noise=True, seed=3)
    J = _net(lut)
    with torch.no_grad():
        o = J(frames, b0, det)
        Ys = torch.einsum('ntckuv,ntcuv->ntck', o['W'], own)
        r = o['Y'] - Ys
        z = torch.linalg.solve_triangular(o['L0'], r[..., None], upper=False)[..., 0]
    zs = z.reshape(-1, z.shape[-1])
    sd, mean = zs.std(0), zs.mean(0)
    print(f'  z-scores (whitened, per read-out): sd {[round(v, 3) for v in sd.tolist()]}, mean {[round(v, 3) for v in mean.tolist()]}')
    assert float((sd - 1).abs().max()) < 0.08, sd
    assert float(mean.abs().max()) < 0.05, mean
    # incoherent photons: bias relative to the true value
    bias = (o['Y'][..., 0] - Ys[..., 0]).mean()/Ys[..., 0].mean()
    print(f'  relative bias of Y[..., 0]: {float(bias):.2e}')
    assert abs(float(bias)) < 3e-3
    print('  ok noise z-scores')


def test_solve_truth(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.position_solve.fourpi import FourPiSolve
    frames, mu, b0, det, own, gt = _scene(lut, nw=20, sep=3.0, seed=5)
    J = _net(lut)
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
    print(f'  FourPiSolve (free) on joint read-outs: max |err| x, y px / z um {[round(v, 4) for v in e.max(0).values.tolist()]}')
    assert float(e[:, :2].max()) < 0.02 and float(e[:, 2].max()) < 0.004
    print('  ok solve truth')


def test_gradients(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve.fourpi import fourpi_intensity_solve_loss
    frames, mu, b0, det, own, gt = _scene(lut, nw=40, sep=2.0, noise=True, seed=7)
    J = _net(lut)
    o = J(frames, b0, det)
    ie = torch.arange(len(det['z']), device='cuda')
    loss, parts = fourpi_intensity_solve_loss(o, ie, own, bg_true=b0, slope_bins=(0, 2000, 4000))
    loss.backward()
    gw, gh = J.wout.weight.grad, J.head.out.weight.grad
    print(f'  loss {float(loss):.3f} parts {parts}; |grad| wout {float(gw.abs().sum()):.3e}, head {float(gh.abs().sum()):.3e}')
    assert torch.isfinite(loss) and float(gw.abs().sum()) > 0 and float(gh.abs().sum()) > 0
    assert all(bool(torch.isfinite(p.grad).all()) for p in J.parameters() if p.grad is not None)
    print('  ok gradients')


def test_per_angle(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    frames, mu, b0, det, own, gt = _scene(lut, nw=3, sep=2.0)
    J = _net(lut)
    with torch.no_grad():
        o1 = J(frames, b0, det)
        J.luts_angle = [lut, lut]
        o2 = J(frames, b0, det)
    d = float((o1['Y'] - o2['Y']).abs().max()/o1['Y'].abs().max())
    print(f'  per-angle templates: Bt {tuple(o2["Bt"].shape)}, diff to one LUT {d:.2e}')
    assert o2['Bt'].shape[1] == 6 and d < 1e-5
    print('  ok per angle')


def test_stored_resolve(work4pi):
    """the pipeline's re-solve of a candidate subset from its stored patches and neighbour geometry equals the forward solve"""
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve import fourpi as J4
    frames, mu, b0, det, own, gt = _scene(lut, nw=6, sep=2.0, noise=True, seed=11)
    J = _net(lut)
    with torch.no_grad():
        o = J(frames, b0, det)
        rec = J4.neighbour_record(det, o['nbr'])
        j = torch.tensor([1, 4, 7, 10], device='cuda')
        d2, nbr2 = J4.stored_det(J, det['dxy'][j], det['z'][j], det['doff'][j], {k: v[j] for k, v in rec.items()})
        o2 = J.solve_core(d2, nbr2, o['patches']['y'][j].reshape(len(j), 6, 4, -1), o['bt'][j], o['Wp'][j], a_head=o['a_head'][j])
    e = max(float((o2['Y'] - o['Y'][j]).abs().max()/o['Y'][j].abs().max()), float((o2['W'] - o['W'][j]).abs().max()/o['W'][j].abs().max()))
    print(f'  stored re-solve vs forward: max rel diff {e:.2e}')
    assert e < 1e-4
    print('  ok stored re-solve')


def test_shared_weights(work4pi):
    lut = _lut(work4pi)
    if lut is None: return
    from simcode.intensity_solve.fourpi import project
    frames, mu, b0, det, own, gt = _scene(lut, nw=3, sep=2.0)
    J = _net(lut, w_frames='shared')
    with torch.no_grad():
        o = J(frames, b0, det)
    rel = float((o['Y'] - project(o['W'], own)).abs().max()/o['Y'].abs().max())
    print(f'  frame-shared weights: W {tuple(o["W"].shape)}, Wsum {tuple(o["Wsum"].shape)}, |Y - W own| rel {rel:.2e}')
    assert o['W'].dim() == 5 and o['Wsum'].dim() == 3 and rel < 2e-3
    print('  ok shared weights')


if __name__ == '__main__':
    w = sys.argv[1] if len(sys.argv) > 1 else None
    for f in (test_perframe_windows, test_exact_and_pair, test_noise_zscores, test_solve_truth, test_gradients, test_per_angle, test_stored_resolve, test_shared_weights):
        print(f.__name__, flush=True); f(w)
    print('ALL OK')
