"""PatchIntNet (simcode.v1net.patch_int): w . g = 1, unbiased read-out on a noiseless isolated emitter, patch extraction = A's maps,
A frozen = bit-identical (A's output and state dict unchanged by B's training step). GPU; the A / calibration tests need the m1809 files."""
import os
from pathlib import Path

import pytest
import torch

from simcode.v1net import patch_int as PI

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
R = Path('/mnt/data/dmdsf/simcode2_out/v1net_m1809')
CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
BASE = R/'base_v4/v1net.pt'
files = pytest.mark.skipif(not (os.path.exists(CALIB) and BASE.exists()), reason='m1809 model / calibration not available')


def _randomise_heads(B, s=0.3):
    """non-zero weight maps / D maps / output layer (the zero-initialised heads), so that the tests are not trivial."""
    g = torch.Generator(device='cpu').manual_seed(0)
    with torch.no_grad():
        for m in (B.wmap[-1], B.dmap[-1]):
            m.weight.copy_(torch.randn(m.weight.shape, generator=g)*s); m.bias.copy_(torch.randn(m.bias.shape, generator=g)*s)


def _scene(tmpl, n_t, bg, pos, H=48, W=48):
    """noiseless frames [1, 6, H, W]: N_t g (41 x 41 render, / its sum) at pos (x, y px, z um) + uniform bg."""
    x, y, z = pos
    cx, cy = round(x), round(y)
    off = torch.tensor([[x - cx, y - cy]], device='cuda')
    pz = torch.cat([off, torch.tensor([[z]], device='cuda')], 1)
    g = tmpl.psf.render(pz).float()[0]; g = g/g.sum()
    img = torch.full((1, 6, H + 40, W + 40), 0., device='cuda')
    img[0, :, cy:cy + 41, cx:cx + 41] += n_t[:, None, None]*g[None]
    return img[:, :, 20:20 + H, 20:20 + W] + bg


@cuda
@files
@pytest.mark.parametrize('pos', [(20.3, 17.8, 0.05), (23.0, 25.45, 0.45), (1.2, 46.6, 0.68)])      # last: at the FOV corner (masked)
def test_noiseless_isolated_unbiased_and_wg(pos):
    torch.manual_seed(1)
    tmpl = PI.PSFTemplate(CALIB)
    B = PI.PatchIntNet().cuda().eval(); _randomise_heads(B)
    n_t = torch.tensor([150., 40., 900., 0., 320., 2000.], device='cuda'); bg = 2.7
    fr = _scene(tmpl, n_t, bg, pos)
    H, W = fr.shape[-2:]
    head = torch.randn(1, 11, H, W, device='cuda'); feat = torch.randn(1, 256, H, W, device='cuda')
    one = lambda v: torch.tensor([v], device='cuda', dtype=torch.float32)
    d = B.gather(B.maps(fr, head, feat), torch.zeros(1, dtype=torch.long, device='cuda'), one(pos[0]), one(pos[1]), one(pos[2]), one(6*bg), tmpl)
    d['f'] = torch.full((1, 6), 1/6, device='cuda')          # the exact per-frame share (uniform bg; the FOV median holds some emitter light)
    with torch.no_grad():
        o = B(d)
    wg = (o['wt']*d['g'][:, None]).sum((2, 3))
    assert torch.allclose(wg, torch.ones_like(wg), atol=1e-5), wg
    assert float(o['w'].std()) > 0 and float((o['wt'] - o['w'][:, None]).abs().max()) > 0      # non-trivial m and D
    # zero-initialised output layer: dI = 0, bg correction 0 -> I = the read-out at the exact bg
    err = (o['I'][0] - n_t).abs()
    assert float(err.max()) < 1e-3*max(float(n_t.max()), 1.), (o['I'], n_t)


@cuda
def test_wg_random_template():
    B = PI.PatchIntNet().cuda().eval(); _randomise_heads(B)
    n = 7
    g = torch.rand(n, 21, 21, device='cuda')**4; g = g/g.sum((1, 2), keepdim=True)*0.9
    d = dict(pt=torch.rand(n, 6, 21, 21, device='cuda')*50, feat=torch.randn(n, B.n_map, 21, 21, device='cuda'),
             off=torch.rand(n, 2, device='cuda') - .5, z=torch.rand(n, device='cuda')*.7, bgA=torch.rand(n, device='cuda')*20,
             valid=torch.ones(n, 21, 21, device='cuda'), g=g, f=torch.full((n, 6), 1/6, device='cuda'))
    with torch.no_grad():
        o = B(d)
    wg = (o['wt']*g[:, None]).sum((2, 3))
    assert torch.allclose(wg, torch.ones_like(wg), atol=1e-5)
    nll, _ = PI.nll_full(torch.rand(n, 6, device='cuda')*100, o['I'], o['L'])
    assert torch.isfinite(nll).all()


@cuda
@files
def test_patches_match_A_maps_and_A_frozen():
    import json
    from simcode.v1net.model import V1Net
    from simcode.v1net.sim6 import Sim6
    torch.backends.cudnn.deterministic = True
    cfg = json.loads((R/'run_base_v4.json').read_text())
    A = V1Net(**cfg['model']).cuda(); A.load_state_dict(torch.load(BASE)); A.eval()
    for p in A.parameters(): p.requires_grad_(False)
    sd0 = {k: v.clone() for k, v in A.state_dict().items()}
    S = Sim6(cfg['live'], 99, 4, size=64, halo=0, label_min=cfg['label_min'], photon_label='detected')
    sc = next(S.scenes(1)); fr = sc['frames'][:, 6:12].float()
    with torch.no_grad():
        ref = A(fr)
    out, head, feat = PI.a_maps(A, fr)
    assert torch.equal(out, ref)                                          # a_maps' A output = A.forward exactly
    r = PI.a_rows(out, 0.3)
    assert len(r['p']) > 10
    B = PI.PatchIntNet().cuda(); B.set_input_stats(head, feat)
    tmpl = PI.PSFTemplate(CALIB)
    M = B.maps(fr, head, feat)
    d = B.gather(M, r['b'], r['x'], r['y'], r['z'], r['bg'], tmpl)
    cx, cy = d['cx'], d['cy']; h = PI.PP//2
    # centre pixel of every patch = the map at (round y, round x); an off-centre pixel too (inside the image)
    assert torch.equal(d['pt'][:, :, h, h], fr[r['b'], :, cy, cx])
    assert torch.equal(d['feat'][:, :, h, h], M[r['b'], 6:, cy, cx])
    nh = (head - B.head_mu[None, :, None, None])/B.head_sd[None, :, None, None]
    assert torch.allclose(d['feat'][:, 6:6 + 11, h, h], nh[r['b'], :, cy, cx])
    ok = (cy >= 3) & (cx < 64 - 5)
    assert torch.equal(d['pt'][ok][:, :, h - 3, h + 5], fr[r['b'][ok], :, cy[ok] - 3, cx[ok] + 5])
    # p channel of the head = A's p (unit scale = the physical p), x channel: tanh offset (unit) = A's x - column index
    assert torch.allclose(head[:, 0], out[:, 0, 0])
    xi = torch.arange(64, device='cuda', dtype=torch.float32)
    assert torch.allclose(head[:, 1]*A.output_scale[1], out[:, 0, 1] - xi[None, None, :], atol=1e-5)
    # one training step of B: A unchanged, bit-identical output
    opt = torch.optim.AdamW(B.parameters(), lr=1e-3)
    o = B(d)
    loss, _ = PI.pint_loss(o, torch.rand_like(o['I'])*100, torch.rand_like(o['bg']) + 1)
    loss.backward(); opt.step()
    assert all(p.grad is None for p in A.parameters())
    assert all(torch.equal(sd0[k], v) for k, v in A.state_dict().items())
    with torch.no_grad():
        assert torch.equal(A(fr), ref)


def test_forward_subst_equals_solve_triangular():
    L = torch.tril(torch.randn(9, 6, 6, dtype=torch.float64)); L.diagonal(dim1=1, dim2=2).copy_(torch.rand(9, 6, dtype=torch.float64) + .5)
    e = torch.randn(9, 6, dtype=torch.float64)
    assert torch.allclose(PI.forward_subst(L, e), torch.linalg.solve_triangular(L, e[..., None], upper=False)[..., 0])


@cuda
@files
@pytest.mark.parametrize('pos', [(20.3, 17.8, 0.15), (46.7, 2.2, 0.4)])
def test_per_frame_templates_unbiased(pos):
    """a noiseless emitter rendered with a DIFFERENT PSF in every frame (here: the spline at six heights) + uniform bg, read out with the
    matching per-frame templates g_t [n, T, P, P]: w_t . g_t = 1 and I_t = N_t per frame."""
    tmpl = PI.PSFTemplate(CALIB)
    B = PI.PatchIntNet().cuda().eval(); _randomise_heads(B)
    n_t = torch.tensor([150., 40., 900., 0., 320., 2000.], device='cuda'); bg = 1.9
    zs = [pos[2] + 0.05*t for t in range(6)]
    fr = sum(_scene(tmpl, n_t*(torch.arange(6, device='cuda') == t).float(), 0., (pos[0], pos[1], zs[t])) for t in range(6)) + bg
    H, W = fr.shape[-2:]
    head = torch.randn(1, 11, H, W, device='cuda'); feat = torch.randn(1, 256, H, W, device='cuda')
    one = lambda v: torch.tensor([v], device='cuda', dtype=torch.float32)
    M = B.maps(fr, head, feat); b0 = torch.zeros(1, dtype=torch.long, device='cuda')
    d = B.gather(M, b0, one(pos[0]), one(pos[1]), one(pos[2]), one(6*bg), tmpl)
    d['f'] = torch.full((1, 6), 1/6, device='cuda')
    gt = torch.stack([tmpl(d['off'], one(z)) for z in zs], 1)*d['valid'][:, None]     # [1, 6, P, P]
    d['g'] = gt
    with torch.no_grad():
        o = B(d)
    wg = (o['wt']*gt).sum((2, 3))
    assert torch.allclose(wg, torch.ones_like(wg), atol=1e-5), wg
    assert float((o['I'][0] - n_t).abs().max()) < 1e-3*float(n_t.max()), (o['I'], n_t)
    # the single (wrong for 5 of 6 frames) template is biased: the test is sensitive to the per-frame templates
    d1 = dict(d, g=gt[:, 0])
    with torch.no_grad():
        assert float((B(d1)['I'][0] - n_t).abs().max()) > 1.


@cuda
def test_identical_per_frame_templates_reproduce_single():
    torch.manual_seed(3)
    B = PI.PatchIntNet().cuda().eval(); _randomise_heads(B)
    with torch.no_grad():
        B.out.weight.normal_(0, 0.05); B.out.bias.normal_(0, 0.05)
    n = 9
    g = torch.rand(n, 21, 21, device='cuda')**4; g = g/g.sum((1, 2), keepdim=True)*0.9
    d = dict(pt=torch.rand(n, 6, 21, 21, device='cuda')*50, feat=torch.randn(n, B.n_map, 21, 21, device='cuda'),
             off=torch.rand(n, 2, device='cuda') - .5, z=torch.rand(n, device='cuda')*.7, bgA=torch.rand(n, device='cuda')*20,
             valid=torch.ones(n, 21, 21, device='cuda'), g=g, f=torch.full((n, 6), 1/6, device='cuda'))
    with torch.no_grad():
        o1 = B(d); o6 = B(dict(d, g=g[:, None].repeat(1, 6, 1, 1).contiguous()))
    for k in ('I', 'L', 'bg', 'wt', 'I_lin'):
        assert torch.equal(o1[k], o6[k]), k


@cuda
@files
def test_per_angle_template_selects_angle():
    from simcode import psf as spsf
    t = PI.PSFTemplate(CALIB, mode='per_angle')
    off = torch.tensor([[0.2, -0.3], [-0.4, 0.1]], device='cuda'); z = torch.tensor([0.1, 0.5], device='cuda')
    ang = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 0, 1, 0, 1, 0]], device='cuda')
    g = t(off, z, ang)
    assert g.shape == (2, 6, 21, 21)
    for a in (0, 1):
        ref = t.render(spsf.calib_psf(CALIB, 41, angle=a, device='cuda', z_range=(0., 0.7)), torch.cat([off, z[:, None]], 1))
        for i in range(2):
            for f in range(6):
                if int(ang[i, f]) == a:
                    assert torch.equal(g[i, f], ref[i])
    with pytest.raises(ValueError):
        t(off, z)


def test_frame_fractions_sum_to_one():
    lv = torch.tensor([[1.0, 1.1, 0.9, 2.0, 2.2, 1.8], [3., 3., 3., 3., 3., 3.]])
    fr = lv[:, :, None, None]*torch.ones(2, 6, 32, 32)
    f = PI.frame_fractions(fr + 0.01*torch.randn(2, 6, 32, 32))
    assert torch.allclose(f.sum(1), torch.ones(2), atol=1e-6)
    assert torch.allclose(f, lv/lv.sum(1, keepdim=True), atol=2e-3)


@cuda
def test_per_frame_bg_start():
    B = PI.PatchIntNet().cuda().eval()
    n = 4
    f = torch.rand(n, 6, device='cuda') + .5; f = f/f.sum(1, keepdim=True)
    d = dict(pt=torch.rand(n, 6, 21, 21, device='cuda')*50, bgA=torch.rand(n, device='cuda')*20 + 1, f=f)
    bg0 = B.bg_start(d)
    assert torch.allclose(bg0, d['bgA'][:, None]*f) and torch.allclose(bg0.sum(1), d['bgA'], rtol=1e-5)     # split, not changed


@cuda
def test_gather_frame_fractions():
    B = PI.PatchIntNet().cuda()
    lv = torch.tensor([1.0, 1.1, 0.9, 2.0, 2.2, 1.8], device='cuda')
    fr = lv[None, :, None, None]*torch.ones(2, 6, 40, 40, device='cuda')
    M = B.maps(fr, torch.zeros(2, 11, 40, 40, device='cuda'), torch.zeros(2, 256, 40, 40, device='cuda'))
    class G:                      # a constant Gaussian template (no calibration needed)
        def __call__(self, off, z, angle=None):
            o = torch.arange(21., device='cuda') - 10
            return (torch.exp(-(o[:, None]**2 + o[None, :]**2)/2.)/6.3)[None].expand(len(off), 21, 21)
    b = torch.tensor([0, 1, 1], device='cuda'); x = torch.tensor([5., 20.3, 39.], device='cuda')
    d = B.gather(M, b, x, x, torch.zeros(3, device='cuda'), torch.ones(3, device='cuda')*12, G())
    assert torch.allclose(d['f'], (lv/lv.sum())[None].expand(3, 6))
