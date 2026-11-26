"""PatchIntNet on a bg_frames = 6 base (A's per-frame background maps; simcode.v1net.patch_int module doc):
  * the old path is untouched: a default (bg_frames 1) net has no new buffers / channels and gives bit-identical outputs to 9285739d
    (plain and joint + pos_refine nets, same initial weights);
  * shapes of the per-frame-bg path (maps / gather / forward), the missing-bgt error;
  * bg0_t = A's per-frame bg at the emitter: per-frame constant synthetic maps -> bg0_t = the levels exactly (and bg_t = bg0_t at zero
    init); a non-flat map -> the PSF-weighted patch mean; on a real bg_frames = 6 V1Net (small, random) the pipeline helper and the
    trainer's run_B read A's own maps (joint_learned.a_bg_frames);
  * pass 2 from a bg_frames 6 pass-1 net: identical outputs at step 0;
  * the pass-1 front (V1AltFront mode 'pint') passes A's per-frame maps to B.
CPU."""
import json, os, subprocess, sys, types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simcode.v1net import patch_int as PI

ROOT = Path(__file__).resolve().parents[1]


def _old_module(rev='9285739d'):
    try:
        src = subprocess.run(['git', '-C', str(ROOT), 'show', f'{rev}:simcode/v1net/patch_int.py'], capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip(f'git history {rev} not available')
    m = types.ModuleType('patch_int_old'); m.__dict__['__name__'] = 'patch_int_old'
    exec(compile(src, 'patch_int_old.py', 'exec'), m.__dict__)
    return m


def _randomise(B, s=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in [B.wmap[-1], B.dmap[-1], B.out] + ([B.out_j] if B.joint else []):
            m.weight.copy_(torch.randn(m.weight.shape, generator=g)*s); m.bias.copy_(torch.randn(m.bias.shape, generator=g)*s)


def _maps_inputs(Bn=2, H=40, W=40, seed=0, n_feat=256):
    g = torch.Generator().manual_seed(seed)
    fr = torch.rand(Bn, 6, H, W, generator=g)*40 + 2
    head = torch.randn(Bn, 11, H, W, generator=g); feat = torch.randn(Bn, n_feat, H, W, generator=g)
    return fr, head, feat


def _dets(n=7, Bn=2, H=40, W=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, Bn, (n,), generator=g)
    x = torch.rand(n, generator=g)*(W - 4) + 2; y = torch.rand(n, generator=g)*(H - 4) + 2
    return dict(b=b, x=x, y=y, z=torch.rand(n, generator=g)*.6, bg=torch.rand(n, generator=g)*30 + 5,
                sxy=torch.rand(n, 2, generator=g)*.2 + .05, p=torch.rand(n, generator=g))


class Template:
    """smooth anisotropic Gaussian template (no calibration file needed)."""
    P = 21

    def __init__(self, *a, **k):
        pass

    def __call__(self, off, z, angle=None):
        a = torch.arange(self.P) - self.P//2
        x = a[None, None, :] - off[:, 0, None, None]; y = a[None, :, None] - off[:, 1, None, None]
        g = (-.5*((x/1.2)**2 + (y/1.3)**2)).exp()
        return g/g.sum((1, 2), keepdim=True)*0.9


@pytest.mark.parametrize('joint', [False, True])
def test_default_path_bit_identical_to_9285739d(joint):
    old = _old_module()
    kw = dict(joint=joint, pos_refine=joint, bf16=False)
    torch.manual_seed(5); Bn = PI.PatchIntNet(**kw).eval()
    torch.manual_seed(5); Bo = old.PatchIntNet(**kw).eval()
    sn, so = Bn.state_dict(), Bo.state_dict()
    assert sn.keys() == so.keys() and all(torch.equal(sn[k], so[k]) for k in sn)       # no new buffers, same initial weights
    assert Bn.nbg == 0 and Bn.n_map == Bo.n_map
    _randomise(Bn); _randomise(Bo)
    fr, head, feat = _maps_inputs()
    Bn.set_input_stats(head, feat); Bo.set_input_stats(head, feat)
    k = _dets(); jk = dict(sxy=k['sxy'], p=k['p']) if joint else {}
    Mn, Mo = Bn.maps(fr, head, feat), Bo.maps(fr, head, feat)
    assert torch.equal(Mn, Mo)
    dn = Bn.gather(Mn, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    do = Bo.gather(Mo, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    assert dn.keys() == do.keys() and all(torch.equal(dn[q], do[q]) for q in dn)
    with torch.no_grad():
        on, oo = Bn(dn), Bo(do)
    assert on.keys() == oo.keys() and all(torch.equal(on[q], oo[q]) for q in on)


def test_bgt_path_shapes_and_missing_maps():
    torch.manual_seed(2)
    B = PI.PatchIntNet(joint=True, pos_refine=True, bg_frames=6, bf16=False).eval()
    assert B.nbg == 6 and B.n_map == 6 + 11 + 16 + 6 and B.cin.in_channels == B.n_map + 4
    assert {'bgt_mu', 'bgt_sd'} <= set(B.state_dict())
    fr, head, feat = _maps_inputs()
    bgt = torch.rand(2, 6, 40, 40)*5 + 1
    with pytest.raises(ValueError):
        B.set_input_stats(head, feat)
    B.set_input_stats(head, feat, bgt)
    torch.testing.assert_close(B.bgt_mu, bgt.mean((0, 2, 3)))
    with pytest.raises(ValueError):
        B.maps(fr, head, feat)
    M = B.maps(fr, head, feat, bgt)
    assert M.shape == (2, 6 + B.n_map + 6, 40, 40)
    torch.testing.assert_close(M[:, -6:], bgt)                                          # raw maps last
    torch.testing.assert_close(M[:, -12:-6], (bgt - B.bgt_mu[None, :, None, None])/B.bgt_sd[None, :, None, None])
    k = _dets()
    d = B.gather(M, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), sxy=k['sxy'], p=k['p'])
    n = len(k['b'])
    assert d['feat'].shape == (n, B.n_map, 21, 21) and d['bgp'].shape == (n, 6, 21, 21) and d['pt'].shape == (n, 6, 21, 21)
    _randomise(B)
    with torch.no_grad():
        o = B(d)
    assert o['I'].shape == (n, 6) and o['L'].shape == (n, 6, 6) and o['C'].shape == (n, 6, 2) and o['bg'].shape == (n, 6)
    with pytest.raises(ValueError):
        PI.PatchIntNet(bg_frames=3)


def test_bg0_is_A_per_frame_bg():
    torch.manual_seed(2)
    B = PI.PatchIntNet(bg_frames=6, bf16=False).eval()          # zero-initialised outputs: bg_t = bg0_t
    fr, head, feat = _maps_inputs()
    lev = torch.tensor([[1., 2., 3., 4., 5., 6.], [0.5, 9., 0.7, 3., 2.2, 11.]])
    bgt = lev[:, :, None, None].expand(2, 6, 40, 40).clone()
    B.set_input_stats(head, feat, bgt + torch.rand(bgt.shape))
    k = _dets()
    k['x'][0], k['y'][0] = 0.3, 39.2                                                     # a patch partly outside the FOV
    d = B.gather(B.maps(fr, head, feat, bgt), k['b'], k['x'], k['y'], k['z'], k['bg'], Template())
    with torch.no_grad():
        bg0 = B.bg_start(d); o = B(d)
    torch.testing.assert_close(bg0, lev[k['b']], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(o['bg'], bg0, rtol=0, atol=0)
    # non-flat map: bg0_t = the PSF-weighted (valid-masked template) mean of the map over the patch, = an explicit crop
    bgt2 = bgt*(1 + 0.02*torch.arange(40.)[None, None, None, :]) + torch.rand(2, 6, 40, 40)
    d2 = B.gather(B.maps(fr, head, feat, bgt2), k['b'], k['x'], k['y'], k['z'], k['bg'], Template())
    bg02 = B.bg_start(d2)
    pad = torch.nn.functional.pad(bgt2, (10, 10, 10, 10))
    for i in range(len(k['b'])):
        cx, cy = int(d2['cx'][i]), int(d2['cy'][i])
        crop = pad[k['b'][i], :, cy:cy + 21, cx:cx + 21]
        g = d2['g'][i]
        torch.testing.assert_close(bg02[i], (g*crop).sum((1, 2))/g.sum(), rtol=1e-5, atol=1e-5)


def _small_bg6():
    from simcode.v1net.model import V1Net
    from test_v1net_gmmcov import SMALL
    mk = dict(SMALL, bg_frames=6)
    torch.manual_seed(17)
    A = V1Net(**mk).eval()
    with torch.no_grad():
        A.output_heads_layer_main[-1].bias[0] = 1.
    return A, mk


def test_pipeline_helper_and_run_B_read_A_maps(monkeypatch):
    from simcode.v1net import joint_learned as JL
    from simcode.v1net.train_pint import run_B
    A, _ = _small_bg6()
    fr = torch.rand(2, 6, 32, 32)*30 + 5
    out, head, feat = PI.a_maps(A, fr)
    bgt = JL.a_bg_frames(A, out)
    assert bgt.shape == (2, 6, 32, 32)
    torch.testing.assert_close(PI.a_bg_frames(A, out), bgt, rtol=0, atol=0)
    B = PI.PatchIntNet(bg_frames=6, n_feat=8, ch=8, nblk=2, n_proj=4, hidden=16, bf16=False).eval()
    B.set_input_stats(head, feat, bgt)
    seen = {}
    fwd = B.forward

    def spy(d):
        seen['d'] = d; return fwd(d)
    monkeypatch.setattr(B, 'forward', spy)
    r, o, _ = PI.apply(A, B, Template(), fr, p_min=0.3)
    assert len(r['b']) > 0
    torch.testing.assert_close(seen['d']['bgp'], B.gather(B.maps(fr, head, feat, bgt), r['b'], r['x'], r['y'], r['z'], r['bg'], Template())['bgp'])
    sel = {q: r[q] for q in ('b', 'x', 'y', 'z', 'bg', 'p', 'sx', 'sy')}
    sel.update(bgt=bgt, angle=None, illum=None)
    with torch.no_grad():
        o2 = run_B(B, fr, head, feat, sel, Template())
    torch.testing.assert_close(o2['I'], o['I']); torch.testing.assert_close(o2['bg0'], o2['bg'])
    with pytest.raises(ValueError):
        B.maps(fr, head, feat)


def test_pass2_step0_equal_bg6():
    torch.manual_seed(3)
    B1 = PI.PatchIntNet(joint=True, pos_refine=True, bg_frames=6, bf16=False).eval(); _randomise(B1)
    fr, head, feat = _maps_inputs()
    bgt = torch.rand(2, 6, 40, 40)*5 + 1
    B1.set_input_stats(head, feat, bgt)
    B2 = PI.PatchIntNet(joint=True, pos_refine=True, bg_frames=6, bf16=False, illum=True).eval()
    assert B2.load_pass1(B1.state_dict()).missing_keys == ['cin_il.weight']
    k = _dets()
    il = torch.randn(2, 12, 40, 40)
    d = lambda Bx: Bx.gather(Bx.maps(fr, head, feat, bgt), k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), illum=il, sxy=k['sxy'], p=k['p'])
    with torch.no_grad():
        o1, o2 = B1(d(B1)), B2(d(B2))
    for q in o1:
        assert torch.equal(o1[q], o2[q]), q


def test_front_passes_A_maps(tmp_path, monkeypatch):
    from simcode.processing.v1net_alt_front import V1AltFront
    from simcode.v1net import joint_learned as JL
    from test_v1fix_front import Movie, cal
    monkeypatch.setattr(PI, 'PSFTemplate', Template)
    A, mk = _small_bg6()
    base = str(tmp_path/'v1net.pt'); torch.save(A.state_dict(), base)
    (tmp_path/'v1net.json').write_text(json.dumps(dict(stage='base', model=mk)))
    bk = dict(joint=True, pos_refine=True, n_feat=8, ch=8, nblk=2, n_proj=4, hidden=16, bg_frames=6)
    B = PI.PatchIntNet(**bk); _randomise(B, 0.3)
    torch.save(B.state_dict(), tmp_path/'pint.pt')
    (tmp_path/'pint.json').write_text(json.dumps(dict(model=bk)))
    front = V1AltFront(base, dict(mode='pint', base=base, pint=str(tmp_path/'pint.pt'), psf='synthetic'), dev='cpu')
    seen = {}
    maps = front.B.maps

    def spy(frames, head, feat, bgt=None, nbm=None):
        seen['bgt'] = bgt; seen['frames'] = frames; return maps(frames, head, feat, bgt, nbm)
    monkeypatch.setattr(front.B, 'maps', spy)
    mv = Movie(n=6, H=16, W=16)
    mv.a = np.random.default_rng(7).uniform(1, 30, size=mv.a.shape).astype(np.float32)
    r, _ = front.run_chunk(mv, cal(), 0, 6, crop=(0, 0, 16), margin=0)
    assert len(r['x']) > 0 and seen['bgt'] is not None
    out, _, _ = PI.a_maps(front.A, seen['frames'])
    torch.testing.assert_close(seen['bgt'], JL.a_bg_frames(front.A, out))
