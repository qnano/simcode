"""Patch intensity network: frame-resolved shared per-frame features of the detection network (PatchIntNet shared_proj):
  * default nets (and the current per-frame-bg + neighbour + coupling nets): bit-identical to 893233df (weights, maps, outputs);
  * a_maps(..., shared=True): out / head / feat unchanged, sh = A.unet_shared per frame [B, T, C, H, W];
  * shapes; the projection is ONE 1 x 1 conv shared across frames, frame t's block depends only on frame t's features;
  * trainer (prepare / run_B) and pipeline adapter (V1AltFront 'pint') feed the same channels.
CPU."""
import json, os, subprocess, sys, types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simcode.v1net import patch_int as PI
from test_v1net_pint_bgt import Template, _randomise, _maps_inputs, _dets, _small_bg6

ROOT = Path(__file__).resolve().parents[1]


def _old(rev='893233df'):
    try:
        src = subprocess.run(['git', '-C', str(ROOT), 'show', f'{rev}:simcode/v1net/patch_int.py'], capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip(f'git history {rev} not available')
    m = types.ModuleType('pi_old'); m.__dict__['__name__'] = 'pi_old'; m.__dict__['__package__'] = 'simcode.v1net'
    exec(compile(src, 'pi_old.py', 'exec'), m.__dict__)
    return m


@pytest.mark.parametrize('kw', [dict(), dict(joint=True, pos_refine=True, bg_frames=6, nb_map=True, n_proj=64)])
def test_default_bit_identical(kw):
    old = _old()
    kw = dict(kw, bf16=False)
    torch.manual_seed(5); Bn = PI.PatchIntNet(**kw).eval()
    torch.manual_seed(5); Bo = old.PatchIntNet(**kw).eval()
    sn, so = Bn.state_dict(), Bo.state_dict()
    assert sn.keys() == so.keys() and all(torch.equal(sn[k], so[k]) for k in sn) and Bn.nsh == 0
    _randomise(Bn); _randomise(Bo)
    fr, head, feat = _maps_inputs()
    bgt = torch.rand(2, 6, 40, 40)*4 + 1 if kw.get('bg_frames') else None
    Bn.set_input_stats(head, feat, bgt); Bo.set_input_stats(head, feat, bgt)
    k = _dets(); jk = dict(sxy=k['sxy'], p=k['p']) if kw.get('joint') else {}
    nbm = None
    if kw.get('nb_map'):
        nb = dict(b=k['b'], x=k['x'], y=k['y'], z=k['z'], p=k['p'], N=k['bg']*20)
        nbm, own = PI.nb_inputs(nb, nb, 2, 40, 40); jk['nb_own'] = own
    a = (bgt, nbm) if kw.get('nb_map') else (bgt,)
    Mn, Mo = Bn.maps(fr, head, feat, *a), Bo.maps(fr, head, feat, *a)
    assert torch.equal(Mn, Mo)
    dn = Bn.gather(Mn, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    do = Bo.gather(Mo, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    with torch.no_grad():
        on, oo = Bn(dn), Bo(do)
    assert all(torch.equal(on[q], oo[q]) for q in oo)


def test_a_maps_shared():
    A, _ = _small_bg6()
    fr = torch.rand(2, 6, 24, 24)*30 + 5
    o0 = PI.a_maps(A, fr)
    o1 = PI.a_maps(A, fr, shared=True)
    assert len(o0) == 3 and len(o1) == 4
    for a, b in zip(o0, o1[:3]):
        assert torch.equal(a, b)
    sh = o1[3]
    with torch.no_grad():
        ref = A.unet_shared(A.prepare_input(fr).reshape(12, 1, 24, 24)).reshape(2, 6, -1, 24, 24)
    assert torch.equal(sh, ref) and sh.shape[:2] == (2, 6)


def test_shapes_and_frame_alignment():
    torch.manual_seed(2)
    B = PI.PatchIntNet(joint=True, pos_refine=True, bg_frames=6, nb_map=True, n_proj=64, shared_proj=8, n_shared=48, bf16=False).eval()
    assert B.nsh == 48 and B.n_map == 6 + 11 + 64 + 48 + 6 + 3 and B.cin.in_channels == B.n_map + 4
    assert B.proj_sh.weight.shape == (8, 48, 1, 1)
    fr, head, feat = _maps_inputs()
    bgt = torch.rand(2, 6, 40, 40)*4 + 1
    sh = torch.randn(2, 6, 48, 40, 40)
    with pytest.raises(ValueError):
        B.set_input_stats(head, feat, bgt)
    B.set_input_stats(head, feat, bgt, sh)
    torch.testing.assert_close(B.sh_mu, sh.mean((0, 1, 3, 4)))
    k = _dets()
    nb = dict(b=k['b'], x=k['x'], y=k['y'], z=k['z'], p=k['p'], N=k['bg']*20)
    nbm, own = PI.nb_inputs(nb, nb, 2, 40, 40)
    with pytest.raises(ValueError):
        B.maps(fr, head, feat, bgt, nbm)
    M = B.maps(fr, head, feat, bgt, nbm, sh)
    assert M.shape == (2, 6 + B.n_map + 6, 40, 40)
    c0 = 12 + 11 + 64
    blk = M[:, c0:c0 + 48].reshape(2, 6, 8, 40, 40)
    z = (sh - B.sh_mu[None, None, :, None, None])/B.sh_sd[None, None, :, None, None]
    for t in range(6):     # frame t's block = the shared projection of frame t's features
        torch.testing.assert_close(blk[:, t], B.proj_sh(z[:, t]))
    sh2 = sh.clone(); sh2[:, 3] += 1.
    blk2 = B.maps(fr, head, feat, bgt, nbm, sh2)[:, c0:c0 + 48].reshape(2, 6, 8, 40, 40)
    ch = [(blk2[:, t] - blk[:, t]).abs().max() > 0 for t in range(6)]
    assert ch == [False, False, False, True, False, False]
    # the neighbour channels stay in place (after the shared block and the standardised bg), own entry excluded
    d = B.gather(M, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), sxy=k['sxy'], p=k['p'], nb_own=own)
    j = 6 + 11 + 64 + 48 + 6
    from simcode.layers.blocks import extract_patches
    ref = extract_patches(nbm, k['b'], d['cy'], d['cx'], 21) - PI.own_splat(*own, d['cx'], d['cy'], 40, 40)
    torch.testing.assert_close(d['feat'][:, j:j + 3], ref, atol=1e-6, rtol=0)
    torch.testing.assert_close(d['bgp'], extract_patches(bgt, k['b'], d['cy'], d['cx'], 21))
    _randomise(B)
    with torch.no_grad():
        o = B(d)
    assert o['I'].shape == (len(k['b']), 6)
    o = B(d); o['I'].sum().backward()
    assert B.proj_sh.weight.grad is not None and B.proj_sh.weight.grad.abs().sum() > 0


def test_trainer_and_front_same_channels(tmp_path, monkeypatch):
    from simcode.processing.v1net_alt_front import V1AltFront
    from simcode.processing.v1net_front import V1_CAND_PMIN
    from simcode.v1net.train_pint import run_B
    from test_v1fix_front import Movie, cal
    monkeypatch.setattr(PI, 'PSFTemplate', Template)
    A, mk = _small_bg6()
    base = str(tmp_path/'v1net.pt'); torch.save(A.state_dict(), base)
    (tmp_path/'v1net.json').write_text(json.dumps(dict(stage='base', model=mk)))
    nsh = list(mk['unet_shared_features'])[0]
    bk = dict(joint=True, pos_refine=True, n_feat=8, ch=8, nblk=2, n_proj=4, hidden=16, bg_frames=6, nb_map=True, shared_proj=2, n_shared=nsh)
    B = PI.PatchIntNet(**bk); _randomise(B, 0.3)
    torch.save(B.state_dict(), tmp_path/'pint.pt')
    (tmp_path/'pint.json').write_text(json.dumps(dict(model=bk)))
    front = V1AltFront(base, dict(mode='pint', base=base, pint=str(tmp_path/'pint.pt'), psf='synthetic'), dev='cpu')
    seen = {}
    gather = front.B.gather

    def spy(M, *a, **kw):
        seen['M'] = M; seen['d'] = gather(M, *a, **kw); return seen['d']
    monkeypatch.setattr(front.B, 'gather', spy)
    mv = Movie(n=6, H=16, W=16)
    mv.a = np.random.default_rng(7).uniform(1, 30, size=mv.a.shape).astype(np.float32)
    front.run_chunk(mv, cal(), 0, 6, crop=(0, 0, 16), margin=0)
    Mf, df = seen['M'], seen['d']
    fr6 = Mf[:, :6].clone()
    out, head, feat, sh = PI.a_maps(front.A, fr6, shared=True)
    rA = PI.a_rows(out, V1_CAND_PMIN, model=front.A)
    sel = {k: rA[k] for k in ('b', 'x', 'y', 'z', 'bg', 'p', 'sx', 'sy')}
    sel.update(bgt=PI.a_bg_frames(front.A, out), sh=sh, angle=None, illum=None, nb={k: rA[k] for k in ('b', 'x', 'y', 'z', 'p', 'N')})
    sel['nb_self'] = PI.match_self(sel, sel['nb'])
    seen.clear()
    with torch.no_grad():
        run_B(front.B, fr6, head, feat, sel, Template())
    torch.testing.assert_close(seen['M'], Mf, atol=1e-6, rtol=0)
    torch.testing.assert_close(seen['d']['feat'], df['feat'], atol=1e-6, rtol=0)
    sel['sh'] = None
    with pytest.raises(ValueError):
        run_B(front.B, fr6, head, feat, sel, Template())
