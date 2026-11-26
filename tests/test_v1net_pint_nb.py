"""Patch intensity network: neighbour-location channels (PatchIntNet nb_map) and the modulation-slope term (pint_loss w_slope):
  * default nets: no new channels, outputs bit-identical to 95623653; pint_loss without w_slope unchanged; jsolve_loss unchanged by the
    slope_term refactor (vs 95623653's joint_learned);
  * splat: sums (each detection contributes its values with weights summing to 1), the bilinear positions (centre of mass = position);
  * own emitter excluded: a lone detection's patch neighbour channels are 0, two detections see exactly the other's splat;
  * match_self finds each row's own entry;
  * the pipeline adapter (V1AltFront 'pint') passes the same channels as nb_inputs on its rows; the trainer's run_B as well;
  * the slope term = joint_learned.slope_term (per bin of the true window photons).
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


def _old(mod, rev='95623653'):
    try:
        src = subprocess.run(['git', '-C', str(ROOT), 'show', f'{rev}:simcode/v1net/{mod}.py'], capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip(f'git history {rev} not available')
    m = types.ModuleType(f'{mod}_old'); m.__dict__['__name__'] = f'{mod}_old'; m.__dict__['__package__'] = 'simcode.v1net'
    exec(compile(src, f'{mod}_old.py', 'exec'), m.__dict__)
    return m


@pytest.mark.parametrize('kw', [dict(), dict(joint=True, pos_refine=True), dict(joint=True, pos_refine=True, bg_frames=6)])
def test_default_bit_identical(kw):
    old = _old('patch_int')
    kw = dict(kw, bf16=False)
    torch.manual_seed(5); Bn = PI.PatchIntNet(**kw).eval()
    torch.manual_seed(5); Bo = old.PatchIntNet(**kw).eval()
    assert Bn.state_dict().keys() == Bo.state_dict().keys() and Bn.nnb == 0 and Bn.n_map == Bo.n_map
    Bo.load_state_dict(Bn.state_dict())
    _randomise(Bn); _randomise(Bo)
    fr, head, feat = _maps_inputs()
    bgt = torch.rand(2, 6, 40, 40)*4 + 1 if kw.get('bg_frames') else None
    Bn.set_input_stats(head, feat, bgt); Bo.set_input_stats(head, feat, bgt)
    k = _dets(); jk = dict(sxy=k['sxy'], p=k['p']) if kw.get('joint') else {}
    dn = Bn.gather(Bn.maps(fr, head, feat, bgt), k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    do = Bo.gather(Bo.maps(fr, head, feat, bgt), k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    assert all(torch.equal(dn[q], do[q]) for q in do)
    with torch.no_grad():
        on, oo = Bn(dn), Bo(do)
    assert all(torch.equal(on[q], oo[q]) for q in oo)
    Ig = torch.rand(len(k['b']), 6)*300; bgt_ = torch.rand(len(k['b']), 6) + 1
    pos = (torch.rand(len(k['b']), 2), torch.rand(len(k['b']), 2)) if kw.get('joint') else None
    assert torch.equal(PI.pint_loss(on, Ig, bgt_, 0.1, pos)[0], old.pint_loss(oo, Ig, bgt_, 0.1, pos)[0])


def test_jsolve_loss_unchanged_by_refactor():
    from simcode.v1net import joint_learned as JL
    old = _old('joint_learned')
    g = torch.Generator().manual_seed(3)
    n = 400
    Ig = torch.rand(n, 6, generator=g)*400 + 20
    I = Ig*(0.8 + 0.4*torch.rand(n, 6, generator=g)); L = torch.diag_embed(torch.rand(n, 6, generator=g)*20 + 5)
    o = dict(I=I, L=L)
    for ws, sb in ((0., None), (10., None), (10., [150, 400, 700, 1000, 1500])):
        a, pa = JL.jsolve_loss(o, Ig, w_slope=ws, slope_bins=sb)
        b, pb = old.jsolve_loss(o, Ig, w_slope=ws, slope_bins=sb)
        assert torch.equal(a, b) and pa == pb


def test_slope_term_in_pint_loss():
    from simcode.v1net import joint_learned as JL
    g = torch.Generator().manual_seed(4)
    n = 300
    Ig = torch.rand(n, 6, generator=g)*400 + 20
    o = dict(I=Ig*0.7 + 30, L=torch.diag_embed(torch.rand(n, 6, generator=g)*20 + 5), bg=torch.rand(n, 6, generator=g) + 1)
    bgt = torch.rand(n, 6, generator=g) + 1
    bins = [150, 400, 700, 1000, 1500]
    base, _ = PI.pint_loss(o, Ig, bgt)
    tot, parts = PI.pint_loss(o, Ig, bgt, w_slope=10., slope_bins=bins)
    st, sp = JL.slope_term(o['I'], Ig, 10., bins)
    torch.testing.assert_close(tot, base + st)
    assert st > 0 and any(k.startswith('slope_') for k in parts)
    # the slope per bin = the OLS slope of the estimated on the true fractions
    Nt = Ig.sum(1); k = (Nt >= 1500)
    fe = (o['I'][k]/o['I'][k].sum(1, keepdim=True)).ravel().numpy(); ft = (Ig[k]/Ig[k].sum(1, keepdim=True)).ravel().numpy()
    assert abs(parts['slope_1500'] - np.polyfit(ft, fe, 1)[0]) < 1e-4


def test_splat_sums_and_positions():
    b = torch.tensor([0, 0, 1]); x = torch.tensor([5.3, 10.0, 7.75]); y = torch.tensor([6.6, 3.2, 2.5])
    v = PI.nb_values(torch.tensor([0.9, 0.5, 1.0]), torch.tensor([300., 2000., 50.]), torch.tensor([0.1, 0.35, 0.7]))
    M = PI.neighbour_maps(b, x, y, v, 2, 16, 16)
    torch.testing.assert_close(M[0].sum((1, 2)), v[:2].sum(0)); torch.testing.assert_close(M[1].sum((1, 2)), v[2])
    yy, xx = torch.meshgrid(torch.arange(16.), torch.arange(16.), indexing='ij')
    m = M[1, 0]
    torch.testing.assert_close(torch.stack([(m*xx).sum()/m.sum(), (m*yy).sum()/m.sum()]), torch.tensor([7.75, 2.5]))
    torch.testing.assert_close(v[:, 1], torch.log1p(torch.tensor([300., 2000., 50.]))/PI.NB_LOGN)
    # a detection at the image edge: the corners outside are dropped (in the map and in own_splat alike)
    Me = PI.neighbour_maps(torch.tensor([0]), torch.tensor([15.4]), torch.tensor([-0.3]), v[:1], 1, 16, 16)
    os_ = PI.own_splat(torch.tensor([15.4]), torch.tensor([-0.3]), v[:1], torch.tensor([15]), torch.tensor([0]), 16, 16)
    torch.testing.assert_close(os_.sum((2, 3))[0], Me[0].sum((1, 2)))


def test_own_excluded():
    B = PI.PatchIntNet(nb_map=True, bf16=False).eval()
    assert B.nnb == 3 and B.n_map == 6 + 11 + 16 + 3
    fr, head, feat = _maps_inputs(Bn=2)
    B.set_input_stats(head, feat)
    nb = dict(b=torch.tensor([0, 0, 1]), x=torch.tensor([10.3, 14.6, 20.2]), y=torch.tensor([11.7, 12.1, 20.9]),
              z=torch.tensor([0.1, 0.3, 0.5]), p=torch.tensor([0.9, 0.6, 0.4]), N=torch.tensor([500., 800., 300.]))
    rows = {k: v.clone() for k, v in nb.items()}
    j = PI.match_self(rows, nb)
    assert j.tolist() == [0, 1, 2]
    nbm, own = PI.nb_inputs(nb, rows, 2, 40, 40)
    with pytest.raises(ValueError):
        B.maps(fr, head, feat)
    M = B.maps(fr, head, feat, nbm=nbm)
    with pytest.raises(ValueError):
        B.gather(M, rows['b'], rows['x'], rows['y'], rows['z'], rows['N'], Template())
    d = B.gather(M, rows['b'], rows['x'], rows['y'], rows['z'], rows['N'], Template(), nb_own=own)
    c = 6 + 11 + 16
    nbp = d['feat'][:, c:c + 3]
    assert nbp[2].abs().max() < 1e-6                                     # alone in its window: nothing left
    v = PI.nb_values(nb['p'], nb['N'], nb['z'])
    for i, o_ in ((0, 1), (1, 0)):                                       # each sees exactly the other's splat
        ref = PI.own_splat(nb['x'][o_:o_ + 1], nb['y'][o_:o_ + 1], v[o_:o_ + 1], d['cx'][i:i + 1], d['cy'][i:i + 1], 40, 40)[0]
        torch.testing.assert_close(nbp[i], ref, atol=1e-6, rtol=0)
        torch.testing.assert_close(nbp[i].sum((1, 2)), v[o_], atol=1e-6, rtol=0)
    # a row with no entry in the list (match -1): nothing subtracted
    r2 = dict(b=torch.tensor([1]), x=torch.tensor([21.0]), y=torch.tensor([21.0]))
    assert PI.match_self(r2, nb).tolist() == [-1]
    _, own2 = PI.nb_inputs(nb, r2, 2, 40, 40)
    assert own2[2].abs().max() == 0
    with torch.no_grad():
        o = B(d)
    assert o['I'].shape == (3, 6)


def test_run_B_and_front_pass_same_channels(tmp_path, monkeypatch):
    from simcode.processing.v1net_alt_front import V1AltFront
    from simcode.processing.v1net_front import V1_CAND_PMIN
    from simcode.v1net.train_pint import run_B
    from test_v1fix_front import Movie, cal
    monkeypatch.setattr(PI, 'PSFTemplate', Template)
    A, mk = _small_bg6()
    base = str(tmp_path/'v1net.pt'); torch.save(A.state_dict(), base)
    (tmp_path/'v1net.json').write_text(json.dumps(dict(stage='base', model=mk)))
    bk = dict(joint=True, pos_refine=True, n_feat=8, ch=8, nblk=2, n_proj=4, hidden=16, bg_frames=6, nb_map=True)
    B = PI.PatchIntNet(**bk); _randomise(B, 0.3)
    torch.save(B.state_dict(), tmp_path/'pint.pt')
    (tmp_path/'pint.json').write_text(json.dumps(dict(model=bk)))
    front = V1AltFront(base, dict(mode='pint', base=base, pint=str(tmp_path/'pint.pt'), psf='synthetic'), dev='cpu')
    seen = {}
    gather = front.B.gather

    def spy(M, b, x, y, z, bgA, tmpl, **kw):
        d = gather(M, b, x, y, z, bgA, tmpl, **kw); seen.update(M=M, d=d, b=b, x=x, y=y); return d
    monkeypatch.setattr(front.B, 'gather', spy)
    mv = Movie(n=6, H=16, W=16)
    mv.a = np.random.default_rng(7).uniform(1, 30, size=mv.a.shape).astype(np.float32)
    r, _ = front.run_chunk(mv, cal(), 0, 6, crop=(0, 0, 16), margin=0)
    n = len(seen['b']); assert n > 1
    # the front's neighbour channels = nb_inputs on A's own candidate rows of the window (p >= V1_CAND_PMIN), own entry excluded
    Bn, _, H, W = seen['M'].shape
    rA = PI.a_rows(PI.a_maps(front.A, seen['M'][:, :6])[0], V1_CAND_PMIN, model=front.A)
    assert len(rA['b']) == n
    nbm, own = PI.nb_inputs(rA, rA, Bn, H, W)
    c = 6 + 11 + 4 + 6
    torch.testing.assert_close(seen['M'][:, 12 + 11 + 4 + 6:12 + 11 + 4 + 6 + 3], nbm)
    from simcode.layers.blocks import extract_patches
    q = extract_patches(nbm, seen['b'], seen['d']['cy'], seen['d']['cx'], 21) - PI.own_splat(*own, seen['d']['cx'], seen['d']['cy'], H, W)
    torch.testing.assert_close(seen['d']['feat'][:, c:c + 3], q, atol=1e-6, rtol=0)
    # the trainer's run_B (prepare's neighbour list at the same p) builds the same channels
    out, head, feat = PI.a_maps(front.A, seen['M'][:, :6])
    sel = {k: rA[k] for k in ('b', 'x', 'y', 'z', 'bg', 'p', 'sx', 'sy')}
    sel.update(bgt=PI.a_bg_frames(front.A, out), angle=None, illum=None, nb={k: rA[k] for k in ('b', 'x', 'y', 'z', 'p', 'N')})
    sel['nb_self'] = PI.match_self(sel, sel['nb'])
    assert sel['nb_self'].tolist() == list(range(n))
    dfront = seen['d']; fr6 = seen['M'][:, :6].clone()
    seen.clear()
    with torch.no_grad():
        run_B(front.B, fr6, head, feat, sel, Template())
    torch.testing.assert_close(seen['d']['feat'][:, c:c + 3], dfront['feat'][:, c:c + 3], atol=1e-6, rtol=0)
