"""Patch intensity network: fixed per-frame background (learn_bg=False) and the correlated lateral prior of a full-covariance
detection network (prior_cov=True; V1AltFront C conversion to the rows' calibrated prior):
  * default nets (and the p1v5 recipe: coupling + pos_refine + per-frame bg + neighbours + shared features): bit-identical to 13f22f25;
  * learn_bg=False: bg_t = bg_start exactly, no bg loss term (w_bg 0), the trainer's w_bg -> 0;
  * prior_cov: the joint NLL = the explicit (T + 2)-dim Gaussian NLL with L_J = [[L_xy, 0], [C, L]]; a diagonal L_xy = the per-axis prior;
  * coupling_to_rows: I + C_B z_B = I + C_rows z_rows for any lateral error (full / diag training prior, calibrated full / diag rows);
  * V1AltFront 'pint' on a synthetic full-covariance detection network (sigma_scale on sx / sy rescales its covariance): the rows' C is
    the converted one, the solve (solve.solve_inputs) reads it as Cj with sp = cholesky(cov_xyz[:2, :2]);
  * trainer: model_kwargs sets prior_cov on a full-covariance base, run_B passes the Cholesky of A's raw xy covariance.
CPU."""
import json, os, sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simcode.v1net import patch_int as PI
from test_v1net_pint_bgt import Template, _randomise, _maps_inputs, _dets
from test_v1net_pint_sh import _old


def _lxy(n, seed=3, rho=0.6):
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(n, 2, generator=g)*.2 + .05
    r = (torch.rand(n, generator=g)*2 - 1)*rho
    L = torch.zeros(n, 2, 2)
    L[:, 0, 0] = s[:, 0]; L[:, 1, 0] = r*s[:, 1]; L[:, 1, 1] = (1 - r*r).sqrt()*s[:, 1]
    return L


@pytest.mark.parametrize('kw', [dict(), dict(joint=True, pos_refine=True, bg_frames=6, nb_map=True, n_proj=64, shared_proj=8, n_shared=12)])
def test_default_bit_identical(kw):
    old = _old('13f22f25')
    kw = dict(kw, bf16=False)
    torch.manual_seed(5); Bn = PI.PatchIntNet(**kw).eval()
    torch.manual_seed(5); Bo = old.PatchIntNet(**kw).eval()
    sn, so = Bn.state_dict(), Bo.state_dict()
    assert sn.keys() == so.keys() and all(torch.equal(sn[k], so[k]) for k in sn)
    assert Bn.learn_bg and not Bn.prior_cov
    _randomise(Bn); _randomise(Bo)
    fr, head, feat = _maps_inputs()
    bgt = torch.rand(2, 6, 40, 40)*4 + 1 if kw.get('bg_frames') else None
    sh = torch.randn(2, 6, 12, 40, 40) if kw.get('shared_proj') else None
    Bn.set_input_stats(head, feat, bgt, sh); Bo.set_input_stats(head, feat, bgt, sh)
    k = _dets(); jk = dict(sxy=k['sxy'], p=k['p']) if kw.get('joint') else {}
    nbm = None
    if kw.get('nb_map'):
        nb = dict(b=k['b'], x=k['x'], y=k['y'], z=k['z'], p=k['p'], N=k['bg']*20)
        nbm, own = PI.nb_inputs(nb, nb, 2, 40, 40); jk['nb_own'] = own
    Mn, Mo = Bn.maps(fr, head, feat, bgt, nbm, sh), Bo.maps(fr, head, feat, bgt, nbm, sh)
    assert torch.equal(Mn, Mo)
    dn = Bn.gather(Mn, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    do = Bo.gather(Mo, k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    on, oo = Bn(dn), Bo(do)
    assert set(on) == set(oo) and all(torch.equal(on[q], oo[q]) for q in oo)
    Ig = torch.rand(len(k['b']), 6)*300; bgi = torch.rand(len(k['b']), 6) + 1
    pos = (torch.stack([k['x'], k['y']], 1) + .03, torch.stack([k['x'], k['y']], 1)) if kw.get('joint') else None
    ln, lo = PI.pint_loss(on, Ig, bgi, 0.1, pos, 10., [150, 400], 2)[0], old.pint_loss(oo, Ig, bgi, 0.1, pos, 10., [150, 400], 2)[0]
    assert torch.equal(ln, lo)
    ln.backward(); lo.backward()
    gn, go = dict(Bn.named_parameters()), dict(Bo.named_parameters())
    for q in go:          # (CPU conv backward is not run-to-run deterministic at ~1e-7: close, not equal)
        if go[q].grad is not None:
            torch.testing.assert_close(gn[q].grad, go[q].grad, rtol=1e-5, atol=1e-5)


def _net_and_batch(seed=5, **kw):
    kw = dict(dict(joint=True, bg_frames=6, n_proj=8, ch=8, nblk=2, hidden=16, bf16=False), **kw)
    torch.manual_seed(seed); B = PI.PatchIntNet(**kw).eval(); _randomise(B, 0.3)
    fr, head, feat = _maps_inputs()
    bgt = torch.rand(2, 6, 40, 40)*4 + 1
    B.set_input_stats(head, feat, bgt)
    k = _dets()
    jk = dict(sxy=k['sxy'], p=k['p'])
    if B.prior_cov:
        jk['lxy'] = _lxy(len(k['b']))
    d = B.gather(B.maps(fr, head, feat, bgt), k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), **jk)
    return B, d, k


def test_learn_bg_off():
    Bl, dl, k = _net_and_batch()
    Bf, df, _ = _net_and_batch(learn_bg=False)
    assert Bf.state_dict().keys() == Bl.state_dict().keys()            # same layers (the bg columns stay, unused)
    of = Bf(df)
    assert torch.equal(of['bg'], Bf.bg_start(df))
    ol = Bl(dl)
    assert not torch.equal(ol['bg'], Bl.bg_start(dl))                 # the learned correction is active by default
    n = len(k['b']); Ig = torch.rand(n, 6)*300; bgi = torch.rand(n, 6) + 1
    pos = (torch.stack([k['x'], k['y']], 1) + .03, torch.stack([k['x'], k['y']], 1))
    l0, p0 = PI.pint_loss(of, Ig, bgi, 0., pos)
    torch.testing.assert_close(l0, torch.tensor(p0['nll']/6 + p0['nll_p']), rtol=1e-6, atol=1e-6)
    assert p0['bg'] > 0                                                 # the bg error is still reported
    l0.backward()
    nt = Bf.nt
    assert Bf.out.bias.grad[6 + nt:].abs().max() == 0                  # no gradient into the unused correction


def test_trainer_w_bg_zero_when_fixed(monkeypatch):
    """main() uses w_bg = 0 for a learn_bg=False net: checked on the source (the trainer needs the live scenes)."""
    import inspect
    from simcode.v1net import train_pint as TP
    src = inspect.getsource(TP.main)
    assert "w_bg = cfg['w_bg'] if B.learn_bg else 0." in src and "PI.pint_loss(o, tgt['Ni'], tgt['bgi'], w_bg," in src


def _explicit_joint(Ig, I, L, C, lxy, dxy):
    n, T = I.shape
    K = torch.zeros(n, T + 2, T + 2)
    K[:, :2, :2] = lxy; K[:, 2:, :2] = C; K[:, 2:, 2:] = L
    e = torch.cat([dxy, Ig - I], 1)
    z = torch.linalg.solve_triangular(K, e[..., None], upper=False)[..., 0]
    return 0.5*(z**2).sum(1) + K.diagonal(dim1=1, dim2=2).abs().log().sum(1)


def test_prior_cov_joint_nll_explicit():
    B, d, k = _net_and_batch(prior_cov=True)
    with torch.no_grad():
        B.out_j.weight.normal_(0, .3); B.out_j.bias.normal_(0, .3)
    o = B(d)
    assert torch.equal(o['lxy'], d['lxy']) and o['C'].abs().max() > 0
    n = len(k['b']); g = torch.Generator().manual_seed(9)
    xy = torch.stack([k['x'], k['y']], 1); dxy = torch.randn(n, 2, generator=g)*.1; Ig = torch.rand(n, 6, generator=g)*300
    dxy = (xy + dxy) - xy                       # the float32 difference prior_z sees
    zp = PI.prior_z(o, xy + dxy, xy)
    torch.testing.assert_close(zp, torch.linalg.solve_triangular(d['lxy'], dxy[..., None], upper=False)[..., 0])
    got = PI.nll_joint(Ig, o['I'], o['L'], o['C'], zp)[0] + PI.nll_prior(o, zp) + torch.log((Ig.sum(1)/6 + 30).sqrt())*6
    torch.testing.assert_close(got, _explicit_joint(Ig, o['I'], o['L'], o['C'], d['lxy'], dxy), rtol=1e-5, atol=1e-4)
    # a diagonal L_xy = the per-axis prior exactly
    od = dict(o, lxy=torch.diag_embed(o['lsxy'].exp()))
    op = {q: v for q, v in o.items() if q != 'lxy'}
    torch.testing.assert_close(PI.prior_z(od, xy + dxy, xy), PI.prior_z(op, xy + dxy, xy))
    torch.testing.assert_close(PI.nll_prior(od, zp), PI.nll_prior(op, zp))
    # rho_xy is an input: a different correlation changes the output
    d2 = dict(d, lxy=_lxy(n, seed=4))
    assert not torch.equal(B(d2)['I'], o['I'])


def test_prior_cov_options():
    with pytest.raises(ValueError):
        PI.PatchIntNet(prior_cov=True)
    with pytest.raises(ValueError):
        PI.PatchIntNet(joint=True, pos_refine=True, prior_cov=True)
    B = PI.PatchIntNet(joint=True, prior_cov=True, n_proj=8, ch=8, nblk=2, hidden=16, bf16=False)
    assert B.mlp[0].in_features == PI.PatchIntNet(joint=True, n_proj=8, ch=8, nblk=2, hidden=16).mlp[0].in_features + 1
    fr, head, feat = _maps_inputs(); B.set_input_stats(head, feat); k = _dets()
    with pytest.raises(ValueError):
        B.gather(B.maps(fr, head, feat), k['b'], k['x'], k['y'], k['z'], k['bg'], Template(), sxy=k['sxy'], p=k['p'])
    with pytest.raises(ValueError):
        PI.raw_lxy(dict(sx=k['sxy'][:, 0]))


def _cov3(lxy, seed=5):
    g = torch.Generator().manual_seed(seed)
    n = len(lxy); L = torch.zeros(n, 3, 3); L[:, :2, :2] = lxy
    L[:, 2, :2] = torch.randn(n, 2, generator=g)*.05; L[:, 2, 2] = torch.rand(n, generator=g)*.1 + .05
    return L @ L.mT


@pytest.mark.parametrize('prior_cov', [False, True])
@pytest.mark.parametrize('rows_cov', [False, True])
def test_coupling_to_rows_invariant(prior_cov, rows_cov):
    from simcode.processing.v1net_alt_front import coupling_to_rows
    from simcode.solve import solve as SV
    n = 9; g = torch.Generator().manual_seed(2)
    raw = _lxy(n, 3); cal = _lxy(n, 7)
    d_raw = dict(cov_xyz=_cov3(raw), sx=raw[:, 0, 0], sy=(raw[:, 1]**2).sum(1).sqrt())
    if rows_cov:
        d = dict(cov_xyz=_cov3(cal, 8), sx=cal[:, 0, 0], sy=(cal[:, 1]**2).sum(1).sqrt())
    else:
        d = dict(sx=d_raw['sx']*1.3, sy=d_raw['sy']*.8)
    CB = torch.randn(n, 6, 2, generator=g)*20
    Cr = coupling_to_rows(CB, d, d_raw, prior_cov)
    dxy = torch.randn(n, 2, generator=g)*.1
    SB = raw if prior_cov else torch.diag_embed(torch.stack([d_raw['sx'], d_raw['sy']], 1))
    zB = torch.linalg.solve_triangular(SB, dxy[..., None], upper=False)[..., 0]
    sp = torch.linalg.cholesky(d['cov_xyz'][:, :2, :2]) if rows_cov else torch.stack([d['sx'], d['sy']], 1)
    zr, _ = SV.prior_terms(dxy, Cr, SV.prior_whitener(sp))               # the solve's own whitening of the lateral error
    torch.testing.assert_close((Cr*zr[:, None]).sum(-1), (CB*zB[:, None]).sum(-1), rtol=1e-4, atol=1e-3)
    if not prior_cov and not rows_cov:                                   # = the per-axis rescale of the diagonal path
        torch.testing.assert_close(Cr, CB*torch.tensor([1.3, .8])[None, None], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('prior_cov', [True, False])
def test_front_full_cov_rows_and_solve(tmp_path, monkeypatch, prior_cov):
    from simcode.processing.v1net_alt_front import V1AltFront
    from simcode.v1net.model import V1Net
    from simcode.solve import solve as SV
    from test_v1net_gmmcov import SMALL
    from test_v1fix_front import Movie, cal
    monkeypatch.setattr(PI, 'PSFTemplate', Template)
    torch.manual_seed(17)
    mkA = dict(SMALL, cov='full_xyz')
    A = V1Net(**mkA)
    with torch.no_grad():
        A.output_heads_layer_main[-1].bias[0] = 1.
        A.cov_head.bias.copy_(torch.tensor([.5, -.3, .2]))                          # non-zero correlations
    base = str(tmp_path/'v1net.pt'); torch.save(A.state_dict(), base)
    (tmp_path/'v1net.json').write_text(json.dumps(dict(stage='base', model=mkA)))
    mk = dict(joint=True, n_feat=8, ch=8, nblk=2, n_proj=4, hidden=16, prior_cov=prior_cov)
    B = PI.PatchIntNet(**mk); _randomise(B, 0.3)
    torch.save(B.state_dict(), tmp_path/'pint.pt')
    (tmp_path/'pint.json').write_text(json.dumps(dict(model=mk)))
    scale = dict(bin='N', edges=[0, 1e12], sx=[1.3], sy=[0.8])
    front = V1AltFront(base, dict(mode='pint', base=base, pint=str(tmp_path/'pint.pt'), psf='synthetic'), dev='cpu', sigma_scale=scale)
    seen = {}
    fwd = front.B.forward

    def spy(d):
        o = fwd(d); seen.update(o=o, d=d); return o
    monkeypatch.setattr(front.B, 'forward', spy)
    mv = Movie(n=6, H=16, W=16)
    mv.a = np.random.default_rng(7).uniform(1, 30, size=mv.a.shape).astype(np.float32)
    r, _ = front.run_chunk(mv, cal(), 0, 6, crop=(0, 0, 16), margin=0)
    o, d = seen['o'], seen['d']
    n = len(r['x']); assert n > 0 and n == len(o['I']) and 'cov_xyz' in r
    rho = r['cov_xyz'][:, 0, 1]/np.sqrt(r['cov_xyz'][:, 0, 0]*r['cov_xyz'][:, 1, 1])
    assert np.median(np.abs(rho)) > 0.2
    if prior_cov:
        assert d['lxy'][:, 1, 0].abs().min() > 0
    # the solve: sp = cholesky of the rows' xy block, Cj = the rows' C; same intensity shift as B for any lateral error
    rows = {kk: torch.as_tensor(r[kk]) for kk in ('I', 'L', 'C', 'x', 'y', 'cov_xyz')}
    I, Sig, r0, sp, ph, Cj = SV.solve_inputs(rows, dict(prior_off=[0., 0.]))
    assert torch.equal(Cj, torch.as_tensor(r['C']).float()) and sp.shape == (n, 2, 2)
    dxy = torch.randn(n, 2)*.1
    zr, _ = SV.prior_terms(dxy, Cj, SV.prior_whitener(sp))
    SB = d['lxy'] if prior_cov else torch.diag_embed(d['sxy'])
    zB = torch.linalg.solve_triangular(SB, dxy[..., None], upper=False)[..., 0]
    torch.testing.assert_close((Cj*zr[:, None]).sum(-1), (o['C']*zB[:, None]).sum(-1), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(r['L'], o['L'].numpy(), rtol=1e-6)
    np.testing.assert_allclose(r['sI']**2, (r['L']**2).sum(-1) + (r['C']**2).sum(-1), rtol=2e-5)
    # a pos_refine B on a full-covariance base is refused
    front.B.pos_refine = True              # (forward itself runs as built; only the adapter's check sees pos_refine)
    monkeypatch.setattr(front.B, 'forward', lambda d: (setattr(front.B, 'pos_refine', False), fwd(d), setattr(front.B, 'pos_refine', True))[1])
    with pytest.raises(NotImplementedError):
        front.run_chunk(mv, cal(), 0, 6, crop=(0, 0, 16), margin=0)


def test_trainer_full_cov_prior(monkeypatch):
    from simcode.v1net.model import V1Net
    from simcode.v1net.train_pint import model_kwargs, run_B
    from test_v1net_gmmcov import SMALL
    monkeypatch.setattr(PI, 'PSFTemplate', Template)
    torch.manual_seed(17)
    mkA = dict(SMALL, cov='full_xyz')
    A = V1Net(**mkA).eval()
    with torch.no_grad():
        A.output_heads_layer_main[-1].bias[0] = 1.
        A.cov_head.bias.copy_(torch.tensor([.5, -.3, .2]))
    assert model_kwargs(dict(joint=True), A, dict(model=mkA))['prior_cov'] is True
    assert 'prior_cov' not in model_kwargs(dict(), A, dict(model=mkA))
    assert model_kwargs(dict(joint=True, prior_cov=False), A, dict(model=mkA))['prior_cov'] is False
    assert 'prior_cov' not in model_kwargs(dict(joint=True), V1Net(**SMALL).eval(), dict(model=SMALL))
    fr = torch.rand(2, 6, 32, 32)*30 + 5
    out, head, feat = PI.a_maps(A, fr)
    r = PI.a_rows(out, 0.2, model=A)
    assert len(r['b']) > 0 and r.get('cov_xyz') is not None
    sel = {k: r[k] for k in ('b', 'x', 'y', 'z', 'bg', 'N', 'p', 'sx', 'sy', 'cov_xyz')}
    sel.update(bgt=None, sh=None, angle=None, illum=None)
    B = PI.PatchIntNet(joint=True, prior_cov=True, n_feat=feat.shape[1], ch=8, nblk=2, n_proj=4,
                       hidden=16, bf16=False).eval()
    B.set_input_stats(head, feat)
    seen = {}
    gather = B.gather

    def spy(*a, **kw):
        seen['kw'] = kw; return gather(*a, **kw)
    monkeypatch.setattr(B, 'gather', spy)
    with torch.no_grad():
        o = run_B(B, fr, head, feat, sel, Template())
    torch.testing.assert_close(seen['kw']['lxy'], torch.linalg.cholesky(r['cov_xyz'][:, :2, :2].float()))
    torch.testing.assert_close(seen['kw']['sxy'][:, 0]**2, r['cov_xyz'][:, 0, 0].float(), rtol=1e-4, atol=1e-6)   # sx = marginal sd
    assert 'lxy' in o
