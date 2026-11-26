"""B v2 (simcode.v1net.patch_int joint / pos_refine / pass-2 options):
  * an old (plain) checkpoint builds, loads strictly and gives bit-identical outputs to the code before the options (git b6295ed0);
  * the joint (x, y, I_1..I_T) NLL of pint_loss = the explicit (T + 2)-dimensional Gaussian NLL (up to the constant of nll_full);
    zero-initialised joint outputs: C = 0, A's prior exactly;
  * the C plumbing: V1AltFront (mode 'pint', joint B, sigma_scale on sx / sy) puts C k (k = calibrated / raw sigma) and the refined prior
    into the pass-1 rows, the marginal sI includes C, and the pattern solve's inputs (solve.solve_inputs) read that C as Cj;
  * pass 2: a pass-2 net initialised from a pass-1 net (load_pass1) gives exactly the pass-1 output at step 0 (TF32 off), also on the
    real base_v4 + illumination scenes when the m1809 files exist; the pass-2 front builds the illumination maps of its windows.
CPU except the marked tests."""
import json, os, subprocess, sys, types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simcode.v1net import patch_int as PI

ROOT = Path(__file__).resolve().parents[1]
R = Path('/mnt/data/dmdsf/simcode2_out/v1net_m1809')
PINT_V4 = R/'pint_v4/pint.pt'
CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
BASE = R/'base_v4/v1net.pt'
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
files = pytest.mark.skipif(not (PINT_V4.exists() and BASE.exists() and os.path.exists(CALIB)), reason='m1809 files not available')


def _inputs(B, n=9, seed=0, dev='cpu'):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    t = r(n, 21, 21)**4; t = t/t.sum((1, 2), keepdim=True)*0.9
    d = dict(pt=r(n, 6, 21, 21)*50, feat=torch.randn(n, B.n_map, 21, 21, generator=g), off=r(n, 2) - .5, z=r(n)*.7, bgA=r(n)*20,
             valid=torch.ones(n, 21, 21), g=t, f=torch.full((n, 6), 1/6), sxy=r(n, 2)*.2 + .05, p=r(n),
             illp=torch.randn(n, 12, 21, 21, generator=g))
    return {k: v.to(dev) for k, v in d.items()}


def _randomise(B, s=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in [B.wmap[-1], B.dmap[-1], B.out] + ([B.out_j] if B.joint else []):
            m.weight.copy_(torch.randn(m.weight.shape, generator=g)*s); m.bias.copy_(torch.randn(m.bias.shape, generator=g)*s)


def _old_module():
    try:
        src = subprocess.run(['git', '-C', str(ROOT), 'show', 'b6295ed0:simcode/v1net/patch_int.py'], capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip('git history b6295ed0 not available')
    m = types.ModuleType('patch_int_b6295ed0'); m.__dict__['__name__'] = 'patch_int_b6295ed0'
    exec(compile(src, 'patch_int_b6295ed0.py', 'exec'), m.__dict__)
    return m


@files
def test_old_checkpoint_bit_identical():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    old = _old_module()
    M = json.loads((PINT_V4.parent/'pint.json').read_text())
    sd = torch.load(PINT_V4, map_location=dev)
    Bn = PI.PatchIntNet(**M['model']).to(dev).eval(); Bn.load_state_dict(sd, strict=True)
    Bo = old.PatchIntNet(**M['model']).to(dev).eval(); Bo.load_state_dict(sd, strict=True)
    assert not Bn.joint and not Bn.pos_refine and not hasattr(Bn, 'out_j')
    d = _inputs(Bn, dev=dev)
    for k in ('sxy', 'p', 'illp'):
        d.pop(k)
    with torch.no_grad():
        on, oo = Bn(dict(d)), Bo(dict(d))
    assert set(on) == set(oo)
    for k in oo:
        assert torch.equal(on[k], oo[k]), k
    # a fresh default net consumes the RNG exactly as before (same initial weights)
    torch.manual_seed(5); a = PI.PatchIntNet().state_dict()
    torch.manual_seed(5); b = old.PatchIntNet().state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    # plain loss unchanged
    Ig = torch.rand(len(d['z']), 6, device=dev)*300; bgt = torch.rand(len(d['z']), 6, device=dev) + 1
    assert torch.equal(PI.pint_loss(on, Ig, bgt)[0], old.pint_loss(oo, Ig, bgt)[0])


@pytest.mark.parametrize('refine', [False, True])
def test_joint_nll_equals_explicit(refine):
    torch.manual_seed(0)
    B = PI.PatchIntNet(joint=True, pos_refine=refine, bf16=False).eval()
    d = _inputs(B)
    o0 = B(dict(d))
    # zero init: C = 0, prior = A's position and raw sigmas
    assert torch.equal(o0['C'], torch.zeros_like(o0['C'])) and torch.equal(o0['dxy'], torch.zeros_like(o0['dxy']))
    assert torch.allclose(o0['lsxy'], d['sxy'].log())
    _randomise(B, 0.3)
    o = B(dict(d))
    n, T = o['I'].shape
    assert o['C'].abs().min() > 0 and (o['dxy'].abs().max() > 0) == refine
    txy = torch.randn(n, 2, dtype=torch.float32)*.1 + 10; xy = txy + torch.randn(n, 2, dtype=torch.float32)*.1
    Ig = o['I'] + 30*torch.randn(n, T, dtype=torch.float32)
    bgt = torch.rand(n, T, dtype=torch.float32) + 1
    loss, parts = PI.pint_loss(o, Ig, bgt, 0.1, (txy, xy))
    # explicit joint Gaussian of (x, y, I): mean (xy + dxy, I), Cholesky [[diag s, 0], [C, L]]
    s = o['lsxy'].exp()
    LJ = torch.zeros(n, T + 2, T + 2, dtype=torch.float32)
    LJ[:, 0, 0], LJ[:, 1, 1] = s[:, 0], s[:, 1]; LJ[:, 2:, :2] = o['C']; LJ[:, 2:, 2:] = o['L']
    e = torch.cat([txy - xy - o['dxy'], Ig - o['I']], 1)
    mvn = torch.distributions.MultivariateNormal(torch.zeros_like(e).double(), scale_tril=LJ.double())
    ref = (-mvn.log_prob(e.double()) - 0.5*(T + 2)*np.log(2*np.pi) - torch.log((Ig.double().clamp(min=0).sum(1)/6 + 30).sqrt())*6).float()
    zp = PI.prior_z(o, txy, xy)
    mine = PI.nll_joint(Ig, o['I'], o['L'], o['C'], zp)[0] + PI.nll_prior(o, zp)
    assert torch.allclose(mine, ref, rtol=1e-5, atol=1e-3), (mine - ref).abs().max()
    l_bg = (((o['bg'] - bgt)**2)/(bgt + 1.)).mean()
    nlI = PI.nll_joint(Ig, o['I'], o['L'], o['C'], zp)[0]
    assert torch.allclose(loss, nlI.mean()/6 + PI.nll_prior(o, zp).mean() + 0.1*l_bg)
    # the marginal intensity covariance = L L^T + C C^T, its sds = o['sig']
    Lm = PI.marginal_chol(o)
    assert torch.allclose((Lm*Lm).sum(-1).sqrt(), o['sig'], rtol=1e-4)
    # gradient reaches the coupling head
    B.zero_grad(); loss.backward()
    assert B.out_j.weight.grad.abs().sum() > 0


def test_pos_refine_needs_joint():
    with pytest.raises(ValueError):
        PI.PatchIntNet(pos_refine=True)


def _pass2_pair(joint=True, refine=True):
    torch.manual_seed(3)
    B1 = PI.PatchIntNet(joint=joint, pos_refine=refine, bf16=False).eval(); _randomise(B1)
    B2 = PI.PatchIntNet(joint=joint, pos_refine=refine, bf16=False, illum=True).eval()
    r = B2.load_pass1(B1.state_dict())
    assert r.missing_keys == ['cin_il.weight']
    return B1, B2


def test_pass2_step0_equal_cpu():
    B1, B2 = _pass2_pair()
    d = _inputs(B1)
    with torch.no_grad():
        o1, o2 = B1(dict(d)), B2(dict(d))
    for k in o1:
        assert torch.equal(o1[k], o2[k]), k
    o2 = B2(dict(d)); o2['I'].sum().backward()
    assert B2.cin_il.weight.grad.abs().sum() > 0          # the illumination input is trainable from step 0


@cuda
@files
def test_pass2_step0_equal_on_base_v4():
    """the real A (base_v4) on illumination scenes (Sim6 illum=True, pert_model 'real'): pass-2 net from a pass-1 net = identical
    outputs at step 0, TF32 off, bf16 as in training."""
    from simcode.v1net.sim6 import Sim6
    from simcode.v1net.train_pint import load_base, prepare, run_B
    tf = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    try:
        A, _ = load_base(str(BASE))
        cfg = json.loads((R/'pint_v4/config.resolved.json').read_text())
        S = Sim6(cfg['live'], 4242, 4, size=64, halo=0, label_min=cfg['label_min'], photon_label='detected', illum=True, pert_model='real')
        sc = next(S.scenes(1))
        frames, head, feat, sel, tgt, _ = prepare(S, A, sc, 0.3, True)
        assert sel['illum'].shape == (4, 12, 64, 64) and len(sel['b']) > 5
        torch.manual_seed(3)
        B1 = PI.PatchIntNet(joint=True, pos_refine=True).cuda(); B1.set_input_stats(head, feat); _randomise(B1)
        B2 = PI.PatchIntNet(joint=True, pos_refine=True, illum=True).cuda(); B2.load_pass1(B1.state_dict())
        with torch.no_grad():
            o1 = run_B(B1, frames, head, feat, sel, PI.PSFTemplate(CALIB))
            o2 = run_B(B2, frames, head, feat, sel, PI.PSFTemplate(CALIB))
        for k in o1:
            assert torch.equal(o1[k], o2[k]), k
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf


# ------------------------------------------------------------------------------------------------ C plumbing through the pass-1 front
class Template:
    def __init__(self, *args, **kwargs):
        self.P = 21

    def __call__(self, offset, z, angle=None):
        a = torch.arange(self.P) - self.P//2
        x = a[None, None, :] - offset[:, 0, None, None]; y = a[None, :, None] - offset[:, 1, None, None]
        g = (-.5*((x/1.2)**2 + (y/1.3)**2)).exp()
        return g/g.sum((1, 2), keepdim=True)


def _pattern():
    return dict(k=np.array([[2.5, 0.3], [-0.3, 2.5]]), phi=np.linspace(0, 4, 6), m=np.full(6, .8), logrel=np.zeros(6), dphi=np.zeros((2, 3)),
                knot_frames=100., angle_of_step=[0, 0, 0, 1, 1, 1])


@pytest.mark.parametrize('illum', [False, True])
def test_C_into_rows_and_solve(tmp_path, monkeypatch, illum):
    from simcode.processing.v1net_alt_front import V1AltFront
    from simcode.v1net.model import V1Net
    from simcode.solve import solve as SV
    from test_v1net_gmmcov import SMALL
    from test_v1fix_front import Movie, cal
    monkeypatch.setattr(PI, 'PSFTemplate', Template)
    torch.manual_seed(17)
    A = V1Net(**SMALL)
    with torch.no_grad():
        A.output_heads_layer_main[-1].bias[0] = 1.
    base = str(tmp_path/'v1net.pt'); torch.save(A.state_dict(), base)
    (tmp_path/'v1net.json').write_text(json.dumps(dict(stage='base', model=SMALL)))
    mk = dict(joint=True, pos_refine=True, n_feat=8, ch=8, nblk=2, n_proj=4, hidden=16, illum=illum)
    B = PI.PatchIntNet(**mk); _randomise(B, 0.3)
    torch.save(B.state_dict(), tmp_path/'pint.pt')
    (tmp_path/'pint.json').write_text(json.dumps(dict(model=mk)))
    cfgi = dict(mode='pint', base=base, pint=str(tmp_path/'pint.pt'), psf='synthetic')
    if illum:
        torch.save(_pattern(), tmp_path/'pattern_est.pt'); cfgi['illum_pattern'] = str(tmp_path/'pattern_est.pt')
    scale = dict(bin='N', edges=[0, 1e12], sx=[1.3], sy=[0.8])
    front = V1AltFront(base, cfgi, dev='cpu', sigma_scale=scale)
    seen = {}
    fwd = front.B.forward

    def spy(d):
        o = fwd(d); seen.update(o=o, d=d); return o
    monkeypatch.setattr(front.B, 'forward', spy)
    mv = Movie(n=6, H=16, W=16)
    mv.a = np.random.default_rng(7).uniform(1, 30, size=mv.a.shape).astype(np.float32)
    r, _ = front.run_chunk(mv, cal(), 0, 6, crop=(0, 0, 16), margin=0)
    o, d = seen['o'], seen['d']
    n = len(r['x']); assert n > 0 and n == len(o['I'])
    if illum:
        assert 'illp' in d and d['illp'].abs().max() > 0
    k = torch.tensor([1.3, 0.8])
    np.testing.assert_allclose(r['C'], (o['C']*k[None, None]).numpy(), rtol=1e-6)
    assert np.abs(r['C']).max() > 0
    np.testing.assert_allclose(r['sI']**2, (r['L']**2).sum(-1) + (r['C']**2).sum(-1), rtol=2e-5)
    np.testing.assert_allclose(r['L'], o['L'].numpy(), rtol=1e-6)
    np.testing.assert_allclose(r['sx'], (o['lsxy'][:, 0].exp()*1.3).numpy(), rtol=1e-5)
    np.testing.assert_allclose(r['sy'], (o['lsxy'][:, 1].exp()*0.8).numpy(), rtol=1e-5)
    np.testing.assert_allclose(r['x'] - r['x_det'], 0)                       # the rows' prior centre = B's refined position
    # the refined prior: A's position + dxy (the gathered patch centre + offset = A's position)
    xa = (d['cx'].float() + d['off'][:, 0]).numpy()
    np.testing.assert_allclose(r['x'], xa + o['dxy'][:, 0].numpy(), atol=1e-5)
    # the solve reads the rows' C as its joint block Cj, and their sx, sy as the prior sd
    rows = {kk: torch.as_tensor(r[kk]) for kk in ('I', 'L', 'C', 'x', 'y')}
    rows['lsxy'] = torch.log(torch.stack([torch.as_tensor(r['sx']), torch.as_tensor(r['sy'])], 1))
    I, Sig, r0, sp, ph, Cj = SV.solve_inputs(rows, dict(prior_off=[0., 0.]))
    assert torch.equal(Cj, torch.as_tensor(r['C']).float())
    torch.testing.assert_close(sp, torch.stack([torch.as_tensor(r['sx']), torch.as_tensor(r['sy'])], 1).float())


def test_pass2_illum_missing_pattern(tmp_path, monkeypatch):
    from simcode.processing.v1net_alt_front import V1AltFront
    from simcode.v1net.model import V1Net
    from test_v1net_gmmcov import SMALL
    monkeypatch.setattr(PI, 'PSFTemplate', Template)
    A = V1Net(**SMALL); base = str(tmp_path/'v1net.pt'); torch.save(A.state_dict(), base)
    (tmp_path/'v1net.json').write_text(json.dumps(dict(stage='base', model=SMALL)))
    mk = dict(n_feat=8, ch=8, nblk=2, n_proj=4, hidden=16, illum=True)
    torch.save(PI.PatchIntNet(**mk).state_dict(), tmp_path/'pint.pt'); (tmp_path/'pint.json').write_text(json.dumps(dict(model=mk)))
    with pytest.raises(ValueError, match='illum_pattern'):
        V1AltFront(base, dict(mode='pint', base=base, pint=str(tmp_path/'pint.pt'), psf='x'), dev='cpu')
