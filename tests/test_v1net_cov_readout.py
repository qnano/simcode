"""Joint readout and widefield solve with correlated spatial errors (CPU)."""
import torch
import pytest
from simcode.solve import diff_solve as DS, solve as SV, solve_fast as SF
from simcode.v1net import joint_intensity as JI, joint_learned as JL
from test_diff_solve import rows


def test_correlated_solve_and_coupling():
    I, L, r0, sd, coupling, pt = rows(n=4, coupling=True)
    lp = torch.diag_embed(sd)
    lp[:, 1, 0] = .8*sd[:, 1]
    cov = torch.eye(3).repeat(4,1,1)
    cov[:, :2, :2] = lp @ lp.mT
    d = dict(x=r0[:,0], y=r0[:,1], cov_xyz=cov, C=coupling, I=I, L=L)
    cal = dict(prior_off=[0.,0.], box=1.5, mix_T=1., cmult=.05)
    batch = torch.arange(4)
    fast = SF.solve_emitters_fast(d, pt, batch, cal, nf=0, kin='none')
    ref = SV.solve_emitters(d, pt, batch, cal, nf=0, kin='none')
    for key in ('r', 's_cal', 'cov_xy'):
        torch.testing.assert_close(fast[key], ref[key], atol=.001, rtol=.02)
    sig = L @ L.mT + .001*torch.eye(6)
    md = DS.find_modes(I, sig, r0, lp, pt, coupling, nf=0, kin='none', cmult=.05)
    lp.requires_grad_()
    out = DS.solve_layer(I, L, r0, lp, pt, coupling, md, c=.05)
    torch.testing.assert_close(out['r'], fast['r'], atol=2e-4, rtol=1e-5)
    grad, = torch.autograd.grad(out['r'].sum(),lp)
    assert grad.isfinite().all() and grad[:,1,0].abs().sum() > 0
    # Independent joint quadratic-form oracle verifies the sign and whitening convention.
    K = torch.zeros(4,8,8)
    K[:, :2, :2], K[:, 2:, :2], K[:, 2:, 2:] = lp.detach(), coupling, L
    delta = torch.randn(4,8)
    rp, _ = SV.prior_terms(delta[:,:2],coupling,SV.prior_whitener(lp))
    ri = torch.linalg.solve_triangular(L,(delta[:,2:] - (coupling @ rp[...,None]).squeeze(-1))[...,None],upper=False)
    expected = torch.linalg.solve_triangular(K,delta[...,None],upper=False).square().sum((1,2))
    torch.testing.assert_close(expected, rp.square().sum(1) + ri.square().sum((1,2)))


class Template:
    def __init__(self, *args, P, **kwargs):
        self.P = P

    def __call__(self, offset, z, angle=None):
        z = z.clamp(0., .7)  # Same calibrated height support as PSFTemplate.
        a = torch.arange(self.P) - self.P//2
        x = a[None,None,:] - offset[:,0,None,None]
        y = a[None,:,None] - offset[:,1,None,None]
        g = (-.5*((x/(1+z[:,None,None]))**2 + (y/(1.5-z[:,None,None]))**2)).exp()
        return g / g.sum((1,2), keepdim=True)


@pytest.mark.parametrize('solve', ['soft', 'nnls'])
def test_readout_joint_blocks_and_low_probability(monkeypatch, solve):
    from test_joint_learned import scene
    monkeypatch.setattr(JI, 'PSFTemplate', Template)
    jf = JL.JointLearnedNet.make_fitter(None, S=9, device='cpu')
    options = dict(S=9,wch=8,wblk=1,ch=8,nblk=1,hidden=16,bf16=False)
    torch.manual_seed(71)
    legacy = JL.JointLearnedNet(**options)
    disabled = JL.JointLearnedNet(position_cov=False, **options)
    disabled.load_state_dict(legacy.state_dict(), strict=True)
    fr,bg,d,head,feat = scene(jf,[8.1,9.4],[8.,8.2],[.2,.35],[[300,400,500,200,150,100],[25,25,200,80,100,80]])
    fr = torch.poisson(fr)
    cov = torch.tensor([[.01,.002,.001],[.002,.01,-.001],[.001,-.001,.0025]]).repeat(2,1,1)
    args = (fr,head,feat,bg,d,jf)
    original = legacy(*args, rn2=1., solve=solve)
    d['cov_xyz'] = cov
    off = disabled(*args, rn2=1., solve=solve)
    assert off.keys() == original.keys()
    for key in original:
        if torch.is_tensor(original[key]):
            assert torch.equal(original[key],off[key]), key
    C = JL.JointLearnedNet(position_cov=True, **options)
    o = C(*args, rn2=1., solve=solve, extra=True)
    assert o['C'].shape == (2,6,2) and o['C'].abs().max() > 0
    torch.testing.assert_close(o['L'] @ o['L'].mT, o['L_cond'] @ o['L_cond'].mT + o['C'] @ o['C'].mT)
    lo = C.own_readout(o,fr,d['b'],d['x']+1,d['y'],d['z'],jf,cov_xyz=cov)
    assert lo[1].shape == (2,6,6) and lo[2].shape == (2,6,2)
    assert lo[1].diagonal(dim1=-2,dim2=-1).min() > 0
    # A small move along the first standardized position coordinate should change the
    # fixed-neighbour flux by the first column of the exported coupling.
    direction = torch.linalg.cholesky(cov)[:, :, 0]
    moved = []
    for sign in (-1, 1):
        delta = sign*.01*direction
        moved.append(C.own_readout(o,fr,d['b'],d['x']+1+delta[:,0],d['y']+delta[:,1],d['z']+delta[:,2],jf)[0])
    torch.testing.assert_close((moved[1]-moved[0])/.02, lo[2][:,:,0], atol=.06, rtol=.04)
    if solve == 'soft':
        loss, _ = JL.jsolve_loss(o,torch.ones_like(o['I'])*300)
        loss.backward()
        assert C.head.out.weight.grad.isfinite().all()


def test_covariance_checkpoint_through_alt_front(tmp_path, monkeypatch):
    import json
    import numpy as np
    from simcode.processing.v1net_alt_front import V1AltFront
    from simcode.v1net.model import V1Net
    from test_v1net_gmmcov import SMALL
    from test_v1fix_front import Movie, cal
    monkeypatch.setattr(JI, 'PSFTemplate', Template)
    torch.manual_seed(17)
    ka = dict(SMALL, bg_frames=6, cov='full_xyz')
    A = V1Net(**ka)
    with torch.no_grad():
        A.output_heads_layer_main[-1].bias[0] = 1.
        A.cov_head.bias.copy_(torch.tensor([.1,.2,-.3]))
    base = str(tmp_path/'v1net.pt')
    torch.save(A.state_dict(), base)
    (tmp_path/'v1net.json').write_text(json.dumps(dict(stage='base',model=ka)))
    kc = dict(position_cov=True,S=9,wch=8,wblk=1,ch=8,nblk=1,hidden=16,n_feat=8,bf16=False)
    weights = str(tmp_path/'jsolve.pt')
    torch.save(JL.JointLearnedNet(**kc).state_dict(),weights)
    scale = dict(edges=[0,1e9],xyz_matrix=[[[1.,0,0],[.1,1.,0],[0,.1,.8]]])
    (tmp_path/'jsolve.json').write_text(json.dumps(dict(model=kc,base=base,calib='synthetic',p_joint=.5,sigma_scale=scale)))
    front = V1AltFront(base,dict(mode='jsolve',base=base,jsolve=weights),dev='cpu')
    assert front.sscale == scale
    mv = Movie(n=6,H=8,W=8)
    mv.a = np.random.default_rng(7).uniform(1,30,size=mv.a.shape).astype(np.float32)
    r,_ = front.run_chunk(mv,cal(),0,6,crop=(0,0,8),margin=0)
    assert len(r['x']) and np.max(abs(r['C'])) > 0
    np.testing.assert_allclose(r['sI']**2,(r['L']**2).sum(-1)+(r['C']**2).sum(-1),rtol=2e-6)
    assert np.linalg.eigvalsh(r['cov_xyz']).min() > 0
