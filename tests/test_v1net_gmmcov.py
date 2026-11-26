"""Full xyz likelihood, decoder, calibration and row contract (CPU)."""
import json
import numpy as np
import pytest
import torch

from simcode.v1net import decode_rules, infer, sigma_scale
from simcode.v1net.model import V1Net
from simcode.v1net.model_i import V1NetI
from simcode.v1net.gmm_loss import GMMLoss
from simcode.v1net.covariance import xyz_factor

SMALL = dict(window=6, unet_shared_features=[4, 8], unet_combiner_features=[4, 8],
             unet_combiner_output_features=8, output_head_features=2)


@pytest.mark.parametrize('bg', [1, 6])
@pytest.mark.parametrize('intensity', [False, True])
def test_checkpoint_and_diagonal_limit(tmp_path, bg, intensity):
    kw = dict(SMALL, bg_frames=bg)
    cls = V1NetI if intensity else V1Net
    if intensity:
        kw.update(unet_intensity_features=[4, 8], ie_input_features=2, output_intensity_features=2)
    old = cls(**kw).eval()
    path = tmp_path / 'v1net.pt'
    torch.save(old.state_dict(), path)
    (tmp_path / 'v1net.json').write_text(json.dumps(dict(stage='int' if intensity else 'base', model=kw)))
    restored, _ = infer.load_model(path, dev='cpu', allow_base=True)
    full = cls(**kw, cov='full_xyz').eval()
    missing, extra = full.load_state_dict(old.state_dict(), strict=False)
    assert set(missing) == {'cov_head.weight', 'cov_head.bias'} and not extra
    x = torch.randn(2, 6, 8, 8)
    y = old(x)
    assert torch.equal(restored(x), y)
    out = full(x)
    assert torch.equal(out[:, :, :-3], y) and out[:, :, -3:].count_nonzero() == 0
    assert out.shape[2] == 1 + 2*full.gmm_params + (bg if bg > 1 else 0) + 3
    t = torch.rand(2, 1, 2, full.gmm_params + 1)
    t[..., 0] = 1
    if bg > 1:
        t = (t, torch.rand(2, bg, 8, 8))
    args = dict(count_loss_weight=.01, gmm_components=20)
    torch.testing.assert_close(full.create_loss(**args)(out, t), old.create_loss(**args)(y, t))
    full.create_loss(**args)(out, t).backward()
    assert full.cov_head.weight.grad.isfinite().all() and full.cov_head.weight.grad.abs().sum() > 0


def test_likelihood_gradient_and_oracle():
    torch.manual_seed(3)
    mu = torch.rand(1,1,3,1,3, dtype=torch.double)
    sigma = (0.2 + torch.rand_like(mu)).requires_grad_()
    partial = (torch.rand_like(mu)*1.8 - .9).requires_grad_()
    p = torch.rand_like(mu[:, :, :1])
    target = torch.tensor([[[[1., .8, .4, .1]]]], dtype=torch.double)
    def nll(sd, pc):
        return GMMLoss(3)(torch.cat((p, mu, sd), 2), target, partial=pc)
    assert torch.autograd.gradcheck(nll, (sigma, partial))
    L = xyz_factor(sigma[0,0,:,0].T, partial[0,0,:,0].T)
    z = torch.distributions.MultivariateNormal(mu[0,0,:,0].T, scale_tril=L)
    logp = z.log_prob(target[0,0,0,1:]) + 1.5*np.log(2*np.pi)
    expected = -(logp + (p/p.sum()).flatten().log()).logsumexp(0)
    torch.testing.assert_close(nll(sigma, partial).squeeze(), expected)
    extreme = xyz_factor(torch.ones_like(sigma), torch.full_like(sigma, .95))
    assert torch.linalg.eigvalsh(extreme @ extreme.mT).min() > 0


@pytest.mark.parametrize('rule', ['merge','merge_soft','merge2'])
def test_mixture_moments(rule):
    out = torch.zeros(1,1,14,1,2)
    out[0,0,0,0] = torch.tensor([.6,.3])
    out[0,0,1:4,0,0] = torch.tensor([400.,300.,.2])
    out[0,0,1:4,0,1] = torch.tensor([400.3,300.1,.3])
    out[0,0,6:11] = .15
    out[0,0,-3:,0,1] = torch.tensor([.2,.5,-.1])
    g = decode_rules.grid_from_v1net(out, cov="full_xyz")
    cov = g['cov_xyz'][:,:,0,0].permute(2,0,1)
    delta = out[0,0,1:4,0,1] - out[0,0,1:4,0,0]
    expect = (2*cov[0]+cov[1])/3 + 2/9*torch.outer(delta,delta)
    r = decode_rules.detect(g, rule)
    torch.testing.assert_close(r['cov_xyz'][0], expect)
    torch.testing.assert_close(r['sz'][0], expect[2,2].sqrt())


def test_matrix_calibration():
    rng = np.random.default_rng(1)
    def sample():
        x = rng.normal(size=(2000,3)) @ np.array([[.5,.3,-.4],[0,1.5,.6],[0,0,.8]])
        return dict(N=np.arange(len(x)),zt=np.zeros(len(x)),cov_xyz=np.tile(np.eye(3),(len(x),1,1)),
                    ex=x[:,0], ey=x[:,1], ez=x[:,2])
    fit, check = sample(), sample()
    mats, stats = sigma_scale.matrix_calibration(fit, check, [0,1000,2001], (-1,1))
    np.testing.assert_allclose(stats['after']['rms'],1,atol=.06)
    rows = dict(N=torch.tensor([20.,1500.]),cov_xyz=torch.eye(3).repeat(2,1,1))
    scaled = sigma_scale.apply(dict(edges=[0,1000,2001],xyz_matrix=mats),rows)
    A = torch.tensor(mats)
    torch.testing.assert_close(scaled['cov_xyz'], A @ A.mT)
    torch.testing.assert_close(scaled['sz'], A.norm(dim=-1)[:,2])


def test_pipeline_units_and_empty(monkeypatch):
    from test_v1fix_front import OneEmitter, front, Movie, cal
    class Correlated(OneEmitter):
        cov = 'full_xyz'
        gmm_params, bg_frames = 11, 1
        def forward(self, x):
            out = super().forward(x)
            parts = out[:, :, :3].clone()
            parts[:] = out.new_tensor([.3,.5,-.2])[None,None,:,None,None]
            return torch.cat((out, parts), 2)
    f = front(monkeypatch, Correlated())
    r, _ = f.run_chunk(Movie(), cal(), 0, 12, crop=(0,0,16), margin=0)
    L = xyz_factor(torch.tensor([.1,.1,1.]), torch.tensor([.3,.5,-.2]))
    cov = L @ L.T
    np.testing.assert_allclose(r['cov_xyz'][0],cov.numpy(),atol=1e-6)
    assert r['sz'][0] == pytest.approx(L[2,2].item())
    np.testing.assert_allclose(np.array([r['bzx'][0],r['bzy'][0]])@cov.numpy()[:2,:2], cov.numpy()[2,:2],atol=1e-6)
    from simcode.processing.inference_fast import run_chunk_pattern_solve_fast
    from simcode.dataset import Dataset
    pattern = dict(k=[[2.8,0],[0,2.8]], phi=np.tile(2*np.pi*np.arange(3)/3,2), m=np.ones(6)*.9,
                   logrel=np.zeros(6), dphi=np.zeros((2,3)), knot_frames=1000)
    solved = run_chunk_pattern_solve_fast(r, dict(X0=0,Y0=0), pattern, dict(prior_off=[0,0],cmult=0.,box=1.5,mix_T=1.),
                                          dev='cpu', compile='off')
    np.testing.assert_allclose(solved['cov_xy_net'], r['cov_xyz'][r['out'],0,1])
    assert np.isfinite(solved['cov_xy']).all()
    fields = {k: solved[name] for k, name in [('x','x_net'),('y','y_net'),('z','z_net'),('sx','sx_net'),
              ('sy','sy_net'),('sz','sz_net'),('cov_xy','cov_xy_net'),('cov_xz','cov_xz_net'),('cov_yz','cov_yz_net'),('frame','wstart')]}
    for key in ('cov_xy','cov_xz','cov_yz'):
        np.testing.assert_array_equal(Dataset.from_columns(fields,{}).columns()[key],fields[key])
    empty, _ = f.run_chunk(Movie(n=3), cal(), 0, 3, crop=(0,0,16), margin=0)
    assert empty['cov_xyz'].shape == (0,3,3)


def test_bfloat16_input_uses_float_likelihood():
    features = torch.ones(1,1,7,1,2, dtype=torch.bfloat16, requires_grad=True)
    partial = torch.tensor([.9,-.8,.7], dtype=torch.bfloat16).view(1,1,3,1,1).expand(1,1,3,1,2)
    target = torch.ones(1,1,1,4)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss = GMMLoss(3)(features, target, partial=partial)
    assert loss.dtype == torch.float32
    loss.sum().backward()
    assert features.grad.isfinite().all()


def test_matrix_calibration_quantile():
    """'quantile' fit: the 1-sigma ellipsoid holds 68.3 % of heavy-tailed errors (the rms fit over-covers); 'rms' unchanged."""
    from scipy.stats import chi2
    rng = np.random.default_rng(2)
    def sample(n=20000):
        g = rng.normal(size=(n, 3)); s = np.where(rng.random(n) < .1, 4., 1.)[:, None]       # 10 % wide component
        x = (g*s) @ np.array([[.5, .3, -.4], [0, 1.5, .6], [0, 0, .8]])
        return dict(N=np.arange(n)*2000./n, zt=np.zeros(n), cov_xyz=np.tile(np.eye(3), (n, 1, 1)), ex=x[:, 0], ey=x[:, 1], ez=x[:, 2])
    fit, check = sample(), sample()
    m_rms, s_rms = sigma_scale.matrix_calibration(fit, check, [0, 1000, 2001], (-1, 1))
    m_rms0, _ = sigma_scale.matrix_calibration(fit, check, [0, 1000, 2001], (-1, 1), 'rms')
    np.testing.assert_array_equal(m_rms, m_rms0)
    assert 'check_bins' not in s_rms
    m_q, s_q = sigma_scale.matrix_calibration(fit, check, [0, 1000, 2001], (-1, 1), 'quantile')
    assert abs(s_q['all']['after']['ellipsoid_1sigma'] - chi2.cdf(1, 1)) < .015
    # same shape, smaller scale than the rms fit for these tails
    r = np.asarray(m_q)/np.asarray(m_rms)
    assert np.allclose(r[:, 0, 0], r[:, 1, 1]) and np.all(r[:, 0, 0] < 1)
    assert len(s_q['check_bins']) == 2 and s_q['method'] == 'quantile'
