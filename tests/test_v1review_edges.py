import torch
from test_joint_learned import scene, net
from simcode.v1net.joint_intensity import JointIntensityFit


def test_refine_at_both_image_edges():
    jf = JointIntensityFit.__new__(JointIntensityFit)
    jf.K, jf.ridge, jf.eps, jf.n_irls = 3, 1e-6, 1e-3, 2

    def gaussian(offset, z, angle):
        o = torch.arange(-10, 11)
        dx = o[None, None, :] - offset[:, 0, None, None]
        dy = o[None, :, None] - offset[:, 1, None, None]
        g = (-(dx.square() + dy.square()) / 2).exp()
        return g / g.sum((1, 2), keepdim=True)

    jf.tmpl = gaussian
    frames, bg, det, head, feat = scene(jf, [-.8, 31.8], [-.6, 31.7], [.3, .4], torch.full((2, 6), 100.))
    out = net(refine=True)(frames, head, feat, bg, det, jf)
    assert torch.isfinite(out['L']).all()
    torch.testing.assert_close(out['xyz'][:, :2], torch.stack([det['x'], det['y']], 1))
