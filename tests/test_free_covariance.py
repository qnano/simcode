"""The PSF-free readout predicts the full intensity covariance (SI of the paper: Sigma = L L^T) and its block with x, y."""
import torch

from simcode.emitter import model


def _head(T):
    return model.build_emitter(dict(readout='free', T=T, plain=T == 3, unet_ch=[4, 8, 12], frame_ch=4, bf16=False, head_ch=8), False)


def _outputs(T, seed=2):
    net = _head(T)
    torch.manual_seed(seed)
    q = .03 * torch.randn(5, net.out.out_features)
    q.requires_grad_()
    pt = torch.zeros(5, T)
    return net, q, pt, model._emitter_outputs(net, pt, q, pt + 4.)


def test_free_covariance_is_full_and_positive_definite():
    for T in (3, 6):
        net, q, pt, o = _outputs(T)
        L, C = o['L'], o['C']
        low = torch.tril_indices(T, T, -1)
        assert (L[:, low[0], low[1]] != 0).all() and (C != 0).all()
        assert (L.triu(1) == 0).all()
        sigma = L @ L.transpose(1, 2) + C @ C.transpose(1, 2)
        assert (torch.linalg.eigvalsh(sigma.double()) > 0).all()


def test_every_covariance_output_gets_a_gradient_from_the_likelihood():
    for T in (3, 6):
        net, q, pt, o = _outputs(T)
        target = o['I'].detach() + 25 * torch.randn(5, T)
        nll, _ = model.nll_joint(target, o['I'], o['L'], o['C'], torch.randn(5, 2))
        g, = torch.autograd.grad(nll.sum(), q)
        nt = T * (T + 1) // 2
        k = T + nt + 4
        assert (g[:, 2 * T:T + nt].abs().sum(0) > 0).all()                                      # L off-diagonal
        assert (g[:, k + T + net.NZ:k + T + net.NZ + net.NC].abs().sum(0) > 0).all()            # C


def test_covariance_scale_does_not_pull_on_the_photons():
    for T in (3, 6):
        net, q, pt, o = _outputs(T)
        low = torch.tril_indices(T, T, -1)
        loss = o['L'][:, low[0], low[1]].square().sum() + o['C'].square().sum()
        g, = torch.autograd.grad(loss, q)
        assert (g[:, :T] == 0).all()


def test_zero_rows_are_exactly_a_diagonal():
    for T in (3, 6):
        net = _head(T)
        assert not net.out.weight.any() and not net.out.bias.any()
        q = torch.zeros(4, net.out.out_features)
        pt = torch.zeros(4, T)
        o = model._emitter_outputs(net, pt, q, pt + 4.)
        assert torch.equal(o['L'], torch.diag_embed(o['L'].diagonal(dim1=1, dim2=2))) and not o['C'].any()
