"""Spatial Cholesky factor in physical coordinates. Last dimension order is x, y, z."""
import torch


def xyz_factor(sigma, partial):
    """L = diag(sigma) chol(correlation), partial = (rho_xy, rho_xz, rho_yz|x)."""
    a, b, c = partial.unbind(-1)
    u = (1 - a.square()).sqrt()
    v = (1 - b.square()).sqrt()
    zero = torch.zeros_like(a)
    rows = (torch.stack((torch.ones_like(a), zero, zero), -1),
            torch.stack((a, u, zero), -1),
            torch.stack((b, v*c, v*(1 - c.square()).sqrt()), -1))
    return sigma.unsqueeze(-1) * torch.stack(rows, -2)


def correlations(cov):
    sd = cov.diagonal(dim1=-2, dim2=-1).sqrt()
    return cov[..., [1, 2, 2], [0, 0, 1]] / (sd[..., [1, 2, 2]] * sd[..., [0, 0, 1]])
