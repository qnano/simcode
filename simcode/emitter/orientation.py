"""Single-window dipole readout for the four-channel 4Pi emitter network."""
import torch
from torch import nn
from torch.nn import functional as F


def moments(g, axis):
    """Independent entries xx, yy, xy, xz, yz of the unit-trace emission tensor."""
    x, y, z = axis.unbind(-1)
    iso = (1-g)/3
    return torch.stack((iso+g*x*x, iso+g*y*y, g*x*y, g*x*z, g*y*z), -1)


class OrientationHead(nn.Module):
    def __init__(self, frames):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(4*frames, 48, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),
                                 nn.AdaptiveAvgPool2d(3), nn.Flatten())
        self.readout = nn.Sequential(nn.Linear(64*9+8, 128), nn.GELU(), nn.Linear(128, 19))
        row, col = torch.tril_indices(5, 5)
        self.register_buffer('row', row, persistent=False)
        self.register_buffer('col', col, persistent=False)

    def forward(self, img, doff):
        # Keep the four channel gains and the six ordered SIM steps on the same scale.
        features = self.cnn(torch.asinh(img.float().flatten(1, 2)/20))
        q = self.readout(torch.cat([features, doff.float().flatten(1)], 1)).float()
        g = q[:, 0].sigmoid()
        u = F.normalize(q[:, 1:4] + q.new_tensor([0., 0., 1.]), dim=1)
        u = torch.where(u[:, 2:3] < 0, -u, u)
        L = q.new_zeros(len(q), 5, 5)
        entries = torch.where(self.row == self.col, F.softplus(q[:, 4:])+1e-3, q[:, 4:])
        L[:, self.row, self.col] = entries
        return dict(g=g, axis=u, orientation_mean=moments(g, u), orientation_L=L)


def orientation_nll(pred, target):
    L = pred['orientation_L']
    residual = (target-pred['orientation_mean']).unsqueeze(-1)
    white = torch.linalg.solve_triangular(L, residual, upper=False)
    return (.5*white.square().sum((1,2)) + L.diagonal(dim1=1,dim2=2).log().sum(1)).mean()


def table_fields(pred):
    """Local delta-method covariance in (g, theta, phi), angles in radians."""
    u, g, L = pred['axis'], pred['g'], pred['orientation_L']
    x,y,z = u.unbind(1)
    r = torch.hypot(x,y)
    theta,phi = torch.atan2(r,z),torch.atan2(y,x)
    # Each column is (dM/dm_i) u, with Mzz = 1 - Mxx - Myy.
    zero = torch.zeros_like(x)
    dMu = torch.stack([torch.stack(v,1) for v in
                       ((x,zero,-z),(zero,y,-z),(y,x,zero),(z,zero,x),(zero,z,y))],2)
    r_safe = r.clamp_min(1e-7)
    et = torch.stack([z*x/r_safe,z*y/r_safe,-r],1)
    ep = torch.stack([-y/r_safe,x/r_safe,zero],1)
    J = torch.stack([1.5*u, et/g[:,None].clamp_min(1e-7),
                     ep/(g*r)[:,None].clamp_min(1e-7)],1) @ dMu
    proj = J @ L
    cov = proj @ proj.transpose(1,2)
    singular = (r < 1e-7) | (g < 1e-7)
    cov[singular,1:,:] = torch.nan
    cov[singular,:,1:] = torch.nan
    return dict(g=g, theta=theta.masked_fill(g < 1e-7, torch.nan),
                phi=phi.masked_fill(singular, torch.nan), orientation_cov=cov,
                orientation_moments=pred['orientation_mean'], orientation_moment_cov=L @ L.transpose(1,2))
