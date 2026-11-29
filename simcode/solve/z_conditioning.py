"""
z after the pattern solve. The pattern informs x, y only; z comes from the network's 3D Gaussian position prior (z, s_z|xy, b;
the stored pass-1 columns z, sz, bzx, bzy) conditioned on the solved x, y (z_given_xy, z_columns).
"""
import torch


def z_given_xy(o, r, r0, s, cov_xy=None):
    """z after the pattern solve: the network's 3D Gaussian prior (z, s_z|xy = exp(lsz), b = bz) conditioned on the
    solved x, y. The pattern informs x, y only, so with the solve's x, y posterior (mean r [n,2], sd s [n,2], uncorrelated):
        z = z_prior + b . (r - r0)              var z = s_z|xy^2 + sum_i b_i^2 s_i^2       cov(x, z) = b_x s_x^2, cov(y, z) = b_y s_y^2
    r0 = the prior x, y the solve used (prior_off removed). -> z [n] px (relative to the calibration's focal plane), sd [n],
    cov [n,3] = (xy, xz, yz) px^2 (torch_psf Dataset 'cov'; xy = 0: the solve's x, y are uncorrelated)."""
    bz = o['bz'].float(); s2 = s.float() ** 2
    z = o['z'].float() + (bz * (r.float() - r0.float())).sum(1)
    var = o['lsz'].float().exp() ** 2 + (bz ** 2 * s2).sum(1)
    cov = torch.stack([torch.zeros_like(z), bz[:, 0] * s2[:, 0], bz[:, 1] * s2[:, 1]], 1)
    if cov_xy is not None:
        var = var + 2*bz[:, 0]*bz[:, 1]*cov_xy
        cov = torch.stack((cov_xy, cov[:, 1] + bz[:, 1]*cov_xy, cov[:, 2] + bz[:, 0]*cov_xy), 1)
        var = var.clamp_min(0)
    return z, var.sqrt(), cov


def z_columns(o, so):
    """table columns of z after the solve (z_given_xy on the solve's r, s_cal and prior r_prior): z_hy0 (px, relative to the
    calibration's focal plane), sz_cal (sd px), cov_xz, cov_yz (px^2), z_prior (the head's z, px)"""
    z, sz, cov = z_given_xy(o, so['r'], so['r_prior'], so['s_cal'], so.get('cov_xy'))
    return dict(z_hy0=z, sz_cal=sz, cov_xz=cov[:, 1], cov_yz=cov[:, 2], z_prior=o['z'].float())
