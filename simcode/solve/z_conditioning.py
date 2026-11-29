"""
z after the pattern solve. The pattern informs x, y only; z comes from the network's 3D Gaussian position prior (z, s_z|xy, b;
the stored pass-1 columns z, sz, bzx, bzy) conditioned on the solved x, y (z_given_xy, z_columns).
link_pass1: one-to-one link of rows of another detection pass to the pass-1 candidates of the same window.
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


LINK_R = 1.0         # px: pass-2 row <-> pass-1 candidate, detector points of the same window


def link_pass1(k1, x1, y1, k2, x2, y2, r=LINK_R, rounds=10):
    """one-to-one link of pass-2 rows to pass-1 candidates: same key (window start; FOV in the gate dumps), detector points
    within r px; iterated mutual nearest neighbours (each round links the mutual nearest pairs among the rows not yet
    linked, until no new pair). Exact distances (simcode.util.spatial_hash, float64). -> j [n2] int64 index into the pass-1
    rows, -1 = no pass-1 partner"""
    import numpy as np
    from simcode.util import spatial_hash as SH
    a = lambda v, t=np.float64: np.asarray(v.cpu().numpy() if torch.is_tensor(v) else v).astype(t)
    k1, x1, y1, k2, x2, y2 = a(k1, np.int64), a(x1), a(y1), a(k2, np.int64), a(x2), a(y2)
    j = np.full(len(x2), -1, np.int64)
    f1 = np.ones(len(x1), bool); f2 = np.ones(len(x2), bool)
    for _ in range(rounds):
        i1, i2 = np.nonzero(f1)[0], np.nonzero(f2)[0]
        if not len(i1) or not len(i2): break
        d21, j21 = SH.nearest(x1[i1], y1[i1], k1[i1], x2[i2], y2[i2], k2[i2], r)
        _, j12 = SH.nearest(x2[i2], y2[i2], k2[i2], x1[i1], y1[i1], k1[i1], r)
        q = np.nonzero(np.isfinite(d21))[0]
        q = q[j12[j21[q]] == q]
        if not len(q): break
        j[i2[q]] = i1[j21[q]]; f2[i2[q]] = False; f1[i1[j21[q]]] = False
    return j
