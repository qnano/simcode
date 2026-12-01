"""4Pi per-emitter intensity networks on top of a frozen 4Pi DetectorNet and FourPiJointIntensitySolve:

  1. FourPiResidWLSNet (~150k params):
     Thin 3-block residual CNN over 4Pi WLS patches (standardized residual, isolated own signal, neighbor signal)
     refining basis read-outs Y [n, T, C, K] and lower-triangular Cholesky Lb [n, T, C, K, K] while preserving
     exact W_eff for FourPiSolve. Zero-initialized: step 0 is bit-for-bit identical to 0-param 4Pi WLS.

  2. FourPiIntensityUNet (~900k params):
     2-level residual patch U-Net (15 x 15 padded to 16 x 16) with per-pixel orthogonal residual filter
     (D . Bt = 0, preserving exact unit gain on W_eff) + bounded residual + full K x K Cholesky refinement.
     Zero-initialized: step 0 is bit-for-bit identical to 0-param 4Pi WLS.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from simcode.layers.blocks import ResBlock, norm_photons


def _extract_4pi_features(o, det):
    """Build per-emitter patch inputs [n, 3*T*C, P, P] and scalar features [n, 3] from FourPiJointIntensitySolve output o."""
    y = o['patches']['y'].float()                                          # [n, T, C, P, P]
    n, T, C, P, _ = y.shape
    mu1 = o['mu1'].float().reshape(n, T, C, P, P)
    own = o['own'].float().reshape(n, T, C, P, P)
    bt = o['bt'].float().reshape(n, T, C, P, P)
    # Approximate pixel variance from mu1 + readnoise (1.35 e^2)
    V = (mu1.clamp(min=1e-3) + 1.35)
    res = y - mu1
    res_norm = (res / V.sqrt()).clamp(-10.0, 10.0).reshape(n, T * C, P, P)
    iso_norm = norm_photons(res + own).reshape(n, T * C, P, P)
    nbr_norm = norm_photons((mu1 - bt - own).clamp(min=0.0)).reshape(n, T * C, P, P)
    inp = torch.cat([res_norm, iso_norm, nbr_norm], dim=1)                 # [n, 3*T*C, P, P]
    sc = torch.cat([det['dxy'].float(), det['z'].float()[:, None]], dim=1) # [n, 3]
    return inp, res, sc


def _apply_chol_refine(L0, a_diag, a_off, tril_i, tril_j):
    """Refine lower-triangular L0 [n, T, C, K, K] -> positive-definite lower-triangular Lb.
    Each off-diagonal entry (i, j) is scaled by row i's diagonal L0[..., i, i] for dimensional
    consistency across mixed basis units (inc/cr/ci/dx/dy/dz/flat). At a_diag = 0, a_off = 0: Lb == L0."""
    scale = torch.exp(a_diag.clamp(-3.0, 3.0))                             # [n, T, C, K]
    Lb = L0 * scale[..., None]                                             # left-scale rows -> stays lower-tri & SPD
    if a_off is not None and len(tril_i):
        d_row = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)              # [n, T, C, K]
        delta = torch.zeros_like(Lb)
        delta[..., tril_i, tril_j] = d_row[..., tril_i] * a_off.clamp(-3.0, 3.0)
        Lb = Lb + delta
    return Lb


class FourPiResidWLSNet(nn.Module):
    """Thin residual-over-WLS 4Pi intensity refiner (~150k params). Step 0 == exact 0-param 4Pi WLS."""

    arch = 'fourpi_resid_wls'

    def __init__(self, T=6, C=4, K=7, P=15, ch=48, nblk=3, bf16=True):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), int(K), int(P)
        self.ch, self.nblk, self.bf16 = int(ch), int(nblk), bool(bf16)
        in_ch = 3 * self.T * self.C
        self.cin = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.blk = nn.Sequential(*[ResBlock(ch, 1 + (i % 2)) for i in range(nblk)])
        self.down = nn.Sequential(
            nn.Conv2d(ch, ch, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(3),
        )
        nt_off = self.K * (self.K - 1) // 2
        n_y = self.T * self.C * self.K
        n_off = self.T * self.C * nt_off
        self.mlp = nn.Sequential(nn.Linear(ch * 9 + 3 + n_y, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.out = nn.Linear(256, 2 * n_y + n_off)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.tril = torch.tril_indices(self.K, self.K, -1)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def forward(self, o, det):
        Y0 = o['Y'].float()                                                # [n, T, C, K]
        L0 = o['L0'].float()                                               # [n, T, C, K, K]
        n = Y0.shape[0]
        if n == 0:
            return dict(Y=Y0, Lb=L0)
        inp, _, sc = _extract_4pi_features(o, det)
        y_sc = norm_photons(Y0).reshape(n, -1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and Y0.is_cuda):
            hmap = self.blk(F.gelu(self.cin(inp)))
            h = self.down(hmap).flatten(1)
            hm = self.mlp(torch.cat([h, sc, y_sc], 1))
        q = self.out(hm.float())
        T, C, K = self.T, self.C, self.K
        n_y = T * C * K
        sig0 = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)               # [n, T, C, K]
        dY = q[:, :n_y].reshape(n, T, C, K) * sig0
        a_diag = q[:, n_y:2 * n_y].reshape(n, T, C, K)
        nt_off = K * (K - 1) // 2
        a_off = q[:, 2 * n_y:].reshape(n, T, C, nt_off)
        ti, tj = self._tril(Y0.device)
        Y = Y0 + dY
        Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(Y=Y, Lb=Lb)

    @torch.no_grad()
    def refine_out(self, o, det):
        ro = self.forward(o, det)
        out = dict(o)
        out['Y'] = ro['Y']
        out['Lb'] = ro['Lb']
        return out


class FourPiIntensityUNet(nn.Module):
    """2-level residual patch U-Net for 4Pi intensity & basis readout refinement (~900k params).

    Pads 15 x 15 -> 16 x 16, runs a 2-scale U-Net with skip connections, applies an orthogonal signed
    per-pixel residual filter (D . Bt = 0, preserving exact unit gain on W_eff) over (y - mu1), plus
    bounded residual dY and full K x K Cholesky refinement around L0. Step 0 == exact 0-param 4Pi WLS.
    """

    arch = 'fourpi_intensity_unet'

    def __init__(self, T=6, C=4, K=7, P=15, ch=48, bf16=True):
        super().__init__()
        self.T, self.C, self.K, self.P = int(T), int(C), int(K), int(P)
        self.ch, self.bf16 = int(ch), bool(bf16)
        in_ch = 3 * self.T * self.C
        c1, c2, c3 = ch, ch * 2, ch * 3
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, c1, 3, padding=1), ResBlock(c1, 1))
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = ResBlock(c2, 1)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid = ResBlock(c3, 1)
        self.up2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.dec2 = ResBlock(c2, 1)
        self.up1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.dec1 = ResBlock(c1, 1)

        # Per-pixel residual filter weights for (T, C, K) over (y - mu1)
        self.dmap = nn.Sequential(nn.Conv2d(c1, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, self.T * self.C * self.K, 1))
        nn.init.zeros_(self.dmap[-1].weight)
        nn.init.zeros_(self.dmap[-1].bias)

        self.pool = nn.AdaptiveAvgPool2d(3)
        nt_off = self.K * (self.K - 1) // 2
        n_y = self.T * self.C * self.K
        n_off = self.T * self.C * nt_off
        self.mlp = nn.Sequential(nn.Linear(c3 * 9 + 3 + n_y, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.out = nn.Linear(256, 2 * n_y + n_off)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.tril = torch.tril_indices(self.K, self.K, -1)

    def _tril(self, dev):
        c = getattr(self, '_tril_cache', None)
        if c is None or c[0] != dev:
            c = (dev, self.tril[0].to(dev), self.tril[1].to(dev))
            self._tril_cache = c
        return c[1], c[2]

    def forward(self, o, det):
        Y0 = o['Y'].float()                                                # [n, T, C, K]
        L0 = o['L0'].float()                                               # [n, T, C, K, K]
        n = Y0.shape[0]
        if n == 0:
            return dict(Y=Y0, Lb=L0)
        T, C, K, P = self.T, self.C, self.K, self.P
        inp, res, sc = _extract_4pi_features(o, det)                       # res: [n, T, C, P, P]
        y_sc = norm_photons(Y0).reshape(n, -1)

        pad_tot = (4 - P % 4) % 4
        p_lo = pad_tot // 2
        p_hi = pad_tot - p_lo

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16 and Y0.is_cuda):
            xin = F.pad(inp, (p_lo, p_hi, p_lo, p_hi), mode='replicate') if pad_tot else inp
            e1 = self.enc1(xin)
            e2 = self.enc2(F.gelu(self.down1(e1)))
            mid = self.mid(F.gelu(self.down2(e2)))
            u2 = F.interpolate(mid, size=e2.shape[-2:], mode='bilinear', align_corners=False)
            d2 = self.dec2(F.gelu(self.up2(torch.cat([u2, e2], 1))))
            u1 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
            d1_full = self.dec1(F.gelu(self.up1(torch.cat([u1, e1], 1))))
            hmap = d1_full[:, :, p_lo:p_lo + P, p_lo:p_lo + P] if pad_tot else d1_full
            df1 = F.gelu(self.dmap[0](hmap))
            h = self.pool(mid).flatten(1)
            hm = self.mlp(torch.cat([h, sc, y_sc], 1))

        d_raw = self.dmap[2](df1.float()).reshape(n, T, C, K, P * P)
        # Scale by W_eff peak and project out the emitter's own incoherent basis g0 (exact unit gain on isolated spots!)
        W = o['W'].float()                                                 # [n, C, K, P, P] or [n, T, C, K, P, P]
        W_exp = W[:, None] if W.dim() == 5 else W
        w_peak = W_exp.abs().amax((-2, -1), keepdim=True).reshape(n, W_exp.shape[1], C, K, 1).clamp(min=1e-6)
        D = d_raw * w_peak                                                 # [n, T, C, K, Q]
        Bt = o['Bt'].float()                                               # [n, Tg, C, Kt, P, P] or [n, Tg, C, Kt, Q]
        g0 = Bt[:, :, :, 0].reshape(n, Bt.shape[1], C, P * P) if Bt.dim() == 6 else Bt[:, :, :, 0, :]
        g0_n2 = g0.square().sum(-1, keepdim=True).clamp(min=1e-12)
        D = D - ((D * g0[:, :, :, None, :]).sum(-1, keepdim=True) / g0_n2[:, :, :, None, :]) * g0[:, :, :, None, :]
        dY_lin = (D * res.reshape(n, T, C, 1, P * P)).sum(-1)              # [n, T, C, K]

        q = self.out(hm.float())
        n_y = T * C * K
        sig0 = L0.diagonal(dim1=-2, dim2=-1).clamp(min=1e-3)
        dY_add = q[:, :n_y].reshape(n, T, C, K) * sig0
        a_diag = q[:, n_y:2 * n_y].reshape(n, T, C, K)
        nt_off = K * (K - 1) // 2
        a_off = q[:, 2 * n_y:].reshape(n, T, C, nt_off)
        ti, tj = self._tril(Y0.device)
        Y = Y0 + dY_lin + dY_add
        Lb = _apply_chol_refine(L0, a_diag, a_off, ti, tj)
        return dict(Y=Y, Lb=Lb)

    @torch.no_grad()
    def refine_out(self, o, det):
        ro = self.forward(o, det)
        out = dict(o)
        out['Y'] = ro['Y']
        out['Lb'] = ro['Lb']
        return out


def build_fourpi_intensity_net(arch, **kwargs):
    if arch == 'fourpi_resid_wls':
        return FourPiResidWLSNet(**kwargs)
    if arch == 'fourpi_intensity_unet':
        return FourPiIntensityUNet(**kwargs)
    raise ValueError(f'unknown 4Pi intensity net arch {arch!r}')


def save_fourpi_intensity_net(path, net, meta):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), p)
    p.with_suffix('.json').write_text(json.dumps(dict(meta, arch=net.arch), indent=1))


def load_fourpi_intensity_net(weights, meta=None, dev='cuda'):
    p = Path(weights)
    mp = Path(meta) if meta else p.with_suffix('.json')
    info = json.loads(mp.read_text())
    net = build_fourpi_intensity_net(info['arch'], **info['model']).to(dev).eval()
    net.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
    return net, info
