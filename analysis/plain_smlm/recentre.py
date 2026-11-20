"""Lateral re-centring of a refined (free-knot) spline PSF on its vectorial base: in-situ blinking data do not fix the
lateral origin of the PSF at each z (a z-dependent shift is absorbed by every spot's own x, y), so the free-knot refinement
can drift it. Per knot plane z_k: d(z_k) = centroid of the refined PSF - centroid of the vectorial PSF (both rendered at
x = y = 0 on the same ROI), smoothed over 5 planes; the plane's B-spline coefficients are shifted by -d (Fourier shift of
the coefficient array; exact for the band-limited coefficient planes up to the periodic edge, which is ~0 there). The
shape is unchanged; the centroid-vs-z follows the vectorial model. Writes <out>.psf.zip (same camera / source) and
reports the centroid differences before / after.
usage: python analysis/plain_smlm/recentre.py <refined.psf.zip> <base calib.json> <out prefix>"""
import json, sys, zipfile
import numpy as np, torch
from simcode import psf as spsf


def centroids(p, zs, R=27):
    p = p.resized(R) if p.roisize != R else p
    o = torch.arange(R, device='cuda', dtype=torch.float32) - (R - 1) / 2
    pos = torch.stack([torch.zeros_like(zs), torch.zeros_like(zs), zs], 1)
    with torch.no_grad():
        im = torch.cat([p.render(pos[i:i + 64]) for i in range(0, len(pos), 64)])
    s = im.sum((1, 2))
    return torch.stack([(im.sum(1) * o).sum(1) / s, (im.sum(2) * o).sum(1) / s], 1)


def main():
    src, base, out = sys.argv[1:4]
    R = 27
    p = spsf.PSF.load(src, device='cuda')
    v = spsf.vectorial_psf(base, R)
    zl = p.z_range
    zs = p.zs.float().to('cuda').clamp(zl[0], zl[1])
    d = (centroids(p, zs, R) - centroids(v, zs, R)).cpu().numpy()                     # px [nz, 2]
    k = np.ones(5) / 5
    ds = np.stack([np.convolve(np.pad(d[:, i], 2, mode='edge'), k, 'valid') for i in range(2)], 1)
    K = p.knots[0].clone()
    nz, nv, nu = K.shape
    fy = torch.fft.fftfreq(nv, device=K.device)[:, None]; fx = torch.fft.fftfreq(nu, device=K.device)[None, :]
    S = p.S
    for i in range(nz):
        sx, sy = float(ds[i, 0]) * S, float(ds[i, 1]) * S                               # knots
        ph = torch.exp(2j * np.pi * (fx * sx + fy * sy))
        K[i] = torch.fft.ifft2(torch.fft.fft2(K[i].double()) * ph).real.float()
    q = spsf.PSF.load(src, device='cuda')
    q.knots = K[None]
    zc = torch.linspace(zl[0] + 0.1, zl[1] - 0.1, 9, device='cuda')
    before = (centroids(p, zc, R) - centroids(v, zc, R)).cpu().numpy() * [117.0, 127.0]
    after = (centroids(q, zc, R) - centroids(v, zc, R)).cpu().numpy() * [117.0, 127.0]
    print('z', np.round(zc.cpu().numpy(), 2).tolist())
    print('refined - vectorial centroid (nm) before', np.round(before).astype(int).tolist())
    print('after', np.round(after).astype(int).tolist())
    with zipfile.ZipFile(src) as z:
        meta = json.loads(z.read('psf.json').decode('utf-8'))
    c = json.load(open(base))
    cam = c['camera']
    C = spsf.Camera(gain_e_per_adu=cam['gain_e_per_adu'], offset_adu=cam['offset_adu'], readnoise_e=cam['readnoise_e'], type='emccd', excess_noise=2.0)
    spsf.save_zip(out + '.psf.zip', q, source=spsf.vectorial_psf(base, q.Pl), camera=C,
                  provenance=dict(meta.get('provenance') or {}, recentred=dict(from_zip=src, base=base, note=__doc__.split('\n')[0],
                                  shift_px=ds.tolist())),
                  acquisition=meta.get('acquisition'))
    json.dump(dict(z=zc.cpu().numpy().tolist(), before_nm=before.tolist(), after_nm=after.tolist()), open(out + '_recentre.json', 'w'), indent=1)
    print('written', out + '.psf.zip')


if __name__ == '__main__':
    main()
