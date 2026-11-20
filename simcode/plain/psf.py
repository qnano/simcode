"""
PSF of the plain-SMLM mode: a measured 3D PSF stored as a spline table (torch-psf SplinePSF, Catmull-Rom on pixel values)
in a torch-psf psf.zip with the camera block, read by simcode.psf.calib_psf / load_psf below.

Source format converted here: the knot tables of the earlier bead / in-situ calibrations of the SMLM challenge data
(a dict {'knots' [nz, n, n], 'S' (knots per px), 'hz' (um per plane), 'z0' (um of plane 0), 'zpad', ...}; the knot
convention is torch-psf's SplinePSF(kernel='catmull', value='pixel'): the same origin u0 = -(c S + S - 1) / S, plane z0 + k hz).
z of such a PSF = the nominal stage position (um) relative to the bead focus (astigmatic PSF, z in -0.8 .. 0.8 um).

The zip (torch-psf docs/PSF_FORMAT.md): channel 0 = type 'spline_table' (the knots), camera block = the camera
conversion (EMCCD: gain_e_per_adu = photoelectrons per ADU incl. the EM gain, offset_adu, readnoise_e, excess_noise),
acquisition block {'pixel_nm', 'z_range_um', 'z_convention', 'plain_smlm': 1}, provenance {'source', 'note'}.

  convert(knots_pt, out_zip, camera=dict(...), pixel_nm=..., note=...)   python -m simcode.plain.psf <knots.pt> <out.psf.zip> ...
  load_psf(path, roisize, device)     -> SplinePSF (simcode.psf.PSF.load) for the ROI size
  read_meta(path)                     -> dict(camera=..., acquisition=..., provenance=...)
"""
import argparse, json, zipfile
import torch
from simcode import psf as spsf


def knots_to_spline(d, roisize=23, device='cuda'):
    """knot-table dict (module doc) -> torch-psf SplinePSF (catmull / pixel)"""
    K = torch.as_tensor(d['knots']).float()
    S, hz, z0 = int(d['S']), float(d['hz']), float(d['z0'])
    zpad = int(d.get('zpad', 2))
    zlo, zhi = z0 + zpad * hz, z0 + (K.shape[0] - 1 - zpad) * hz
    return spsf.SplinePSF(roisize, (zlo, zhi), oversample=S, dz_um=hz, zpad=zpad, knots=K, knot_z0_um=z0,
                          **spsf.spline_kind('catmull', 'pixel'), device=device)


def convert(src, out, camera, pixel_nm, note='', z_convention='nominal stage z (um) relative to the bead focus', roisize=23):
    d = torch.load(src, map_location='cpu', weights_only=False)
    p = knots_to_spline(d, roisize, device='cpu')
    cam = spsf.Camera(**camera)
    acq = dict(pixel_nm=float(pixel_nm), z_range_um=[float(p.zlo), float(p.zhi)], z_convention=z_convention, plain_smlm=1)
    prov = dict(source=str(src), note=note, knot_meta={k: (v if isinstance(v, (int, float, str)) else str(v))
                                                      for k, v in d.items() if k not in ('knots', 'noise')})
    spsf.save_zip(out, p, camera=cam, provenance=prov, acquisition=acq)
    return out


def read_meta(path):
    with zipfile.ZipFile(path) as z:
        m = json.loads(z.read('psf.json').decode('utf-8'))
    return dict(camera=m.get('camera') or {}, acquisition=m.get('acquisition') or {}, provenance=m.get('provenance') or {},
                type=m['channels'][0]['type'])


def load_psf(path, roisize=23, device='cuda'):
    """the SplinePSF of a plain-SMLM psf.zip (or of a knot-table .pt) for roisize x roisize ROIs"""
    if str(path).endswith('.pt'):
        return knots_to_spline(torch.load(path, map_location='cpu', weights_only=False), roisize, device)
    p = spsf.PSF.load(str(path), device=device)
    return p if p.roisize == roisize else p.resized(roisize)


def main(argv=None):
    ap = argparse.ArgumentParser(description='knot-table PSF (.pt) -> psf.zip of the plain-SMLM mode')
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--gain_adu_per_e', type=float, required=True, help='ADU per photoelectron (EMCCD: EM gain included)')
    ap.add_argument('--offset', type=float, required=True)
    ap.add_argument('--readnoise_adu', type=float, default=0.0)
    ap.add_argument('--excess', type=float, default=1.0, help='excess noise factor F^2 (EMCCD: 2)')
    ap.add_argument('--type', default='emccd')
    ap.add_argument('--pixel_nm', type=float, required=True)
    ap.add_argument('--note', default='')
    a = ap.parse_args(argv)
    g = 1.0 / a.gain_adu_per_e
    cam = dict(gain_e_per_adu=g, offset_adu=a.offset, readnoise_e=a.readnoise_adu * g, type=a.type, excess_noise=a.excess)
    print('written', convert(a.src, a.out, cam, a.pixel_nm, a.note))


if __name__ == '__main__':
    main()
