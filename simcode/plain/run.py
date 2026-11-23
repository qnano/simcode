"""
Processing of a movie with the plain-SMLM networks (simcode/plain/train.py): windows of T = 3 frames [t-1, t, t+1] at every
frame t (stride 1; at the first / last frame the missing neighbour is the frame itself), detector -> candidates (p >= 0.2
for the neighbour map) -> emitter network -> ONE row per candidate of frame t with p >= run.p_min. No pattern, no solve:
the position is the emitter network's position prior (x, y, z | x, y) with its covariance. run.dedupe_px > 0: same-frame
duplicate suppression of those rows (dedupe_rows: of two rows < dedupe_px px apart, final x, y, the one with the lower p is
dropped; one pass); the detector's 0.7 px point-NMS leaves duplicate rows of one emitter at p 0.2 .. 0.5, so a lower p_min
only pays with it (gap diagnostics 2026-11-21: p_min 0.4 + dedupe_px 1.0 raised the bench Jaccard by 0.01 .. 0.07).

Columns (Dataset.from_columns, n_frames = 1): frame, x, y (px, pixel-centre convention: x = column index), z (px of the
lateral pixel, the PSF's z: nominal stage z relative to the bead focus for the astigmatic challenge PSF; z_um = z *
pixel_nm / 1000), sx, sy, sz (sd, px; sz marginal over x, y), cov_xz, cov_yz (px^2), photons = I_t (photoelectrons in
frame t), sphot (its sd), I [n, T] (all window frames), bg (frame t, e-/px), p (detector probability), x_det, y_det.
Table -> <out>/locs_plain.hdf5 (+ <out>/locs_plain_info.json).
usage: python -m simcode.plain.run --config <plain.yaml> --model <dir with detector.pt, emitter.pt> --movie <tif> [<tif> ...]
       --out <dir> [--frames f0:f1] [--sim <npz of a simulated movie>]
"""
import argparse, json, os, time
import numpy as np, torch
from simcode.emitter import model as emodel
from simcode.plain import config as pconf
from simcode.plain.train import Template, plain_candidates

dev = 'cuda'


def load_model(d):
    if os.path.isdir(d):
        return emodel.load_pair(os.path.join(d, 'detector.pt'), os.path.join(d, 'emitter.pt'))
    paths = os.fspath(d).split(',', 1)
    if len(paths) == 1:
        return emodel.load_pair(None, paths[0])
    return emodel.load_pair(*paths)


@torch.no_grad()
def dedupe_rows(b, x, y, p, r):
    """keep mask [N] of rows (window b, position x, y px, probability p): a row is dropped if a row of the same window with
    a higher p (ties: the later index) lies < r px from it (one pass: a dropped row still suppresses); r <= 0: all kept"""
    keep = torch.ones(len(b), dtype=torch.bool, device=b.device)
    if r <= 0 or len(b) < 2: return keep
    pp = p.float() + 1e-7 * torch.arange(len(b), device=b.device, dtype=torch.float32) / max(len(b), 1)
    for bi in torch.unique(b):
        ii = torch.nonzero(b == bi)[:, 0]
        if len(ii) < 2: continue
        q = torch.stack([x[ii].float(), y[ii].float()], 1)
        close = torch.cdist(q, q) < r
        keep[ii[(close & (pp[ii][None, :] > pp[ii][:, None])).any(1)]] = False
    return keep


@torch.no_grad()
def localize(det, head, col, win, f_idx, p_min, chunk=16384, dedupe_px=0.0, *, frame_cache=None, proposal_floor=None):
    """win [B,T,H,W] photoelectrons, f_idx [B] frame of each window -> dict of numpy columns"""
    T = win.shape[1]; tc = T // 2
    shared = bool(getattr(det, "shared_frame_ch", 0))
    encoded = frame_cache.windows() if shared and frame_cache is not None else None
    dd = emodel.detector_maps(det, win, encoded=encoded, return_features=isinstance(head, emodel.EmitterNetDenseDet))
    cc, nbr, _ = plain_candidates(dd)
    if proposal_floor is not None:
        from simcode.detector.select import select_subpixel
        cc = select_subpixel(dd['logit'].float(), dd['dxy'].float(), 1024, p_min=proposal_floor, radius=.7)
    kp = torch.isfinite(cc['logit']) & (torch.sigmoid(cc['logit']) >= p_min)
    b, iy, ix, x, y, lg = (cc[k][kp] for k in ('b', 'iy', 'ix', 'x', 'y', 'logit'))
    p = torch.sigmoid(lg.float())
    if not len(b): return None
    if frame_cache is None or shared:
        features = emodel.shared_features(head, win, nbr, det_features=dd.get('features'))
    else:
        features = head.fuse_windows(frame_cache.windows(), head.window_context(win, nbr))
    R = {}
    for s in range(0, len(b), chunk):
        sl = slice(s, s + chunk)
        o = emodel.apply_to_candidates(head, col, win, None, b[sl], iy[sl], ix[sl], x[sl], y[sl], nbr, p[sl], features)
        sx, sy = o['lsxy'][:, 0].exp(), o['lsxy'][:, 1].exp()
        bx, by = o['bz'][:, 0], o['bz'][:, 1]
        SII = o['C'] @ o['C'].transpose(1, 2) + o['L'] @ o['L'].transpose(1, 2)
        cols = dict(frame=f_idx[b[sl]], x=o['x'], y=o['y'], z=o['z'], sx=sx, sy=sy,
                    sz=(o['lsz'].exp() ** 2 + (bx * sx) ** 2 + (by * sy) ** 2).sqrt(), cov_xz=bx * sx ** 2, cov_yz=by * sy ** 2,
                    photons=o['I'][:, tc], sphot=SII[:, tc, tc].clamp(min=0).sqrt(), I=o['I'], bg=o['bg'][:, tc], p=p[sl],
                    x_det=x[sl], y_det=y[sl])
        if dedupe_px > 0: cols['_b'] = b[sl]
        for k, v in cols.items(): R.setdefault(k, []).append(v.float().cpu().numpy() if k not in ('frame', '_b') else v.cpu().numpy())
    R = {k: np.concatenate(v) for k, v in R.items()}
    if dedupe_px > 0:
        t = lambda k: torch.from_numpy(R[k])
        kp = dedupe_rows(t('_b'), t('x'), t('y'), t('p'), dedupe_px).numpy()
        R = {k: v[kp] for k, v in R.items() if k != '_b'}
    return R


def windows(fr, T):
    """frames [n + 2h, H, W] (h = T // 2 context frames on each side) -> windows [n, T, H, W]"""
    h = T // 2
    return torch.stack([fr[i:i + len(fr) - 2 * h] for i in range(T)], 1)


def process(c, model, reader, out, frames=None, to_e=None, log=print):
    from simcode.dataset import Dataset
    os.makedirs(out, exist_ok=True)
    det, head = load_model(model)
    col = Template.of_config(c) if emodel.uses_psf(head) else None
    T = c['window']; h = T // 2; r = c['run']
    f0, f1 = frames or (0, reader.n)
    cam = c['camera']
    to_e = to_e or (lambda a: (a - cam['offset']) / cam['adu_per_e'])
    R = []; t0 = time.time(); B = r['batch']
    cache = None
    if getattr(det, "shared_frame_ch", 0) or isinstance(head, emodel.EmitterNetDenseFrame):
        from simcode.emitter.frame_cache import FrameFeatureCache
        cache = FrameFeatureCache(None, range(f0-h, f1-h), B, T, det.encode_frames if getattr(det, "shared_frame_ch", 0) else head.encode_frames, frame_count=reader.n)
    for s in range(f0, f1, B):
        e = min(s + B, f1)
        idx = np.clip(np.arange(s - h, e + h), 0, reader.n - 1)
        a0, a1 = int(idx.min()), int(idx.max()) + 1
        raw = reader.read(a0, a1)[idx - a0]
        fr = torch.from_numpy(to_e(raw.astype(np.float32))).to(dev)
        if cache is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(getattr(det, "shared_frame_ch", 0))):
                cache.advance(fr, first=s-h)
        q = localize(det, head, col, windows(fr, T), torch.arange(s, e, device=dev), r['p_min'],
                     dedupe_px=float(r.get('dedupe_px') or 0.0), frame_cache=cache)
        if q is not None: R.append(q)
        if (s - f0) // B % 200 == 0:
            n = sum(len(v['x']) for v in R)
            log(f'frames {s}-{e} / {f1}: {n} rows, {time.time() - t0:.0f} s')
    C = {k: np.concatenate([q[k] for q in R]) for k in R[0]}
    meta = dict(px_nm=c['pixel_nm'], **({'pixel_nm_y': c['pixel_nm_y']} if c.get('pixel_nm_y') else {}), tag='plain_smlm', kind='plain', window_context=T, model=os.path.abspath(model),
                psf=c['psf'][0], p_min=r['p_min'], dedupe_px=float(r.get('dedupe_px') or 0.0), z_unit='px of the lateral pixel; z_um = z * pixel_nm / 1000 (PSF z: nominal stage z)',
                image_size=list(reader.shape), frames=[int(f0), int(f1)])
    ds = Dataset.from_columns(C, meta, window=1)
    path = os.path.join(out, 'locs_plain.hdf5')
    ds.save(path)
    info = dict(meta, n=len(C['x']), seconds=round(time.time() - t0, 1), per_frame=len(C['x']) / max(f1 - f0, 1))
    json.dump(info, open(os.path.join(out, 'locs_plain_info.json'), 'w'), indent=1)
    log(f'written {path}: {len(C["x"])} rows, {time.time() - t0:.0f} s')
    return path


class ArrayReader:
    """an in-memory movie [n, H, W] (photoelectrons or ADU) with the read interface"""
    def __init__(self, a):
        self.a = a; self.n = len(a); self.shape = a.shape[1:]

    def read(self, f0, f1):
        return self.a[f0:f1]


def main(argv=None):
    ap = argparse.ArgumentParser(description='plain-SMLM processing of a movie')
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', required=True, help='model dir (detector.pt, emitter.pt) or "<detector.pt>,<emitter.pt>"')
    ap.add_argument('--movie', nargs='*', default=[])
    ap.add_argument('--sim', default='', help='a simulated movie npz (frames in photoelectrons; simcode.plain.bench)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', default='')
    ap.add_argument('--offsets_cache', default='', help='directory for the TIFF page-offset cache')
    ap.add_argument('--read_caches', default='', help='comma list of directories with existing page-offset caches (read only)')
    a = ap.parse_args(argv)
    from simcode.util.proctitle import set_title; set_title('plain-run')
    c = pconf.load(a.config)
    if a.sim:
        z = np.load(a.sim); reader = ArrayReader(z['frames']); to_e = lambda v: v
    else:
        from simcode.plain.movie import PageStackMovie
        reader = PageStackMovie(a.movie, a.offsets_cache or None, [d for d in a.read_caches.split(',') if d]); to_e = None
    fr = tuple(int(v) for v in a.frames.split(':')) if a.frames else None
    process(c, a.model, reader, a.out, fr, to_e)


if __name__ == '__main__':
    main()
