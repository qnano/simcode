"""Count the patch pixels processed on a pass-1 movie chunk (2026-11-21).

Use the queued front's window grid, padded chunk bounds, sub-pixel NMS, top-k and emitter threshold.
Count every selected patch including its zero-padded border. Both designs see six frames so T cancels.
"""
import argparse
import torch

from simcode.detector.model import crop_arguments, load
from simcode.detector.select import select_subpixel
from simcode.emitter.model import NBR_PMIN, PP
from simcode.io.movie import open_movie
from simcode.processing.common import CAND_PMIN, chunk_read_plan, load_calib


@torch.inference_mode()
def report(det, frames, batch, origin=(0, 0)):
    windows = frames.unfold(0, 6, 3).movedim(-1, 1)
    S = frames.shape[-1]
    total = 0
    print('batch windows candidates patch_pixels window_pixels redundancy')
    for start in range(0, len(windows), batch):
        x = windows[start:start + batch].contiguous()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            d = det(x, **crop_arguments(det, origin))
        c = select_subpixel(d['logit'].float(), d['dxy'].float(), int(640 * S**2 / 64**2),
                            p_min=NBR_PMIN, fixed_iterations=True)
        n = int((c['logit'].sigmoid() >= CAND_PMIN).sum())
        total += n
        pixels = len(x) * S**2
        print(start // batch, len(x), n, n * PP**2, pixels, f'{n * PP**2 / pixels:.3f}')
    pixels = len(windows) * S**2
    print('overall', len(windows), total, total * PP**2, pixels, f'{total * PP**2 / pixels:.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--movie', required=True)
    ap.add_argument('--detector', required=True)
    ap.add_argument('--calib', help='camera calibration for ADU input (omit for a photon movie)')
    ap.add_argument('--crop', type=int, nargs=3, default=(5, 5, 110), metavar=('X', 'Y', 'SIZE'))
    ap.add_argument('--margin', type=int, default=5)
    ap.add_argument('--pad', type=int, default=12)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--frames', type=int, default=96)
    ap.add_argument('--det-batch', type=int, default=8)
    a = ap.parse_args()
    movie = open_movie(a.movie)
    lo, hi, y, x, size = chunk_read_plan(movie, [a.first], a.frames, movie.n, a.crop, a.margin, a.pad)[0]
    if a.first < 0 or hi - lo < 6 or size <= 0 or a.det_batch <= 0:
        ap.error('need at least one six-frame window, a nonempty region and a positive detector batch')
    data = torch.as_tensor(movie.read(lo, hi, y, x, size), device='cuda', dtype=torch.float32)
    if a.calib:
        cal = load_calib(a.calib)
        data = (data - torch.as_tensor(cal['offset'][y:y+size, x:x+size], device='cuda')) * cal['gain']
    det, _ = load(a.detector)
    report(det, data, a.det_batch, origin=(x, y))
