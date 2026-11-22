"""Adapter from DECODE's raw photon frames and emitter IDs to plain training windows."""
import atexit
import io
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

from simcode.simulate.targets import gt_nn, match_gt


def windows(frames, bg, frame, ident, xyz, phot):
    """Preserve the image array. In upstream DECODE xyz[:, 0] indexes image rows."""
    nb, side = len(frames) // 3, frames.shape[-1]
    middle = np.flatnonzero(frame % 3 == 1)
    stride = int(ident.max()) + 1 if len(ident) else 1
    keys = frame.astype(np.int64) * stride + ident
    order = np.argsort(keys)
    query = (frame[middle, None] + np.arange(-1, 2)) * stride + ident[middle, None]
    intensities = np.zeros(query.shape, dtype=phot.dtype)
    if len(keys):
        index = order[np.searchsorted(keys[order], query).clip(max=len(keys) - 1)]
        found = keys[index] == query
        intensities[found] = phot[index[found]]
    gt = dict(fov=frame[middle] // 3, id=ident[middle], x=xyz[middle, 1], y=xyz[middle, 0],
              z=xyz[middle, 2], phot=intensities, onf=(intensities > 0).astype('float32'))
    return frames.reshape(nb, 3, side, side), bg.reshape(nb, 3, side, side), gt


class DecodeSim:
    def __init__(self, config, side):
        args = [config['python'], '-u', str(Path(__file__).with_name('decode_source.py')), config['data'], str(side)]
        self.worker = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        atexit.register(self.close)

    def close(self):
        if self.worker.stdout and not self.worker.stdout.closed:
            self.worker.stdout.close()
        if self.worker.stdin and not self.worker.stdin.closed:
            self.worker.stdin.close()
        self.worker.wait()

    def scene(self, nb):
        seed = int(torch.randint(2**31 - 1, (1,)))
        self.worker.stdin.write(f'{nb} {seed}\n'.encode())
        self.worker.stdin.flush()
        header = self.worker.stdout.read(8)
        if len(header) != 8:
            raise RuntimeError(f'DECODE simulator stopped, exit code {self.worker.wait()}')
        size, = struct.unpack('<Q', header)
        with np.load(io.BytesIO(self.worker.stdout.read(size)), allow_pickle=False) as packet:
            fr, bg, gt = windows(*(packet[k] for k in packet.files))
        return dict(nb=nb, frames=torch.from_numpy(fr).cuda(), bg=torch.from_numpy(bg).cuda(),
                    gt={k: torch.from_numpy(v).cuda() for k, v in gt.items()})

    @staticmethod
    def z_px(z_nm):
        return z_nm / 100.


def complete_positives(g, label, ign, tid, off):
    """Resolve the rare remaining collision after the detector's first two placement passes."""
    height, width = tid.shape[-2:]
    px, py = g['x'].round(), g['y'].round()
    missing = (g['phot'][:, 0] >= 100) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
    missing[tid[tid >= 0]] = False
    for i in torch.where(missing)[0]:
        b = g['fov'][i]
        yy, xx = torch.where(tid[b] < 0)
        nearest = ((xx-g['x'][i]).square() + (yy-g['y'][i]).square()).argmin()
        y, x = yy[nearest], xx[nearest]
        tid[b,y,x], label[b,y,x], ign[b,y,x] = i, 1., False
        off[b,:,y,x] = torch.stack((g['x'][i]-x, g['y'][i]-y))


def _second_pass(labels, missing, candidates, first, side, radius):
    """Match the remaining rows within each FOV. Each detector cell proposes one candidate."""
    from scipy.optimize import linear_sum_assignment
    available = torch.isfinite(candidates['logit'])
    if first is not None:
        def cell(rows):
            return (rows['b'] * side + rows['iy']) * side + rows['ix']
        available &= ~torch.isin(cell(candidates), cell(first))
    ci, gi = [], []
    for fov in labels['fov'][missing].unique():
        c = torch.where(available & (candidates['b'] == fov))[0]
        g = torch.where(missing & (labels['fov'] == fov))[0]
        if not len(c):
            continue
        d2 = ((candidates['x'][c, None] - labels['x'][g])**2 +
              (candidates['y'][c, None] - labels['y'][g])**2).cpu().numpy()
        valid = d2 < radius**2
        # One inadmissible edge costs more than any possible sum of admissible costs.
        i,j = linear_sum_assignment(np.where(valid, d2, (min(d2.shape)+1)*radius**2))
        keep = valid[i,j]
        if keep.any():
            ci.append(c[i[keep]])
            gi.append(g[j[keep]])
    if not ci:
        return None
    ix = torch.cat(ci)
    return dict(g=torch.cat(gi), **{k:candidates[k][ix] for k in ('b','iy','ix','x','y')})


def training_matches(o, candidates, halo, dxy_range=0.5):
    """One loss row per central-frame label in the supervised pixel grid, including unmatched labels."""
    g = o['gt']
    side = o['frames'].shape[-1]
    px, py = g['x'].round().long(), g['y'].round().long()
    eligible = (g['phot'][:, 1] >= 100) & (px >= halo) & (py >= halo) & (px < side-halo) & (py < side-halo)
    ids = torch.where(eligible)[0]
    if not len(ids):
        return None
    labels = {k: v[ids] for k, v in g.items()}
    labels.update(onf=labels['onf'][:, 1:2], phot=labels['phot'][:, 1:2])
    matches = match_gt(dict(o, gt=labels), candidates, dev=ids.device, halo=0)
    # Sample real detector residuals with replacement; cold starts use subpixel jitter.
    missing = torch.ones_like(ids, dtype=torch.bool)
    if matches is not None:
        matches.pop('nn')  # Recomputed below against the full field.
        found = matches['g']
        missing[found] = False
    n_first = 0 if matches is None else len(matches['g'])
    n_second = 0
    if dxy_range > 1 and missing.any():
        second = _second_pass(labels, missing, candidates, matches, side, dxy_range)
        if second is not None:
            n_second = len(second['g'])
            missing[second['g']] = False
            matches = second if matches is None else {k:torch.cat((v,second[k])) for k,v in matches.items()}
            found = matches['g']
    rest = ids[missing]
    if len(rest):
        if matches is None:
            errors = .2 * torch.randn(len(rest), 2, device=ids.device)
        else:
            residual = torch.stack((matches['x']-labels['x'][found], matches['y']-labels['y'][found]), 1)
            errors = residual[torch.randint(len(found), (len(rest),), device=ids.device)]
        x = (g['x'][rest]+errors[:, 0]).clamp(-.49, side-.51)
        y = (g['y'][rest]+errors[:, 1]).clamp(-.49, side-.51)
        fallback = dict(b=g['fov'][rest], ix=px[rest], iy=py[rest], x=x, y=y, g=rest)
    if matches is None:
        result = fallback
    else:
        result = dict(matches, g=ids[found])
        if len(rest):
            result = {k: torch.cat((v, fallback[k])) for k, v in result.items()}
    result['nn'] = gt_nn(g, per_fov=True)[result['g']]
    result['seeded'] = missing.new_zeros(len(ids))
    result['second_pass'] = missing.new_zeros(len(ids))
    result['second_pass'][n_first:n_first+n_second] = True
    if len(rest):
        result['seeded'][-len(rest):] = True
    return result

