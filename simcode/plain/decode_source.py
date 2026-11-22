"""Official DECODE acquisition in its native Python environment. The stream contains raw photon frames and original rows."""
import argparse
import contextlib
import functools
import io
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from decode.simulation.psf_kernel import PSF
from decode.utils import param_io
from decode.neuralfitter.train.random_simulation import setup_random_simulation


def parameters(folder, side=40, density=1., device='cuda:0'):
    folder = Path(folder)
    p = param_io.ParamHandling().load_params(folder / 'param_lsnr_3d_as.yaml')
    p.InOut.calibration_file = str(folder / 'spline_calibration_3d_as_3dcal.mat')
    s = p.Simulation
    s.emitter_av *= density * (side / 40.) ** 2
    s.img_size = [side, side]
    for ext in (s.emitter_extent, s.psf_extent):
        ext[:2] = [[-.5, side - .5], [-.5, side - .5]]
    p.Hardware.device_simulation = device
    return param_io.autoset_scaling(p)


FIXED_POINT = 2. ** 32      # counts per photon


def repeatable_render(psf, xyz, weight, frame_ix=None, ix_low=None, ix_high=None):
    """DECODE's CubicSplinePSF.forward, with the same patches summed in integers.
    Its CUDA forward_frames adds overlapping emitters in a varying order: the last bits differ from call to call, and one of them
    can flip a Poisson draw. Integer sums don't depend on the order. Frames agree with upstream to float32 rounding."""
    xyz, weight, frame_ix, ix_low, ix_high = PSF.forward(psf, xyz, weight, frame_ix, ix_low, ix_high)
    n_frames = ix_high - ix_low + 1
    height, width = psf.img_shape
    if not len(xyz):
        return torch.zeros((n_frames, height, width))
    local, corner = psf.frame2roi_coord(xyz)
    local = psf.coord2impl(local)
    h, w = (int(v) for v in psf.roi_size_px)
    patches = psf._spline_impl.forward_rois(local[:, 0], local[:, 1], local[:, 2], weight)
    dev = psf._device
    values = torch.from_numpy(patches).to(dev).reshape(len(xyz), h, w)
    frame = frame_ix.to(dev).long()[:, None, None]
    row = corner[:, 0].to(dev).long()[:, None, None] + torch.arange(h, device=dev)[:, None]
    col = corner[:, 1].to(dev).long()[:, None, None] + torch.arange(w, device=dev)
    keep = (frame >= 0) & (frame < n_frames) & (row >= 0) & (row < height) & (col >= 0) & (col < width)
    index = (frame * height + row) * width + col
    counts = (values[keep].double() * FIXED_POINT).round().long()
    total = torch.zeros(n_frames * height * width, dtype=torch.long, device=dev).scatter_add_(0, index[keep], counts)
    return (total.double() / FIXED_POINT).float().reshape(n_frames, height, width).cpu()


def acquisition(p, frames):
    p.HyperParameter.pseudo_ds_size = frames - 1  # DECODE samples an inclusive frame interval.
    sim = setup_random_simulation(p)[0]
    sim.psf.forward = functools.partial(repeatable_render, sim.psf)
    return sim


def sample(sim, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    em, frames, bg = sim.sample()
    return em, frames.cpu(), bg.cpu()


def worker(args):
    stream = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        p = parameters(args.data, args.side, device=args.device)
        sims = {}
        for line in sys.stdin:
            batch, seed = map(int, line.split())
            if batch not in sims:
                sims[batch] = acquisition(p, 3 * batch)
            em, frames, bg = sample(sims[batch], seed)
            packet = io.BytesIO()
            np.savez(packet, *(t.cpu().numpy() for t in (frames, bg, em.frame_ix, em.id, em.xyz_px, em.phot)))
            stream.write(struct.pack('<Q', packet.tell()))
            stream.write(packet.getbuffer())
            stream.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data')
    parser.add_argument('side', type=int)
    parser.add_argument('--device', default='cuda:0')
    worker(parser.parse_args())

