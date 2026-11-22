"""Official DECODE acquisition in its native Python environment. The stream contains raw photon frames and original rows."""
import argparse
import contextlib
import io
import struct
import sys
from pathlib import Path

import numpy as np
import torch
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


def acquisition(p, frames):
    p.HyperParameter.pseudo_ds_size = frames - 1  # DECODE samples an inclusive frame interval.
    return setup_random_simulation(p)[0]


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

