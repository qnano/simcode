"""Laptop emitter-only forward costs at P1's field size and mean matched-candidate count."""
import argparse
import json
import statistics

import torch
from torch import nn
from types import SimpleNamespace
from simcode import psf as psf_models

from examples.u2c_study import ARMS, model_args
from simcode.emitter.model import PSFCol, apply_to_candidates, build_emitter


PARTS = ('frame', 'context', 'projection_gather', 'head', 'readout')


def part(name):
    if name.startswith('encoder.'):
        return 'frame'
    if name.startswith('context.output.'):
        return 'projection_gather'
    if name.startswith('context.'):
        return 'context'
    if name.startswith(('out.', 'wmap.2.', 'dmap.2.')):
        return 'readout'
    return 'head'


@torch.inference_mode()
def profile(arm, repeats):
    torch.manual_seed(1)
    net = build_emitter(model_args(arm), False).cuda().eval()
    batch, side, count = 4, 96, 108
    fr = torch.rand(batch, 6, side, side, device='cuda') * 100
    nbr = torch.rand_like(fr[:, :2])
    b = torch.arange(count, device='cuda') % batch
    iy, ix = torch.randint(16, side - 16, (2, count), device='cuda')
    x, y = ix + torch.rand_like(ix, dtype=torch.float) - 0.5, iy + torch.rand_like(iy, dtype=torch.float) - 0.5
    p = torch.rand_like(x)
    calib = 'models/m1809/calib_1809_2_psf_v4_axis.psf.zip'
    col = None
    if net.readout_mode == 'psf':
        # The spline renderer uses the knots' version counter to cache its volume.
        with torch.inference_mode(False):
            col = PSFCol(SimpleNamespace(psf=psf_models.calib_psf(calib, 21, device='cuda')))

    def forward():
        return apply_to_candidates(net, col, fr, None, b, iy, ix, x, y, nbr, p)

    params = dict.fromkeys(PARTS, 0)
    mac = dict.fromkeys(PARTS, 0)
    for name, tensor in net.named_parameters():
        params[part(name)] += tensor.numel()

    def count_macs(name):
        def hook(module, inputs, out):
            mac[part(name + '.weight')] += out.numel() * module.weight[0].numel()
        return hook

    handles = [layer.register_forward_hook(count_macs(name)) for name, layer in net.named_modules()
               if isinstance(layer, (nn.Conv2d, nn.Linear))]
    forward()
    for handle in handles:
        handle.remove()
    for _ in range(12):
        forward()
    torch.cuda.synchronize()

    def event():
        return torch.cuda.Event(enable_timing=True)

    # apply_to_candidates extracts raw photon patches before the shared frame pass.
    # Add that first interval to projection/gather. End the head at the fp32 readout.
    stamps = []
    def mark(index):
        def hook(*args):
            stamps[index].record()
        return hook

    handles = [net.encoder.register_forward_hook(mark(2)),
               net.context.output.register_forward_pre_hook(mark(3)),
               net.register_forward_pre_hook(mark(4))]
    original_encode = net.encode_frames
    def encode(*args, **kwargs):
        stamps[1].record()
        return original_encode(*args, **kwargs)
    net.encode_frames = encode
    original_readout = net.readout
    def readout(*args):
        stamps[5].record()
        return original_readout(*args)
    net.readout = readout
    if net.readout_mode == 'free':
        handles.append(net.out.register_forward_pre_hook(mark(5)))
    records = []
    for _ in range(repeats):
        stamps = [event() for _ in range(7)]
        stamps[0].record()
        forward()
        stamps[6].record()
        records.append(stamps)
    torch.cuda.synchronize()
    times = {key: [] for key in PARTS}
    for e in records:
        ms = lambda a, b: e[a].elapsed_time(e[b])
        for key, value in zip(PARTS, (ms(1, 2), ms(2, 3), ms(0, 1) + ms(3, 4), ms(4, 5), ms(5, 6))):
            times[key].append(value)
    for handle in handles:
        handle.remove()
    net.readout, net.encode_frames = original_readout, original_encode
    # Rank variants using the ordinary forward with all instrumentation removed.
    records = []
    for _ in range(repeats):
        begin, end = event(), event()
        begin.record()
        forward()
        end.record()
        records.append((begin, end))
    torch.cuda.synchronize()
    return dict(arm=arm, gpu=torch.cuda.get_device_name(), torch=torch.__version__, windows=batch, side=side,
                candidates=count, repeats=repeats, params=params, mac=mac,
                median_ms={k: statistics.median(values) for k, values in times.items()},
                forward_ms=statistics.median(a.elapsed_time(b) for a, b in records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('U2C', *ARMS), default='U2C')
    parser.add_argument('--repeats', type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(profile(args.arm, args.repeats)))
