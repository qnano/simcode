"""Replay the eager pass-1 emitter workload on synthetic detector outputs (2026-11-21).

CUDA event times include window preparation, gathers, the network, output assembly and real queue-tail
padding. Both pass-1 queues pack candidates across detector batches and return the same pipeline columns.
Dense window maps live for one detector batch. The frame encoder sees each stride-three chunk once through its cache.
Detection, calibrated PSF rendering and movie I/O are outside the timer.
The profile is a separate instrumented replay so event hooks do not affect end-to-end timings.
"""
import argparse
import statistics
from collections import defaultdict

import torch
import torch.nn.functional as F

from simcode.emitter.model import EmitterNet, EmitterNetDense, EmitterNetDenseFrame, PP
from simcode.processing.inference_fast import QueuedFront


OUTPUTS = ('I', 'L', 'C', 'bg', 'lsxy', 'x', 'y', 'z', 'lsz', 'bz')


def replay(front, frames, starts, host_starts, nbr, candidates, density, windows, batch):
    n = len(candidates['w'])
    columns = {k: [] for k in OUTPUTS}
    if front._window:
        caches = front._frame_caches(frames, host_starts, windows)
        fifo = front._dense_fifo(batch, OUTPUTS, {'h': columns})
        dt = torch.arange(6, device=frames.device)
        for first in range(0, len(starts), windows):
            sl = slice(first, first + windows)
            rows = slice(first * density, (first + windows) * density)
            piece = {k: v[rows] for k, v in candidates.items()}
            x = frames[starts[sl, None] + dt]
            front._dense_piece(x, nbr[sl], None, piece, first, windows, batch, None, OUTPUTS, fifo, caches)
        fifo.finish()
    else:
        pad = (PP // 2,) * 4
        photons, neighbors = F.pad(frames, pad)[:, None], F.pad(nbr, pad)
        for first in range(0, n, batch):
            idx = torch.arange(first, first + batch, device=frames.device).clamp_max(n - 1)
            w, iy, ix, x, y, lg = (candidates[k][idx] for k in ('w', 'iy', 'ix', 'x', 'y', 'lg'))
            off, pt, nb, il, psf = front._inputs(photons, neighbors, starts, w, iy, ix, x, y, lg, None)
            out = front._head_call('h', pt, off, nb, il, psf)
            out['x'], out['y'] = x + out['dxy'][:, 0], y + out['dxy'][:, 1]
            for k in columns:
                columns[k].append(out[k][:min(batch, n - first)].float())
    return {k: torch.cat(parts) for k, parts in columns.items()}


def profile(front, run):
    """Adjacent events partition one whole replay on its CUDA stream. Times include intervening eager dispatch."""
    net = front.emitters['h']
    events = []
    handles = []

    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append((name, event))

    def before(layer, name):
        handles.append(layer.register_forward_pre_hook(lambda mod, args: mark(name)))

    def after(layer, name):
        handles.append(layer.register_forward_hook(lambda mod, args, out: mark(name)))

    before(net, 'gather/setup')
    if front._window:
        if front._frame:
            encoder = front._frame['h']
            def timed_encoder(frames):
                mark('gather/setup')
                result = encoder(frames)
                mark('frame encoder')
                return result
            front._frame['h'] = timed_encoder
        trunk = front._window['h']
        def timed_trunk(*args):
            mark('gather/setup')
            result = trunk(*args)
            mark('window fusion' if front._frame else 'window trunk')
            return result
        front._window['h'] = timed_trunk
        before(net.condition, 'condition inputs')
        before(net.wmap[0], 'condition conv')
    else:
        before(net.cin, 'condition inputs')
        before(net.wmap[0], 'patch trunk')
    before(net.down, 'wmap/dmap')
    before(net.mlp, 'down + scalars')
    after(net.mlp, 'MLP')
    after(net, 'readout')
    try:
        mark('start')
        run(front)
        mark('gather/setup')
        events[-1][1].synchronize()
    finally:
        for handle in handles:
            handle.remove()
        if front._window:
            front._window['h'] = trunk
        if front._frame:
            front._frame['h'] = encoder
    ms = defaultdict(float)
    for (_, a), (name, b) in zip(events, events[1:]):
        ms[name] += a.elapsed_time(b)
    return ms


@torch.inference_mode()
def benchmark(a):
    torch.manual_seed(215)
    fronts = {name: QueuedFront(None, {'h': net.cuda().eval()}, None) for name, net in
              [('patch', EmitterNet()), ('dense', EmitterNetDense()), ('dense_frame', EmitterNetDenseFrame())]}
    count = a.windows * a.det_batches
    host_starts = range(0, 3 * count, 3)
    starts = torch.tensor(host_starts, device='cuda')
    frames = torch.rand(3 * count + 3, a.size, a.size, device='cuda') * 100
    nbr = torch.rand(count, 2, a.size, a.size, device='cuda')
    print(torch.cuda.get_device_name(), f'eager bf16, {a.size}x{a.size}, {a.det_batches} batches of {a.windows} windows,'
          f' head batch {a.head_batch}, median of {a.repeats}', flush=True)
    print('candidates/window  patch_ms/window  dense_ms/window  dense_frame_ms/window')
    for density in a.densities:
        w = torch.arange(count, device='cuda').repeat_interleave(density)
        iy, ix = torch.randint(a.size, (2, len(w)), device='cuda')
        xy = torch.rand(2, len(w), device='cuda') - 0.5
        piece = dict(w=w, iy=iy, ix=ix, x=ix + xy[0], y=iy + xy[1], lg=torch.rand_like(xy[0]))
        def run(front):
            return replay(front, frames, starts, host_starts, nbr, piece, density, a.windows, a.head_batch)
        times = defaultdict(list)
        for rep in range(1 + a.repeats):
            names = list(fronts)
            shift = rep % len(names)
            for name in names[shift:] + names[:shift]:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                run(fronts[name])
                end.record()
                end.synchronize()
                if rep:
                    times[name].append(begin.elapsed_time(end) / count)
        print(f'{density:17d}', *(f'{statistics.median(times[name]):16.3f}' for name in fronts), flush=True)
        if density == a.profile_density:
            for name, front in fronts.items():
                pieces = profile(front, run)
                print(f"profile {name} at {density} (ms/window)", {k: round(t / count, 3) for k, t in pieces.items()}, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--densities', type=int, nargs='+', default=[25, 50, 100, 200, 400])
    ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--windows', type=int, default=16, help='windows per detector batch')
    ap.add_argument('--det-batches', type=int, default=10, help='detector batches per chunk (160 windows by default, <=2.4% head padding)')
    ap.add_argument('--head-batch', type=int, default=4096)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--profile-density', type=int, default=200)
    a = ap.parse_args()
    if min(*a.densities, a.windows, a.det_batches, a.size, a.head_batch, a.repeats) < 1:
        ap.error('counts must be positive')
    benchmark(a)
