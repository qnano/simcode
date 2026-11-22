"""Time the whole queued pass-1 front with controlled occupancy (2026-11-21).

Use a real randomly initialized U-Net and its offsets. Raising its classifier bias and choosing the
top-k count gives exactly the requested number of candidates after normal NMS, checked on every run.
CUDA events report each stream's elapsed work and the encompassing elapsed time including overlap.
The separate forward-only stem measurement runs without emitter competition or NMS.
"""
import argparse
from statistics import median

import torch

from simcode.detector.model import Detector
from simcode.emitter.model import EmitterNetDense, EmitterNetDenseFrame, EmitterNetDenseDet, PSFCol, build_emitter
from simcode.simulate.simulator import Simulator
from simcode.processing.inference_fast import QueuedFront, _Ev


def emitter_macs(head, side=128):
    """Convolution and linear MACs for one physical frame, one fusion, and one candidate (pass 1)."""
    frames = head.out.weight.new_zeros(1, head.T, side, side)
    nbr, pt = frames[:, :2], frames[..., :head.P, :head.P]
    off = frames.new_zeros(1, 2)
    macs = 0

    def count(layer, inputs, output):
        nonlocal macs
        macs += output.numel() * layer.weight[0].numel()

    hooks = [m.register_forward_hook(count) for m in head.modules()
             if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    frame = window = 0
    try:
        if isinstance(head, EmitterNetDenseFrame):
            encoded = head.encode_batch(frames[:, 0])
            frame, macs = macs, 0
            store = head.fuse_windows(encoded.repeat(1, head.T, 1, 1), head.window_context(frames, nbr))
        elif isinstance(head, EmitterNetDenseDet):
            store = head.window_features(frames, nbr, det_features=frames.new_zeros(1, head.det_ch, side, side))
        elif isinstance(head, EmitterNetDense):
            store = head.window_features(frames, nbr)
        if isinstance(head, EmitterNetDense):
            window, macs = macs, 0
            head(store[..., :head.P, :head.P], pt, off, pt[:, 0], compact=True)
        else:
            head(pt, None, off, nbrp=pt[:, :2])
        return frame, window, macs
    finally:
        for hook in hooks:
            hook.remove()


def detector_profile(det, frames):
    samples = []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    start, stem_start, stem_end, end = events
    macs = {}

    def count(name):
        def hook(conv, args, out):
            macs[name] = out.numel() * conv.weight[0].numel() // len(frames)
        return hook

    hooks = [m.register_forward_hook(count(name)) for name, m in det.named_modules() if isinstance(m, torch.nn.Conv2d)]
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            det(frames)
    finally:
        for hook in hooks:
            hook.remove()

    h0 = det.stem.register_forward_pre_hook(lambda *args: stem_start.record())
    h1 = det.stem.register_forward_hook(lambda *args: stem_end.record())
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(4):
                start.record()
                det(frames)
                end.record()
                end.synchronize()
                samples.append((start.elapsed_time(end), stem_start.elapsed_time(stem_end)))
    finally:
        h0.remove()
        h1.remove()
    cnn, stem = [median(col) / len(frames) for col in zip(*samples)]
    print(f'det_batch={len(frames)} detector CNN {cnn:.3f} ms/window, stem {stem:.3f} ({100*stem/cnn:.1f}%), '
          f'{sum(macs.values())/1e9:.5f} G detector MAC/window', flush=True)


@torch.no_grad()
def benchmark(batches, densities, windows, repeats, calib, streams=True, norms=('group',),
              architectures=('patch', 'dense', 'dense_frame', 'dense_det'), head_ch=16, head_blocks=0, readouts=('psf',)):
    torch.manual_seed(307)
    detectors = {}
    for norm in norms:
        torch.manual_seed(307)
        det = Detector(ch=(48, 96, 160), norm=norm).cuda().eval()
        det.head[-1].bias[0] = 4
        detectors[norm] = det
    frames = torch.rand(windows * 3 + 3, 128, 128, device='cuda') * 100
    starts = list(range(0, 3 * windows, 3))
    col = PSFCol(Simulator(calib, H=32, W=32, T=6, device='cuda'))
    heads = {}
    for arch in architectures:
        args = dict(trunk=arch) if arch in ('unet1', 'unet2') else dict(emitter_arch=arch)
        for readout in readouts:
            label = arch if readout == 'psf' else f'{arch}-{readout}'
            heads[label] = build_emitter(dict(args, head_ch=head_ch, head_blocks=head_blocks, readout=readout), False).cuda().eval()
    fronts = {(norm, arch): QueuedFront(det, {'h': head}, col)
              for norm, det in detectors.items() for arch, head in heads.items()}
    for arch, head in heads.items():
        print(arch, 'MAC/frame, MAC/window, MAC/candidate:', *emitter_macs(head), flush=True)
    print(torch.cuda.get_device_name(), f'eager bf16, {windows} windows, 128x128, head batch 4096, '
          f'{repeats} timed replays after warm-up, norms={norms}, streams={streams}, PSF={calib}, '
          f'head_ch={head_ch}, head_blocks={head_blocks}', flush=True)
    for batch in batches:
        x = torch.stack([frames[s:s+6] for s in starts[:batch]])
        for norm, det in detectors.items():
            print(norm, end=' ')
            detector_profile(det, x)
        del x
        print('det_batch density norm architecture detector_ms head_ms elapsed_ms (all per window)', flush=True)
        for density in densities:
            times = {key: [] for key in fronts}
            for rep in range(repeats + 1):
                # Reverse the order on alternate replays to share thermal/load variation.
                order = list(fronts) if rep % 2 else list(reversed(fronts))
                for key in order:
                    front = fronts[key]
                    # Each QueuedFront.run creates new streams. Release idle allocations from the
                    # previous trial before changing streams/architecture on memory-limited GPUs.
                    torch.cuda.empty_cache()
                    stages = _Ev()
                    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    begin.record()
                    r = front.run(frames, starts, density, det_batch=batch, emitter_batch=4096, ev=stages, streams=streams)
                    end.record()
                    end.synchronize()
                    if len(r['w']) != density * windows:
                        raise RuntimeError(f"expected {density} candidates per window, got {len(r['w'])/windows}")
                    del r
                    ms = stages.totals()
                    if rep:
                        times[key].append((1000*ms['detector']/windows, 1000*ms['head']/windows,
                                           begin.elapsed_time(end)/windows))
            for (norm, arch), samples in times.items():
                print(batch, density, norm, arch, *(f'{median(v):.3f}' for v in zip(*samples)), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--det-batches', nargs='+', type=int, default=[16, 64])
    ap.add_argument('--densities', nargs='+', type=int, default=[100, 300, 500])
    ap.add_argument('--windows', type=int, default=128)
    ap.add_argument('--readout', nargs='+', choices=('psf', 'free'), default=['psf'])
    ap.add_argument('--head_ch', type=int, default=16)
    ap.add_argument('--head_blocks', type=int, default=0)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--calib', default='models/m1809/calib_1809_2_psf_v4_axis.psf.zip')
    ap.add_argument('--serial', action='store_true', help='measure detector/head service times without stream contention')
    ap.add_argument('--norm', nargs='+', choices=('group', 'pixel'), default=['group'])
    ap.add_argument('--architectures', nargs='+', choices=('patch', 'dense', 'dense_frame', 'dense_det', 'unet1', 'unet2'),
                    default=['patch', 'dense', 'dense_frame', 'dense_det'])
    a = ap.parse_args()
    if min(*a.det_batches, *a.densities, a.repeats) < 1 or a.windows < max(a.det_batches):
        ap.error('positive counts and at least one full detector batch are required')
    benchmark(a.det_batches, a.densities, a.windows, a.repeats, a.calib, streams=not a.serial,
              norms=a.norm, architectures=a.architectures, head_ch=a.head_ch, head_blocks=a.head_blocks, readouts=a.readout)
