"""End-to-end pass-1 training-step timing with real context (2026-11-21).

Time the normal trainers from the simulator call through the AdamW update. Exclude initialization,
evaluation, logging and checkpoint I/O. Without release weights, a frozen native-width detector
with a centre-surround response supplies matched candidates to the dense_det timing.
"""
import argparse
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

from simcode.detector import model, train as detector_train
from simcode.emitter import train as emitter_train
from simcode.simulate.batches import TrainingBatches


def fixture(path):
    args = dict(norm='pixel')
    det = model.build(args)
    with torch.no_grad():
        for p in det.parameters():
            p.zero_()
        det.cin.weight[0, -1].fill_(-2)
        det.cin.weight[0, -1, 1, 1] = 16
        det.head[0].weight[0, 0, 1, 1] = 4
        det.head[-1].weight[0, 0, 0, 0] = 8
        det.head[-1].bias[0] = -35
    torch.save(dict(args=args, model=det.state_dict()), path)


def measure(a):
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        args = ['--smoke', '--out', tmp, '--batch', str(a.batch), '--steps', str(a.warmup+a.samples-1),
                '--calib', a.calib, '--halo', str(a.halo), '--bnoise', '0.05:0.20,0', '--illum', '0']
        if a.arch == 'detector':
            trainer, generate = detector_train, 'detector_batch'
            args += ['--size', '64', '--norm', 'pixel', '--seed', '0']
        else:
            detector = a.detector or str(Path(tmp)/'det.pt')
            if not a.detector:
                fixture(detector)
            trainer, generate = emitter_train, 'emitter_batch'
            args += ['--emitter_arch', 'dense_det', '--detector', detector, '--seed', '1',
                     '--tau', '15,80', '--dens', '0.0005,0.04', '--hold', '']
        times = []
        simulate = getattr(TrainingBatches, generate)
        step = torch.optim.AdamW.step
        start = None

        def generate_batch(*args, **kwargs):
            nonlocal start
            torch.cuda.synchronize()
            start = time.perf_counter()
            return simulate(*args, **kwargs)

        def update(*args, **kwargs):
            result = step(*args, **kwargs)
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            return result

        with patch.object(TrainingBatches, generate, generate_batch), patch.object(torch.optim.AdamW, 'step', update):
            trainer.main(args)
        if len(times) != a.warmup + a.samples:
            raise RuntimeError(f'only {len(times)} optimizer updates; cannot compare a skipped training step')
        ms = [1000*t for t in times[a.warmup:]]
        print(torch.cuda.get_device_name(), a.arch, f'halo={a.halo} batch={a.batch} samples={len(ms)}',
              f'median={statistics.median(ms):.1f} mean={statistics.mean(ms):.1f} ms/step', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arch', required=True, choices=['detector', 'dense_det'])
    ap.add_argument('--halo', required=True, type=int)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--samples', type=int, default=6)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--calib', default='models/m1809/calib_1809_2_psf_v4_axis.psf.zip')
    ap.add_argument('--detector')
    a = ap.parse_args()
    if min(a.samples, a.warmup, a.batch) < 1 or a.halo < 0:
        ap.error('positive sample and batch counts and nonnegative halo required')
    measure(a)
