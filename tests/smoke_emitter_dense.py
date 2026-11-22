"""Short offline laptop check (2026-11-21). Run from the repo root:

    python -m tests.smoke_emitter_dense --out runs/dense-smoke

Use the normal pass-1 trainer on fresh Gaussian-PSF SIMCODE scenes. A small fixed local-contrast detector
exercises NMS, matching and losses when release weights are unavailable. The accompanying simulated chunk
exercises the redundancy counter. Its density is specific to this fixture.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from simcode import config
from simcode.benchmark.emitter_redundancy import report
from simcode.detector.model import build
from simcode.emitter import train
from simcode.simulate.batches import TrainingBatches


def smoke(out, arch='dense', trunk='dense', head_ch=16, head_blocks=0, readout='psf'):
    out.mkdir(parents=True, exist_ok=True)
    args = dict(ch=[8, 16, 24], stem_ch=4)
    detector = build(args)
    with torch.no_grad():
        for par in detector.parameters():
            par.zero_()
        # A centre-surround filter on the normalized mean photon channel. Residual skip connections pass it to the logits.
        detector.cin.weight[0, -1].fill_(-2)
        detector.cin.weight[0, -1, 1, 1] = 16
        detector.head[0].weight[0, 0, 1, 1] = 4
        detector.head[-1].weight[0, 0, 0, 0] = 8
        detector.head[-1].bias[0] = -35
    path = out / 'fixture_detector.pt'
    torch.save(dict(model=detector.state_dict(), args=args), path)
    calib = config.resolve('g13/calib_gauss1.3.psf.zip')
    train.main(['--smoke', '--out', str(out), '--calib', calib, '--detector', str(path), '--illum', '0',
                '--emitter_arch', arch, '--trunk', trunk, '--readout', readout, '--head_ch', str(head_ch), '--head_blocks', str(head_blocks), '--steps', '60', '--batch', '2', '--dens', '0.004,0.018',
                '--lr', '0.0005', '--seed', '8', '--hold', '', '--log_every', '10'])

    torch.manual_seed(97)
    gen = TrainingBatches(64, 64, 6, seed=97, calib=[calib])
    frames = gen.emitter_batch(8, dens=(0.004, 0.018), paper=True)['frames'].reshape(-1, 64, 64)
    np.save(out / 'fixture_photons.npy', frames.cpu().numpy())
    report(detector.cuda().eval(), frames, batch=4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--emitter_arch', choices=('dense', 'dense_frame', 'dense_det'), default='dense')
    parser.add_argument('--trunk', choices=('dense', 'unet1', 'unet2'), default='dense')
    parser.add_argument('--head_ch', type=int, default=16)
    parser.add_argument('--head_blocks', type=int, default=0)
    parser.add_argument('--readout', choices=('psf', 'free'), default='psf')
    args = parser.parse_args()
    smoke(args.out, args.emitter_arch, args.trunk, args.head_ch, args.head_blocks, args.readout)
