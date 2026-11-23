"""Compare detector checkpoints on identical seeded held-out windows (2026-11-21).

Use the detector trainer's held-out generator, one-to-one matching and nearest-neighbour bins.
Recall uses interior active truth with >=200 photons. Each interior false positive contributes to
the nearest active truth's crowding bin, or the empty-window count. FP/window uses all windows.
"""
import argparse
import json

from simcode import config
from simcode.detector.model import load
from simcode.detector.train import eval_pattern_hold, make_pattern_hold
from simcode.simulate.batches import P_STD, TrainingBatches, parse_bnoise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoints', nargs='+', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--bnoise', default='')
    ap.add_argument('--size', type=int, default=64, help='side of the scoring square, as in the detector trainer')
    ap.add_argument('--halo', type=int, default=0, help='simulated context on each side')
    ap.add_argument('--bgr', help='lo,hi: scene background range, photoelectrons/px/frame (default 1,30; the config\'s train.bgr)')
    ap.add_argument('--seed', type=int, default=777)
    ap.add_argument('--batches', type=int, default=24)
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    if min(a.batch, a.batches, a.size) < 1:
        ap.error('batch, batches and size must be positive')
    if a.halo < 0:
        ap.error('--halo must be nonnegative')
    side = a.size + 2*a.halo
    gen = TrainingBatches(side, side, 6, seed=a.seed, calib=[config.resolve(a.calib)],
                          p_std=P_STD, bnoise=parse_bnoise(a.bnoise),
                          bgr=tuple(map(float, a.bgr.split(','))) if a.bgr else None)
    held = make_pattern_hold(gen, n=a.batches, nb=a.batch, seed=a.seed, halo=a.halo)
    for path in a.checkpoints:
        net, _ = load(path)
        metrics = eval_pattern_hold(net, held, by_nn=True, halo=a.halo)
        print(json.dumps(dict(checkpoint=path, **metrics)), flush=True)


if __name__ == '__main__':
    main()
