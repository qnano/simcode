"""Freeze independent movies in original DECODE photon units. Protocol truth uses image column, row, nm."""
import json
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from decode.neuralfitter.em_filter import PhotonFilter
from simcode.plain.decode_source import acquisition, parameters, sample

ROOT = Path(os.environ['R'])
DATA = '/mnt/data/decode-smlm'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--eval-only',action='store_true')
    args=parser.parse_args()
    for split, density, seed, blocks in [('audit', 1., 120000, 12), ('validation', 1., 630000, 24),
                                         ('test', 1., 740000, 48), ('low', .1, 850000, 72)]:
        if args.eval_only and split=='audit':
            continue
        side = 96 if split == 'audit' else 64
        n = 16
        p = parameters(DATA, side, density)
        sim = acquisition(p, n * 3)
        folder = ROOT/('protocol' if split=='audit' else 'protocol64')/split
        folder.mkdir(parents=True,exist_ok=False)
        labels = []
        # Check upstream's row/column convention on an asymmetric displacement.
        probe = torch.tensor([[8., 19., 0.], [11., 19., 0.]])
        test = sim.psf.forward(probe, torch.ones(2), torch.arange(2), 0, 1)
        peaks = np.array([np.unravel_index(a.argmax(), a.shape) for a in test.cpu().numpy()])
        assert np.array_equal(peaks[1] - peaks[0], [3, 0]), peaks
        for i in range(blocks):
            em, fr, bg = sample(sim, seed+i)
            rows = PhotonFilter(100.).forward(em)
            rows = rows[rows.frame_ix % 3 == 1]
            xyz = rows.xyz_px
            out = dict(frames=fr.numpy(), bg=bg.numpy(), frame=em.frame_ix.numpy(), id=em.id.numpy(),
                       xyz=em.xyz_px.numpy(), phot=em.phot.numpy(), label_id=rows.id.numpy(),
                       label_frame=rows.frame_ix.numpy(), label_phot=rows.phot.numpy())
            if split != 'audit':
                out['truth'] = torch.stack((rows.frame_ix//3, xyz[:, 1]*100, xyz[:, 0]*100, xyz[:, 2],rows.phot),1).numpy()
            else:
                core = ((xyz[:, :2].round() >= 16) & (xyz[:, :2].round() < 80)).all(1)
                labels.extend(rows.phot[core].tolist())
            np.savez(folder/f'{i:03}.npz', **out)
        if labels:
            quantiles = np.percentile(labels,[5,25,50,75,95]).tolist()
            (ROOT/'protocol/label-scale.json').write_text(json.dumps(dict(quantiles=quantiles,limit=p.Scaling.phot_max,z_max=p.Scaling.z_max,z_range=list(p.Simulation.emitter_extent[2]))))
        print(split,blocks,flush=True)


if __name__ == '__main__':
    main()

