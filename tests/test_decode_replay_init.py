"""DecodeTrainer at initialisation: SigmaMUNet's input layout and non-saturated outputs (needs ~/decode2 and a GPU-free CPU run)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path.home()/'decode2'
pytestmark = pytest.mark.skipif(not (ROOT/'decode').exists(), reason='DECODE fork not installed')


def _packet(rng, b=4, size=48, halo=8, n=12):
    h = size + 2*halo
    frames = (rng.poisson(20, (b, 3, h, h))).astype(np.float32)
    bg = np.full((b, 3, h, h), 20., np.float32)
    fov = rng.integers(0, b, n)
    xy = rng.uniform(halo, h-halo-1, (n, 2))
    phot = np.stack([rng.uniform(300, 3000, n)]*2, 1)
    return dict(frames=frames, bg=bg, halo=halo, target_frames=np.array([1]), gt_x=xy[:, 0], gt_y=xy[:, 1],
                gt_z=rng.uniform(-.5, .5, n), gt_phot=phot, gt_fov=fov, gt_id=np.arange(n),
                gt_onf=np.ones((n, 2)), min_on=1, min_phot=0., gt_label=np.ones(n, bool))


def _stream(seed):
    from examples.baselines import decode_replay as R
    class Stream(R.Live):
        generator_seed = 1
        def __init__(self, seed): self.rng = np.random.default_rng(seed)
        def packets(self, n, seed=None):
            return [_packet(self.rng) for _ in range(n)]
    return Stream(seed)


def test_init_outputs_not_saturated():
    sys.path.insert(0, str(ROOT))
    from examples.baselines import decode_replay as R
    ref = ROOT/'decode/utils/reference_files/reference.yaml'
    torch.manual_seed(0)
    T = R.DecodeTrainer(ref, _stream(1), _stream(2), 'cpu', {})
    assert T.params.HyperParameter.channels_in == 3
    q = T.valid[0]
    x = T.frame_scale.forward(torch.from_numpy(q.frames).float())
    assert x.unsqueeze(2).shape[1:3] == (3, 1)          # (B, ch_in, 1, H, W): _forward_core runs x[:, i] -> (B, 1, H, W)
    for mode in ('eval', 'train'):
        getattr(T.net, mode)()
        with torch.no_grad():
            o = T.net(x.unsqueeze(2))
        assert o.shape[1] == 10 and o.shape[2:] == x.shape[2:]
        assert o[:, 0].std() >= 0 and o[:, 0].max() < 0.05       # p near sigmoid(-6), not clamped to sigmoid(-8)=3.35e-4
        assert o[:, 0].min() > 1e-3
        for c in (1, 2, 3, 4, 9):                                 # photons, xyz, bg: away from the activation limits
            assert 0.01 < o[:, c].median().abs() < 0.99 or c in (2, 3, 4)
            assert (o[:, c].abs() > 0.999).float().mean() < 0.5
        assert (o[:, 5:9] > 2.99).float().mean() < 0.5            # sigma channels not pinned at the 3 clamp
    loss = T.objective(q)
    assert torch.isfinite(loss)
