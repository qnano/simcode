"""simulate.live.SimLive: the widefield / SIM scenes of SIMCODE's pass-1 recipe seen as DECODE sums (3 windows of 6 frames).
CPU tests use a synthetic scene; the recipe test (real m1809 simulator and PSF) needs a GPU and the PSF zip and is skipped otherwise."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path.home()/'decode2'
PSF = Path.home()/'simcode2/models/m1809/calib_1809_2_psf_v4_axis.psf.zip'
needs_fork = pytest.mark.skipif(not (ROOT/'decode').exists(), reason='DECODE fork not installed')


def _live(halo=4, size=24):
    from simcode.simulate import live as R
    L = R.SimLive.__new__(R.SimLive)
    L.halo, L.size, L.min_on, L.label_min = halo, size, 1., 60.
    return R, L


def _scene(rng, b=3, side=32, n=40):
    T = 18
    frames = torch.from_numpy(rng.poisson(5, (b, T, side, side)).astype(np.float32))
    bg = torch.full((b, T, side, side), 5.)
    gt = dict(x=torch.from_numpy(rng.uniform(0, side-1, n)).float(), y=torch.from_numpy(rng.uniform(0, side-1, n)).float(),
              z=torch.from_numpy(rng.uniform(0, .4, n)).float(), fov=torch.from_numpy(rng.integers(0, b, n)),
              phot=torch.from_numpy(rng.uniform(0, 40, (n, T))).float(),
              onf=torch.from_numpy((rng.uniform(size=(n, T)) < .5).astype(np.float32)))
    return dict(frames=frames, bg=bg, gt=gt)


def test_windows_are_sums_and_label_is_the_centre_window():
    R, L = _live()
    s = _scene(np.random.default_rng(0))
    p = L.packet(s)
    assert p['frames'].shape == (3, 3, 32, 32) and p['bg'].shape == (3, 3, 32, 32)
    assert p['target_frames'].tolist() == [1] and p['halo'] == 4
    f = s['frames'].numpy()
    assert np.allclose(p['frames'][:, 1], f[:, 6:12].sum(1)) and np.allclose(p['frames'][:, 2], f[:, 12:].sum(1))
    ph, on = s['gt']['phot'].numpy(), s['gt']['onf'].numpy()
    assert np.allclose(p['gt_phot'][:, 1], ph[:, 6:12].sum(1)) and np.allclose(p['gt_onf'][:, 0], on[:, :6].sum(1))
    x, y = s['gt']['x'].numpy().round(), s['gt']['y'].numpy().round()
    want = (x >= 4) & (x < 28) & (y >= 4) & (y < 28) & (p['gt_phot'][:, 1] >= 60) & (p['gt_onf'][:, 1] >= 1)
    assert np.array_equal(p['gt_label'], want) and want.any()
    q = R.packet(p, 60.)                                # the replay's own consistency check against DECODE's PhotonFilter rule
    assert q.frames.shape == (3, 3, 32, 32) and q.bg.shape == (3, 24, 24) and q.size == 24 and len(q.labels) == want.sum()


@needs_fork
def test_trainer_takes_the_sim_packets_cpu():
    sys.path.insert(0, str(ROOT))
    R, L = _live()
    rng = np.random.default_rng(1)
    class Stream(R.SimLive):
        def __init__(self, seed):
            _, o = _live(); self.__dict__.update(o.__dict__); self.rng = np.random.default_rng(seed); self.generator_seed = seed
        def packets(self, n, seed=None):
            return [self.packet(_scene(self.rng)) for _ in range(n)]
    torch.manual_seed(0)
    from examples.baselines.decode_replay import DecodeTrainer
    T = DecodeTrainer(ROOT/'decode/utils/reference_files/reference.yaml', Stream(1), Stream(2), 'cpu', dict(lr=6e-4))
    assert T.threshold == 60. and T.params.HyperParameter.emitter_label_photon_min == 60.     # SIMCODE's min_phot
    assert T.params.HyperParameter.channels_in == 3 and T.params.HyperParameter.arch_param.depth_union == 2
    T.update(0, T.valid[0])
    assert torch.isfinite(T.objective(T.valid[1]))


@pytest.mark.skipif(not (torch.cuda.is_available() and PSF.exists()), reason='needs a GPU and the m1809 v4 PSF zip')
def test_m1809_recipe_scenes():
    import json, tempfile
    from simcode.simulate import live as R
    a = dict(halo=0, size=64, batch=4, seed=0, calib=str(PSF), photon_scale=0.8, no_bright_tail=True, bnoise='')
    with tempfile.TemporaryDirectory() as d:
        f = Path(d)/'args.json'; f.write_text(json.dumps(a))
        L = R.SimLive(f, 5)
        assert (L.halo, L.size, L.gen.T, L.photon_scale, L.label_min, L.source.min_on) == (16, 64, 18, 0.8, 60., 1.)
        assert not L.gen.bright_tail
        for p in L.packets(2):
            q = R.packet(p, 60.)                                     # also checks SIMCODE-rule == DECODE-rule labels
            assert q.frames.shape == (4, 3, 96, 96) and q.bg.shape == (4, 64, 64) and q.size == 64
            assert len(q.labels) > 0 and np.isfinite(q.frames).all() and q.frames.min() > -50
            assert (q.targets[:, 3] >= 0).all() and (q.targets[:, 3] <= 400).all()      # heights 0 - 0.4 um in nm
            assert (q.photons >= 60).all()
