"""Scene background matched to the dataset (train.bgr of the widefield set-up, plain.sim.bg of the plain set-up): the simulated per-pixel
background stays in the configured range, DECODE's scenes are SIMCODE's, a changed range makes the train stage stale. GPU tests: skipped without CUDA."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from simcode.pipeline import acquisition_config as C
from simcode.pipeline.localization_pipeline import LocalizationPipeline

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/'simcode/pipeline/configs'
PSF = str(ROOT/'models/m1809/calib_1809_2_psf_v4_axis.psf.zip')
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
Q = [1, 99]


@pytest.fixture(autouse=True)
def _seeded_global_rng():
    """The scene generators draw from torch's GLOBAL RNG (seed= only seeds the acquisition sim) and the tests check 1 / 99 % quantiles of a few dozen
    random fields, so unseeded they flake (~3 %) depending on what ran before. Fork + seed the global RNG: deterministic, assertions unchanged."""
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(0)
        yield


def _cfg_1809():
    return C.load(str(CFG/'1809_2_retrain.py'))


def _cfg_tub():
    return C.load(str(CFG/'tubulin_a647_3d.py'))


def test_configs_state_their_ranges():
    assert tuple(_cfg_1809()['train']['bgr']) == (0.5, 4.0)               # per frame; 3 - 24 per 6-sum, data 8.6 - 20.6
    assert tuple(_cfg_tub()['plain']['sim']['bg']) == (5.3, 93.)          # level range; per-pixel 3.9 - 111 = 0.8 x p1 .. 1.2 x p99 of the data's 4.88 - 92.3 per frame


def test_bgr_marks_train_stale():
    a = LocalizationPipeline(_cfg_1809())
    c = _cfg_1809(); c['train']['bgr'] = [0.5, 5.0]
    assert a._settings('train') != LocalizationPipeline(c)._settings('train')
    assert a._settings('process') == LocalizationPipeline(c)._settings('process')
    c = _cfg_1809(); c['train']['bgr'] = None                              # the default leaves a pre-key record valid
    assert 'bgr' not in LocalizationPipeline(c)._settings('train')['train']
    t = LocalizationPipeline(_cfg_tub())
    c = _cfg_tub(); c['plain']['sim']['bg'] = [5.3, 120.]
    assert t._settings('train') != LocalizationPipeline(c)._settings('train')


@gpu
@pytest.mark.parametrize('kind', ['emitter_batch', 'detector_batch'])
def test_widefield_per_pixel_bg_in_range(kind):
    from simcode.simulate.batches import TrainingBatches
    lo, hi = _cfg_1809()['train']['bgr']
    gen = TrainingBatches(64, 64, 6, seed=3, calib=[PSF], bgr=(lo, hi))
    v = torch.cat([getattr(gen, kind)(8)['bg'].sum(1).flatten().float().cpu() for _ in range(6)]).numpy()    # per 6-sum
    p1, p99 = np.percentile(v, Q)
    assert 6*lo*0.6 <= p1 and p99 <= 6*hi*1.4, (p1, p99)
    assert p1 < 8.6 and p99 > 20.6                                         # covers the real 1 - 99 %


@gpu
def test_plain_per_pixel_bg_in_range():
    from simcode.plain import config as pconf
    from simcode.plain.simulate import PlainSim
    c = _cfg_tub()['plain']
    kw = pconf.sim_kw(dict(pconf.DEFAULTS, **{k: c[k] for k in ('camera', 'sim', 'pixel_nm')}))
    sim = PlainSim.__new__(PlainSim)
    lo, hi = 3.9, 111.                                                      # the per-pixel target (the config's bg is the per-field level)
    sim.p = dict(kw); sim.H = sim.W = 64; sim.T = 3
    v = torch.cat([sim.background(16)[:, 1].flatten().cpu() for _ in range(8)]).numpy()
    p1, p99 = np.percentile(v, Q)
    assert lo*0.9 <= p1 and p99 <= hi*1.1, (p1, p99)
    assert p1 < 4.88*1.3 and p99 > 92.3*0.9


@gpu
def test_decode_scenes_follow_the_config(tmp_path):
    from examples.baselines import decode_replay as R
    lo, hi = _cfg_1809()['train']['bgr']
    f = tmp_path/'args.json'
    f.write_text(json.dumps(dict(halo=0, size=32, batch=4, seed=0, calib=PSF, photon_scale=.8, no_bright_tail=True, bnoise='',
                                 bgr=f'{lo:g},{hi:g}')))
    L = R.SimLive(f, 5)
    assert L.bg_range == (6*lo, 6*hi) and L.gen.bgr == (lo, hi)
    v = np.concatenate([p['bg'][:, 1].ravel() for p in L.packets(6)])
    p1, p99 = np.percentile(v, Q)
    assert 6*lo*0.6 <= p1 and p99 <= 6*hi*1.4, (p1, p99)
    assert R.SimLive(f, 5, bg=(10., 20.)).bg_range == (10., 20.)           # explicit override only
    # plain: Live takes sim.bg from the stored config
    c = _cfg_tub()
    c['plain']['psf'] = c['plain']['psf']
