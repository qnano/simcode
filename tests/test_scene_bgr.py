"""Scene background range of the training generators (TrainingBatches bgr, trainer --bgr, train.bgr)."""
import pytest
import torch

from simcode.simulate.batches import TrainingBatches, BGR

PSF = 'models/m1809/calib_1809_2_psf_v4_axis.psf.zip'


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def _bg(gen, kind, n=6):
    vals = []
    for _ in range(n):
        o = getattr(gen, kind)(8)
        vals.append(o['bg'].flatten(1).mean(1).float().cpu())
    return torch.cat(vals)


def test_default_background_range_unchanged():
    assert BGR == (1.0, 30.0)
    assert TrainingBatches(32, 32, 6, calib=[PSF]).bgr is None


@pytest.mark.parametrize('kind', ['emitter_batch', 'detector_batch'])
def test_bgr_limits_scene_background(kind):
    lo, hi = 0.5, 4.0
    gen = TrainingBatches(32, 32, 6, seed=1, calib=[PSF], bgr=(lo, hi))
    bg = _bg(gen, kind)
    assert bg.numel() and bg.min() > 0
    # the mean background of a scene is the drawn level modulated by the structure / fluctuation modes: it stays near the range
    assert bg.max() < hi * 1.6 and bg.median() < hi * 1.3
    default = _bg(TrainingBatches(32, 32, 6, seed=1, calib=[PSF]), kind)
    assert default.max() > hi * 3
