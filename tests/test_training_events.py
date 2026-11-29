"""TensorBoard output maps use pixel-relative positions, including at distant detector cells."""
import pytest
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from simcode.detector.select import select_points
from simcode.emitter.model import EmitterNet, nbr_map
from simcode.util import training_events as events


def test_training_events(tmp_path):
    frames = torch.arange(6 * 32 * 32).reshape(1, 6, 32, 32).float() % 30
    logits = torch.full((1, 32, 32), -20.)
    iy = torch.tensor([5, 21])
    ix = torch.tensor([9, 25])
    logits[0, iy, ix] = 8.
    dxy = torch.zeros(1, 2, 32, 32)
    dxy[0, 0, iy, ix] = .5
    dxy[0, 1, iy, ix] = -.5
    det = dict(logit=logits, log_sig=torch.zeros_like(logits), dxy=dxy)
    gt = dict(fov=torch.zeros_like(ix), x=ix+.5, y=iy-.5,
              onf=torch.ones(2, 6), phot=torch.ones(2, 6)*100)
    batch = dict(frames=frames, gt=gt)
    c = select_points(det, p_min=.5)
    mask = torch.isfinite(c['logit'])
    c = {k: v[mask] for k, v in c.items()}
    nbr = nbr_map(logits, *(c[k] for k in ('b', 'iy', 'ix', 'x', 'y', 'logit')))
    model = EmitterNet(ch=8, nblk=1, bf16=False)
    with SummaryWriter(str(tmp_path)) as writer:
        with events.evaluation(model):
            assert not model.training and not torch.is_grad_enabled()
        assert model.training and torch.is_grad_enabled()
        events.scalars(writer, 'validation', {'loss': 1.}, 0)
        events.scalars(writer, 'train', {'loss': 1.}, 1)
        events.detector_images(writer, batch, det, 2)
        events.emitter_images(writer, batch, c, model, None, None, nbr, 2)
    run = EventAccumulator(str(tmp_path)).Reload()
    assert [v.step for v in run.Scalars('validation/loss')] == [0]
    assert [v.step for v in run.Scalars('train/loss')] == [1]
    def pixels(name):
        return np.asarray(Image.open(BytesIO(run.Images(name)[0].encoded_image_string)))
    x = pixels('train/emitter/dx_px')
    y = pixels('train/emitter/dy_px')
    assert np.array_equal(x[5,9], x[21,25]) and np.array_equal(y[5,9], y[21,25])
    assert np.all(x[5,9] > y[5,9]) and np.all(x[0,0] == 0)
    overlay = pixels('train/overview/truth_cyan_detections_magenta')
    for color in ([0,255,255], [255,72,156]):
        assert (overlay == color).all(-1).any()
    for t in range(1,7):
        assert f'train/emitter/photons/frame_{t}' in run.Tags()['images']

@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_shared_emitter_training_writes_events(tmp_path):
    """Both emitter passes reuse detector features when rendering local output maps."""
    from types import SimpleNamespace
    import pytest
    from simcode.detector.model import build
    from simcode.emitter.model import build_emitter
    from simcode.simulate.scenes import sim_scene_source
    from simcode.simulate.batches import TrainingBatches
    from simcode.training import loop

    if not torch.cuda.is_available():
        pytest.skip("CUDA training")
    for illum in (False, True):
        folder = tmp_path/str(int(illum))
        loop.seed(17)
        gen = TrainingBatches(32, 32, 6, calib=['models/g13/calib_gauss1.3.psf.zip'], p_std=1)
        settings = SimpleNamespace(dens='', tau='', illum=illum, no_illum=False, pert_model='real',
                                   readout='free', med='100,400', pair_frac=.25)
        source = sim_scene_source(settings, gen, emitter=True)
        detector = build(dict(T=6, shared_frame_ch=4, ch=(8,16,32), stem_ch=4), illum=illum).cuda().eval()
        with torch.no_grad():
            detector.head[-1].bias[0] = 3.
        head = build_emitter(dict(T=6, trunk='shared_unet2', readout='free', frame_ch=4,
                                  unet_ch=(8,16,32), head_ch=8, bf16=False), illum).cuda()
        cfg = dict(batch=1, steps=1, opt='adamw', lr=.0001, pct=.05, all_labels=True,
                   w_mr=0., w_slope=0., image_every=1, eval_every=1, ckpt_every=10)
        loop.train(head, source, cfg, {}, folder, detector=detector)
        run = EventAccumulator(str(folder)).Reload()
        assert run.Scalars('train/loss') and run.Scalars('validation/loss')
        assert run.Images('train/overview/truth_cyan_detections_magenta')
        assert run.Images('train/emitter/dx_px') and run.Images('train/emitter/photons/frame_6')
