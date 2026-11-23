"""Joint emitter updates reuse the detector graph and round-trip the trained pair."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from simcode.detector import model as dm
from simcode.emitter import model as em
from simcode.plain import run
from simcode.pipeline import acquisition_config, training
from simcode.pipeline.localization_pipeline import LocalizationPipeline
from simcode.setups.plain import PlainSetup
from simcode.training import loop
from simcode.training.scenes import SceneSource


@pytest.mark.parametrize('schedule,all_labels', [('onecycle', True), ('step', False)])
def test_joint_step_and_checkpoint(tmp_path, monkeypatch, schedule, all_labels):
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        _exercise_stage(tmp_path, monkeypatch, schedule, all_labels)
    finally:
        torch.set_num_threads(threads)


def _exercise_stage(folder, monkeypatch, schedule, all_labels):
    torch.manual_seed(27)
    monkeypatch.setattr(em, 'dev', 'cpu')
    det_args = dict(T=3, ch=(8, 16, 24), stem_ch=4, shared_frame_ch=4,
                    loss='bce_count' if all_labels else 'focal', w_off=.7, w_count=.3)
    args = dict(T=3, trunk='shared_unet2', readout='free', frame_ch=4,
                unet_ch=(8, 12, 16), head_ch=8, bf16=False)
    det = dm.build(det_args).eval()
    head = em.build_emitter(args, False)
    with torch.no_grad():
        det.head[-1].weight.zero_()
        det.head[-1].bias[0] = -6  # No proposals at either training threshold.
    initial = det.head[-1].weight.clone().detach()
    gt = dict(x=torch.tensor([7., 10.]), y=torch.tensor([8., 12.]), fov=torch.tensor([0, 0]),
              z=torch.tensor([.2, -.4]), onf=torch.ones(2, 3), phot=torch.full((2, 3), 220.))
    frames = torch.rand(1, 3, 20, 20) * 50
    scene = dict(frames=frames, bg=torch.full_like(frames, 9.), nb=1, gt=gt)
    source = SceneSource(lambda n: scene, 3, 1, .5, 100., 128, lambda o, z: z, (-1., 1.))
    cfg = dict(batch=1, steps=2, opt='adamw', lr=.001, sched=schedule, pct=.2, step_every=1,
               wd=.003, joint_detector=True, joint_det_weight=.4, all_labels=all_labels,
               halo=2, w_mr=0., w_slope=0., eval_every=1, image_every=1, ckpt_every=1)
    if all_labels:
        cfg['joint_det_lr'] = .0003
    detector_lr = cfg.get('joint_det_lr', cfg['lr'])
    if all_labels:
        replay_head, replay_det = copy.deepcopy(head), copy.deepcopy(det)
        rng = torch.get_rng_state()
    modes, feature_gradients, rates = [], [], []
    def observe(module, inputs, output):
        modes.append(module.training)
        if module.training:
            # This returned view is consumed only by the emitter. Detection uses its parent tensor.
            output['features'].register_hook(lambda grad: feature_gradients.append(grad.abs().max().item()))
    hook = det.register_forward_hook(observe)
    make_optimizer = loop.make_optimizer
    def optimizer(*a):
        opt = make_optimizer(*a)
        h, d = opt.param_groups
        assert (h['lr'], d['lr']) == (cfg['lr'], detector_lr)
        assert h['weight_decay'] == d['weight_decay'] == cfg['wd']
        assert set(h['params']) == set(head.parameters())
        assert set(d['params']) == set(det.parameters())
        opt.register_step_pre_hook(lambda opt, a, kw: rates.append([g['lr'] for g in opt.param_groups]))
        return opt
    monkeypatch.setattr(loop, 'make_optimizer', optimizer)
    loop.train(head, source, cfg, args, folder, detector=det, detector_args=det_args)
    hook.remove()
    assert modes == [False, True] * 3
    assert not torch.equal(initial, det.head[-1].weight)
    assert len(rates) == 3
    np.testing.assert_allclose([d/h for h, d in rates], detector_lr/cfg['lr'])
    if all_labels:
        assert max(feature_gradients) > 0
    else:
        assert not feature_gradients  # Detector still learns on entirely missed batches.
    rows = [json.loads(line) for line in (folder/'log.jsonl').read_text().splitlines()]
    for row in rows:
        assert row['loss'] == pytest.approx(row['emitter_loss'] + .4 * row['detector_loss'])
        if all_labels:
            assert row['seeded'] == row['labels'] and row['n'] == len(gt['x'])
    tb = EventAccumulator(str(folder)).Reload()
    assert tb.Scalars('validation/detector_recall')[-1].value == 0.
    assert tb.Scalars('train/detector_off') and tb.Scalars('validation/detector_det')
    if all_labels:
        assert tb.Scalars('train/detector_bce') and tb.Scalars('train/detector_count')
    for path in (f"{folder/'missing-detector.pt'},{folder/'ckpt_2.pt'}", folder/'final.pt'):
        loaded, emitter = run.load_model(path)
        for key, expected in det.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], expected)
        kwargs = dict(p_min=0., proposal_floor=.0001)
        index = torch.tensor([0])
        expected = run.localize(det.eval(), head.eval(), None, frames, index, **kwargs)
        actual = run.localize(loaded, emitter, None, frames, index, **kwargs)
        assert len(actual['frame'])
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    if all_labels:
        monkeypatch.setattr(loop, 'make_optimizer', make_optimizer)
        torch.set_rng_state(rng)
        loop.train(replay_head, source, dict(cfg, eval_every=0, image_every=0), args, folder/'replay',
                   detector=replay_det, detector_args=det_args)
        for actual, replay in ((head, replay_head), (det, replay_det)):
            for key, expected in actual.state_dict().items():
                assert torch.equal(expected, replay.state_dict()[key]), key


def test_pipeline_joint_settings(tmp_path):
    from simcode.emitter.train import parser
    recipe = dict(name='fixture', movie='movie.tif', out=str(tmp_path), setup='plain', plain=dict(psf=['fixture.zip']))
    pipe = SimpleNamespace(c=acquisition_config.load(recipe), setup=PlainSetup())
    assert 'joint_detector' not in LocalizationPipeline._settings(pipe, 'train')['train']
    assert 'joint_detector' not in pipe.setup.config(pipe)['emitter']
    joint = dict(on=True, lr=.0002, weight=.7)
    pipe.c = acquisition_config.load(dict(recipe, train=dict(joint_detector=joint)))
    assert LocalizationPipeline._settings(pipe, 'train')['train']['joint_detector'] == joint
    detector, emitter = (pipe.setup.config(pipe)[k] for k in ('detector', 'emitter'))
    assert 'joint_detector' not in detector
    assert (emitter['joint_detector'], emitter['joint_det_lr'], emitter['joint_det_weight']) == (True, .0002, .7)

    cfg = tmp_path/'widefield.yaml'
    cfg.write_text('name: widefield\nmovie: fixture.tif\nout: scratch\ntrain:\n'
                   '  joint_detector: {on: true, lr: 0.0002, weight: 0.7}\n')
    commands = []
    class EmitterStarted(Exception):
        pass
    def inspect(argv, *args, **kwargs):
        commands.append(argv)
        if argv[2] == 'simcode.emitter.train':
            raise EmitterStarted
    ds = SimpleNamespace(c=acquisition_config.load(cfg), dir=lambda name: str(tmp_path/name),
                         summary=lambda name: dict(calib_avg='fixture', pattern=dict(pitch_px=[2.07, 2.07])),
                         wrapfile=lambda *args: 'wrap', gpu=lambda n: 0, sh=inspect)
    with pytest.raises(EmitterStarted):
        training.run(ds)
    assert '--joint_detector' not in commands[0]
    args = parser().parse_args(commands[1][3:])
    assert (args.joint_detector, args.joint_det_lr, args.joint_det_weight) == (True, .0002, .7)
