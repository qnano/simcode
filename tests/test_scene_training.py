"""Scene label coverage, replay packets, recipe identity and the pipeline entry point."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from simcode.pipeline import acquisition_config
from simcode.simulate import targets
from simcode.training import emitter, provenance
from simcode.simulate.scenes import SceneSource, export_scene


@pytest.mark.parametrize('window, target', [(3, 1), (6, None)])
def test_scene_labels_and_packets(tmp_path, window, target):
    frames = torch.arange(window * 256).reshape(1, window, 16, 16).float()
    x = torch.tensor([2., 5., 8., 10., 12., 15.])
    gt = dict(fov=x.long()*0, x=x, y=x*0+8, z=x/100, phot=torch.zeros(len(x),window),
              onf=torch.ones(len(x),window))
    gt['phot'][:, -1] = 80
    gt['phot'][:4, 1] = 120
    gt['onf'][3] = 0
    scene = dict(nb=1, frames=frames, bg=frames*.1, gt=gt)
    if window == 6: scene['illum_input'] = frames.repeat(1,2,1,1)
    source = SceneSource(lambda n:scene, window, target, .5, 100 if target else 60, 16,
                         lambda o,z:z*10, (-1., 1.))
    projected = dict(scene, gt=source.truth(scene))
    points = torch.tensor([2.2, 6.2])
    c = dict(b=points.long()*0, x=points, y=points*0+8, ix=points.round().long(),
             iy=points.long()*0+8, logit=points*0-1.)
    m = targets.training_matches(projected, c, 1, 1.5, min_on=source.min_on, min_phot=source.min_phot)
    expected = [0,1,2] if target else [0,1,2,4]
    assert m['g'].tolist() == expected
    assert m['g'][m['second_pass']].tolist() == [1]
    assert m['g'][m['seeded']].tolist() == expected[2:]
    export_scene(tmp_path, 0, source, scene, halo=1)
    with np.load(tmp_path/'00000000.npz', allow_pickle=False) as a:
        for k in ('frames','bg', *(['illum_input'] if window == 6 else [])):
            np.testing.assert_array_equal(a[k], scene[k])
        np.testing.assert_array_equal(a['gt_phot'], gt['phot'])
        np.testing.assert_array_equal(a['gt_z_px'], gt['z']*10)
        assert np.flatnonzero(a['gt_label']).tolist() == expected
        assert a['target_frames'].tolist() == ([target] if target else list(range(window)))


def test_equal_weights_in_illuminated_objective():
    m = dict(b=torch.zeros(3,dtype=torch.long), g=torch.arange(3), nn=torch.tensor([.5,.5,7.]))
    m.update(ix=m['g'], iy=m['b'], x=m['g'].float(), y=m['b'].float())
    gt = dict(fov=m['b'], x=m['x'], y=m['y'], z=m['x'], phot=torch.ones(3,6))
    scene = dict(frames=torch.ones(1,6,4,4), gt=gt, bg=torch.ones(1,6,4,4))
    a = SimpleNamespace(aux_mix=False, cand_mix=False, illum=1, nnw=False, w_mr=0, w_slope=0)
    with patch.object(emitter, 'apply_to_candidates'), patch.object(emitter, 'loss_terms', return_value=(None,{})) as loss:
        for weighted in (False, True):
            a.nnw = weighted
            emitter.training_objective(a, None, None, scene, torch.ones(1,12,4,4), {}, m, None,
                                       torch.ones(1,4,4), None, lambda z:z, SimpleNamespace(outputs=lambda o:None))
            w = loss.call_args.args[3]
            assert torch.equal(w, targets.nn_weights(m['b'], m['nn']) if weighted else torch.ones(3))


def test_provenance_requires_matching_code_recipe_inputs_and_checkpoint(tmp_path, monkeypatch):
    revision = dict(commit='fixture', dirty=False)
    monkeypatch.setattr(provenance, 'revision', lambda smoke:revision)
    path = tmp_path/'stage'
    data = tmp_path/'psf'
    data.write_bytes(b'fixture')
    invocations = []
    def stage():
        invocations.append(1)
        (path/'final.pt').write_bytes(b'fixture checkpoint')
    def run(steps=2):
        provenance.run(path, dict(steps=steps), [data], False, stage)
    run()
    run()
    assert len(invocations) == 1
    with pytest.raises(ValueError, match='different recipe'): run(1)
    revision['commit'] = 'next'
    with pytest.raises(ValueError): run()
    revision['commit'] = 'fixture'
    data.write_bytes(b'another psf')
    with pytest.raises(ValueError): run()
    data.write_bytes(b'fixture')
    (path/'final.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError): run()
    assert len(invocations) == 1
    saved = json.loads((path/'provenance.json').read_text())
    assert not provenance.verified_stages(tmp_path, {'stage':saved}, {})
    (path/'final.pt').write_bytes(b'fixture checkpoint')
    assert provenance.verified_stages(tmp_path, {'stage':saved}, {})
    data.write_bytes(b'changed outside the pipeline')
    assert not provenance.verified_stages(tmp_path, {'stage':saved}, {})


def test_widefield_free_readout_and_tubulin_config():
    c = dict(name='movie', movie='movie.tif', out='out')
    for settings in (dict(readout='free'), dict(extra=dict(pass2='--readout=free'))):
        acquisition_config.load(dict(c, train=settings))            # the free readout predicts the full covariance
    path = Path(__file__).resolve().parents[1]/'simcode/pipeline/configs/tubulin_a647_3d.py'
    tubulin = acquisition_config.load(str(path))
    assert tubulin['setup'] == 'plain' and tubulin['plain']['window'] == 3
    t, e = tubulin['train'], tubulin['plain']['emitter']
    assert t['readout'] == 'free' and t['all_labels'] and t['nnw'] is False and t['deterministic']
    assert t['frame_ch'] == 48 and t['unet_ch'] == [48, 96, 192] == t['frame_unet_ch'] and t['dxy_range'] == 1.5
    assert (e['steps'], e['opt'], e['lr'], e['hold_steps']) == (204141, 'lion', 1e-5, 102071)
    d = tubulin['plain']['detector']
    assert (d['opt'], d['lr'], d['hold_steps'], d['step_every'], d['min_on']) == ('lion', 1e-4, 20000, 4000, 0.)
    assert tubulin['plain']['sim']['phot'] == [180., 2700.]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('window', [3,6])
def test_strict_scene_step_and_logged_output_gradients(tmp_path, window):
    from simcode.detector import model
    from simcode.plain import train as plain, config
    from simcode.simulate.batches import TrainingBatches
    from simcode.training import loop
    from simcode.simulate.scenes import plain_scene_source as plain_source
    from simcode.simulate.scenes import sim_scene_source as pattern_source
    psf = 'models/g13/calib_gauss1.3.psf.zip'
    def stage():
        loop.seed(24, True)
        if window == 3:
            c = config.load(psf=[psf])
            source = plain_source(c, plain.make_sim(c, 32))
        else:
            a = SimpleNamespace(dens='',tau='',illum=True,no_illum=False)
            source = pattern_source(a, TrainingBatches(32,32,6,calib=[psf],p_std=1))
        net = model.build(dict(T=window, ch=[8,16,24]), illum=window==6).cuda()
        cfg = dict(batch=1,steps=1,opt='adamw',lr=.001,pct=.05,w_off=1.,all_labels=True,nnw=False,
                   grad_steps=[0],ckpt_every=20,eval_every=20,export_scenes=str(tmp_path/'stream'))
        with patch.object(loop, 'save', return_value=True):
            loop.train(net, source, cfg, {}, tmp_path)
    provenance.run(tmp_path, dict(window=window), [psf], True, stage)
    rows = [json.loads(line) for line in (tmp_path/'log.jsonl').read_text().splitlines()]
    assert json.loads((tmp_path/'stream/stream.json').read_text()) == dict(complete=True, batches=2, all_labels=True)
    assert (tmp_path/'stream/00000001.npz').is_file()
    assert len(rows[0]['gradients']['detector']['absmax']) == 4
    assert rows[0]['gradients']['detector']['zero'] != [0,1,2,3]
    packet = tmp_path/'stream/00000001.npz'
    with np.load(packet, allow_pickle=False) as batch:
        frames = batch['frames'].copy()
    provenance.run(tmp_path, dict(window=window), [psf], True, stage)
    again = [json.loads(line) for line in (tmp_path/'log.jsonl').read_text().splitlines()]
    assert [r['loss'] for r in rows] == [r['loss'] for r in again]
    assert rows[0]['gradients'] == again[0]['gradients']
    with np.load(packet, allow_pickle=False) as batch:
        np.testing.assert_array_equal(frames, batch['frames'])

def test_pipeline_constructs_fresh_widefield_stages(tmp_path):
    from simcode.pipeline import training
    c = acquisition_config.load(dict(name='fixture', movie='fixture.tif', out=str(tmp_path),
                                     train=dict(nnw=False, all_labels=True, deterministic=True)))
    calls = []
    class LastStage(Exception): pass
    def inspect(argv, *args, **kw):
        calls.append(argv)
        if len(calls) == 4: raise LastStage
    dataset = SimpleNamespace(c=c, dir=lambda s:str(tmp_path/s), summary=lambda s:{'calib_avg':'supplied.psf.zip'},
                              gpu=lambda n:0, wrapfile=lambda *a:'fixture.json', sh=inspect)
    with patch.object(training, 'presets', return_value={}), pytest.raises(LastStage):
        training.run(dataset)
    assert [a[2] for a in calls] == ['simcode.detector.train', 'simcode.emitter.train'] * 2
    for args in calls:
        assert '--init' not in args and '--all_labels' in args and '--deterministic' in args
        weights = [v for flag,v in zip(args,args[1:]) if flag == '--nnw']
        assert weights[-1] == '0'
    assert calls[2][calls[2].index('--illum')+1] == calls[3][calls[3].index('--illum')+1] == '1'
    assert calls[1][calls[1].index('--detector')+1].endswith('final.pt')
    assert calls[3][calls[3].index('--ref_emitter')+1] == str(tmp_path/'train/full/emitter/final.pt')

def test_supplied_psf_stages():
    from simcode.pipeline import LocalizationPipeline
    from simcode.setups import get
    path = 'models/m1809/calib_1809_2_psf_v4_axis.psf.zip'
    for setup in ('widefield','plain'):
        c = acquisition_config.load(dict(name='sample', setup=setup, movie='movie.tif', out='out', psf=dict(file=path)))
        acq, pipe = get(setup), SimpleNamespace(c=c)
        assert acq.stages(c)[-4:] == ['psf','train','process','report']
        if setup == 'widefield':
            ps = LocalizationPipeline._st_psf(pipe)
            assert ps['calib'] == ps['calib_avg'] == path and len(ps['pattern']['k']) == 2
        else:
            assert acq.st_psf(pipe)['psfs'] == [path]
