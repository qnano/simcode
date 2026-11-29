"""CPU checks for scene identity, the brightness draws and the calibration denominator."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.baselines import decode_replay, photon_match
from simcode.simulate.scenes import SceneSource, export_scene


def tiny_export(folder, batches=2):
    for step in range(batches):
        frames = torch.arange(2*3*8*8).reshape(2, 3, 8, 8).float()+step
        phot = torch.tensor([99., 100., 300., 700., 3000., 6000., 200.])
        x = torch.tensor([2., 3., 4., 5., 3., 0., 3.])
        gt = dict(x=x, y=x*0+4, z=x/100, id=11-torch.arange(len(x)), fov=torch.arange(len(x)) % 2,
                  onf=torch.ones(len(x), 3), phot=phot[:, None].repeat(1, 3))
        gt['onf'][-1, 1] = .25
        gt['phot'][:, 0] = 5000
        scene = dict(frames=frames, bg=frames*.1, gt=gt, nb=2)
        source = SceneSource(None, 3, 1, .5, 100, 16, lambda o,z:z*10, (-1,1))
        export_scene(folder, step, source, scene, 2)
    (folder/'stream.json').write_text(json.dumps(dict(complete=True, batches=batches, all_labels=True)))


def test_replay_stream(tmp_path):
    tiny_export(tmp_path)
    # Mock consumer receives the exact network input and the independently selected labels.
    steps = []
    def consume(step, q):
        steps.append(step)
        assert q.frames.shape == (2,3,8,8) and q.frames[0,0,0,0] == step
        np.testing.assert_array_equal(q.bg, q.frames[:,1,2:-2,2:-2]*np.float32(.1))
        assert q.labels.tolist() == [10,9,8,7] and q.ids.tolist() == [11,10,9,8,7]
        np.testing.assert_array_equal(q.targets[:,1], [0,1,2,3,1])
        np.testing.assert_allclose(q.targets[:,3], [20,30,40,50,30])
    r = decode_replay.replay(tmp_path, 100, consume)
    assert steps == [0,1] and r['supervised_pixels'] == 64
    assert r['simcode'] == r['decode'] == [0,2,2,2,0,2,0]
    assert r['photon_only_inside_core'] == [0,2,4,2,0,2,0]
    with pytest.raises(ValueError, match='label IDs differ'):
        decode_replay.replay(tmp_path, 101)
    (tmp_path/'stream.json').write_text('{"complete":false}')
    with pytest.raises(ValueError, match='incomplete'):
        decode_replay.replay(tmp_path, 100)


@pytest.mark.parametrize('kind,mix', [('detector',None),('emitter',None),('illumination','paper'),('illumination','det')])
def test_scale_at_render_input(monkeypatch, kind, mix):
    from simcode.simulate import batches
    from simcode.simulate import acquisition
    monkeypatch.setattr(batches, 'dev', 'cpu')
    monkeypatch.setattr(acquisition, 'dev', 'cpu')
    n = 128
    class Renderer:
        p = {}
        def emitters(self, nb, *, bright, **kw):
            ids = torch.arange(n) % nb
            return dict(fov=ids, z=torch.zeros(n), bright=bright[ids])
        def tirf_factor(self, z):
            return torch.ones_like(z)
        def scene(self, nb, *, em, **kw):
            return dict(bright=em['bright'], patt=torch.zeros(1))
    monkeypatch.setattr(batches, 'AcquisitionSim', lambda *a,**kw:Renderer())
    monkeypatch.setattr(batches.IL, 'perturb', lambda p,*a:p)
    monkeypatch.setattr(batches.IL, 'illum_maps', lambda p,*a:p)
    def draw(**options):
        torch.manual_seed(12)
        gen = batches.TrainingBatches(16,16,p_std=1, **options)
        if kind == 'emitter':
            return gen.emitter_batch(4, paper=True, bright_tail=batches.BRIGHT_TAIL)['bright']
        if kind == 'detector':
            return gen.detector_batch(4, em_photons=batches.EM_PHOTONS)['bright']
        return gen.illumination_batch(4, mix=mix)['bright']
    assert torch.equal(draw(), draw(photon_scale=1., bright_tail=True))
    for tail in (False, True):
        assert torch.equal(draw(photon_scale=.45, bright_tail=tail), draw(bright_tail=tail)*.45)
    assert torch.equal(draw(), draw(bright_tail=False)) == (kind == 'detector' or mix == 'det')


def test_retrain_recipe(tmp_path):
    from simcode.pipeline import training
    from simcode.detector.train import parser as detector
    from simcode.emitter.train import parser as emitter
    c = photon_match.acquisition_config.load('simcode/pipeline/configs/1809_2_retrain.py')
    assert not c['train']['bright_tail'] and c['train']['photon_scale'] == .8
    assert c['train']['model'] is c['process']['model'] is None
    old = photon_match.acquisition_config.load('simcode/pipeline/configs/1809_2.py')
    for k in ('camera','movie','beads','pattern','optics'):
        assert old[k] == c[k]
    # the retrain uses the paper's v4 per-axis PSF instead of a new in-situ fit; every other PSF setting as 1809_2
    assert c['psf']['file'].endswith('calib_1809_2_psf_v4_axis.psf.zip') and 'm1809' in c['psf']['file']
    assert {k: v for k, v in old['psf'].items() if k != 'file'} == {k: v for k, v in c['psf'].items() if k != 'file'}
    assert c['out'] != old['out']
    calls = []
    class LastStage(Exception): pass
    def inspect(argv, *args, **kw):
        is_head = 'emitter' in argv[2]
        a = (emitter if is_head else detector)().parse_args(argv[3:])
        assert a.init in (None,'') and a.nnw == 0 and a.all_labels and a.deterministic
        assert a.photon_scale == .7 and a.no_bright_tail
        if is_head:
            assert (a.frame_ch,a.head_ch,a.head_blocks,a.unet_norm) == (48,64,3,'batch')
            assert a.readout == 'free' and a.derive_scaling and a.dxy_range == 1.5
            assert a.unet_ch == a.frame_unet_ch == [48,96,192]
            assert a.opt == 'lion' and a.lr == 1e-5 and a.sched == 'step' and a.gamma == .5
            assert (a.hold_steps, a.step_every) == (51036,10207)
        else:
            assert a.opt == 'lion' and a.lr == 1e-4 and (a.hold_steps, a.step_every) == (20000, 4000)
        calls.append(a.steps+1)
        if len(calls) == 4: raise LastStage
    ds = SimpleNamespace(c=c, dir=lambda s:str(tmp_path/s), summary=lambda s:dict(calib_avg='existing',
                         pattern=dict(pitch_px=[2.07,2.07])), wrapfile=lambda *a:'wrap.json',gpu=lambda n:0, sh=inspect)
    c['train']['photon_scale'] = .7
    with pytest.raises(LastStage): training.run(ds)
    assert calls == [40001,102071,40001,102071]


def test_calibration_counts_empty_windows(tmp_path):
    rows = dict(own=[0,12], crop=[1,1,4], wstart=[0,3,6,9], p=np.array([.8,.4,.9,.95]),
                x=np.full(4,2), y=np.full(4,2), I=np.ones((4,6)), phot=np.array([100,200,300,400]),
                bg=np.full((4,6),7.))
    rows['out'] = np.array([True, True, True, False])
    np.savez(tmp_path/'pass1_0.npz', **rows)
    result = photon_match.real_chunks(tmp_path,.63)
    assert result['detections_per_px'] == 2/(3*4*4)
    assert result['photons'] == [110,150,200,250,290]
    assert result['background_per_px_per_frame'] == [7.]*5
    table = dict(frame=rows['wstart'][:3], photons=rows['phot'][:3])
    assert photon_match.real_chunks(tmp_path, .63, table) == result
    with pytest.raises(ValueError, match='do not match'):
        photon_match.real_chunks(tmp_path, .63, dict(table, photons=table['photons'][::-1]))
    sims = list(photon_match.sweep([.5,1.], 2, 128,
                lambda s:(np.array([s*200]),np.array([8.])), lambda i:None))
    assert sims[0]['photons'] == [100.]*5
    assert sims[1]['detections_per_px'] == 2/128
