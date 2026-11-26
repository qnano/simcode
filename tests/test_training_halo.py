"""Interior supervision and an exact replay of the pre-halo training recipes (2026-11-21)."""
import pytest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from simcode import config
from simcode.benchmark.training_halo import fixture
from simcode.emitter.model import EmitterNetDenseDet, build_emitter
from simcode.detector import train as detector
from simcode.emitter import heldout, train as emitter
from simcode.simulate import targets
from simcode.simulate.batches import TrainingBatches


ROOT = Path(__file__).resolve().parents[1]
BASE = '7d37a16'


def legacy(name, revision=BASE):
    file = name.replace('.', '/') + '.py'
    cmd = ['git', '-c', f'safe.directory={ROOT.as_posix()}', '-C', str(ROOT), 'show', f'{revision}:{file}']
    mod = types.ModuleType(name)
    exec(compile(subprocess.check_output(cmd), file, 'exec'), mod.__dict__)
    return mod


def small_hold(make_hold):
    def draw(gen, **kw):
        return make_hold(gen, n=1, nb=2, **kw)
    return draw


def record(trainer, batches, folder, out, halo_args, is_detector, pass2):
    """Observe real generated frames, ground truth and every loss going into backward."""
    samples, losses = [], []
    method = 'detector_batch' if is_detector else 'emitter_batch'
    if pass2: method = 'illumination_batch'
    generate = getattr(batches, method)
    loss_name = 'loss_of' if is_detector else 'loss_terms'
    owner = trainer
    if hasattr(trainer, 'loop'):
        owner = trainer.loop.losses if is_detector else trainer.loop.emitter
    criterion = getattr(owner, loss_name)

    def draw(*args, **kw):
        batch = generate(*args, **kw)
        leaves, _ = torch.utils._pytree.tree_flatten(batch)
        samples.append([t.detach().cpu() if torch.is_tensor(t) else t for t in leaves])
        return batch

    def loss(*args, **kw):
        result = criterion(*args, **kw)
        losses.append(result[0].detach().cpu())
        return result

    args = ['--out', str(out), '--illum', str(int(pass2)), '--batch', '2', '--steps', '2', '--seed', '13',
            '--calib', 'models/g13/calib_gauss1.3.psf.zip', *halo_args]
    if is_detector:
        args += ['--norm', 'pixel']
        if pass2: args += ['--init', str(folder/'det.pt')]
    else:
        detector_ck = folder/('p2det.pt' if pass2 else 'det.pt')
        if pass2: args += ['--init', str(folder/'head.pt')]
        args += ['--detector', str(detector_ck), '--emitter_arch', 'dense_det', '--hold', '', '--dens', '0.004,0.018']
    if hasattr(trainer, 'loop'): args.append('--smoke')
    with patch.object(batches, method, draw), patch.object(owner, loss_name, loss), \
         patch.object(trainer, 'make_pattern_hold', small_hold(trainer.make_pattern_hold)), \
         patch.object(config, 'DETECTOR', str(folder/'det.pt')), patch.object(config, 'EMITTER', str(folder/'head.pt')):
        trainer.main(args)
    state = torch.load(out/'final.pt', map_location='cpu', weights_only=False)['model']
    import hashlib
    digest = {k:hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k,v in state.items()}
    return samples, losses, digest


def exact_replay(revision=BASE):
    # Reproducible scatter accumulation and GEMMs on the same GPU. Use a fresh process so that the
    # cuBLAS workspace setting takes effect even when the test runner already initialized CUDA.
    # CUDA warns for the simulator's short cumsum even in a seeded replay. Assert bit equality below.
    torch.use_deterministic_algorithms(True, warn_only=True)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        fixture(folder/'det.pt')
        det2 = detector.load_for_training(str(folder/'det.pt'), True)
        torch.save(dict(args=dict(norm='pixel', illum=1), model=det2.state_dict()), folder/'p2det.pt')
        torch.save(dict(args=dict(emitter_arch='dense_det'), model=EmitterNetDenseDet().state_dict()), folder/'head.pt')
        for trainer, pass2 in [(detector, False), (emitter, False), (detector, True), (emitter, True)]:
            is_detector = trainer is detector
            modules = {name: sys.modules[name] for name in ('simcode.simulate.acquisition', 'simcode.simulate.batches',
                                                             'simcode.simulate.targets', 'simcode.emitter.heldout')}
            try:
                for name in modules:
                    sys.modules[name] = legacy(name, revision)
                old = legacy(trainer.__name__, revision)
                expected, old_losses, old_state = record(old, sys.modules['simcode.simulate.batches'].TrainingBatches,
                                              folder, folder/'baseline', [], is_detector, pass2)
            finally:
                sys.modules.update(modules)
            actual, new_losses, new_state = record(trainer, TrainingBatches, folder, folder/f'current-{is_detector}-{pass2}', ['--halo', '0'], is_detector, pass2)
            assert old_state == new_state, 'checkpoint tensors differ'
            assert len(actual) == len(expected) == 3 + int(pass2)  # includes the seeded held-out batch
            assert len(old_losses) == len(new_losses) == 3
            for a, b in zip(actual, expected):
                assert len(a) == len(b) and all(torch.equal(t, u) if torch.is_tensor(t) else t == u for t, u in zip(a, b)), 'simulated batches differ'
            assert all(torch.equal(t, u) for t, u in zip(old_losses, new_losses)), 'training losses differ'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
class TestTrainingHalo(unittest.TestCase):
    def test_zero_matches_pre_halo_trainers(self):
        self.assertEqual(detector.parser().parse_args([]).halo, 0)
        self.assertEqual(emitter.parser().parse_args([]).halo, 0)
        subprocess.run([sys.executable, __file__, '--replay'], cwd=ROOT, check=True,
                       env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'))

    def test_master_training_exact(self):
        subprocess.run([sys.executable, __file__, '--replay', '4f3e051'], cwd=ROOT, check=True,
                       env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'))

    def test_target_camera_coordinates(self):
        side = 112
        x = torch.tensor([80.], device='cuda')
        y = x + 2
        b = x.long()*0
        gt = dict(x=x, y=y, fov=b, t0=x, t1=x, phot=torch.ones(1, 6, device='cuda'))
        field = torch.arange(side**2, device='cuda').float().reshape(1, 1, side, side)
        batch = dict(frames=field.expand(-1, 6, -1, -1), gt=gt, bg=field.expand(-1, 6, -1, -1),
                     rn=field, patt=x)
        m = dict(b=b, g=b, ix=x.long(), iy=y.long())
        t = targets.emitter_targets(batch, m, lambda _: torch.ones(1, 21, 21, device='cuda'))
        expected = field[0, 0, 82, 80]
        torch.testing.assert_close(t['bgt_px'], expected.expand(1, 6))
        torch.testing.assert_close(t['rn2'], expected.square().reshape(1, 1))

    def test_pass2_trainers(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            det, head = d/'det.pt', d/'head.pt'
            fixture(det)
            torch.save(dict(args=dict(emitter_arch='dense_det'), model=EmitterNetDenseDet().state_dict()), head)
            common = ['--smoke', '--illum', '1', '--batch', '2', '--steps', '1', '--eval_every', '1', '--halo', '24',
                      '--calib', 'models/g13/calib_gauss1.3.psf.zip', '--lr', '0.000001']

            with patch.object(detector, 'make_pattern_hold', small_hold(detector.make_pattern_hold)):
                detector.main(common + ['--init', str(det), '--out', str(d/'p2det')])
            with patch.object(config, 'DETECTOR', str(det)), patch.object(config, 'EMITTER', str(head)), \
                 patch.object(emitter, 'make_pattern_hold', small_hold(emitter.make_pattern_hold)):
                emitter.main(common + ['--init', str(head), '--emitter_arch', 'dense_det',
                                       '--detector', str(d/'p2det'/'final.pt'), '--out', str(d/'p2head')])
            for run in ('p2det', 'p2head'):
                self.assertGreater((d/run/'eval.jsonl').stat().st_size, 0)
                ck = torch.load(d/run/'final.pt', weights_only=False)
                self.assertEqual(ck['args']['halo'], 24)

    def test_halo_heldout_windows(self):
        from simcode.detector.model import load
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d)/'det.pt'
            fixture(ck)
            path = Path(d)/'heldout.pt'
            heldout.prep([('iso', 2), ('pair2', 2), ('rs25x', 2)], windows=True, halo=24, detector=str(ck), out=str(path))
            scenes = torch.load(path, weights_only=False)
            heldout.validate_halo(scenes, 24)
            with self.assertRaises(ValueError):
                heldout.validate_halo(scenes, 0)
            det, _ = load(str(ck))
            for scene in scenes.values():
                self.assertTrue(targets.interior(scene['x'], scene['y'], 112, 24).all())
                self.assertEqual(scene['windows'][0]['frames'].shape[-2:], (112, 112))
            for arch in ('patch', 'dense', 'dense_frame', 'dense_det'):
                with self.subTest(arch=arch), torch.no_grad():
                    head = build_emitter(dict(emitter_arch=arch), illum=False).cuda().eval()
                    for scene in scenes.values():
                        rows = sum(len(o['I']) for _, o in heldout._heldout_outputs(head, scene, 32, det))
                        self.assertEqual(rows, len(scene['Ig']))

    def test_core_and_neighbours(self):
        side, h = 20, 4
        x = torch.tensor([3., 4., 10., 16.], device='cuda')
        y = x*0 + 8
        f = torch.zeros_like(x, dtype=torch.long)
        gt = dict(fov=f, x=x, y=y, onf=torch.ones(4, 6, device='cuda'), phot=torch.full((4, 6), 200., device='cuda'))
        batch = dict(nb=1, gt=gt, frames=torch.zeros(1, 6, side, side, device='cuda'))
        label, ign, tid, off = detector.supervised_targets(batch, side, h)
        self.assertEqual(label.shape[-2:], (12, 12))
        self.assertEqual(tid[label.bool()].tolist(), [1, 2])
        positives, w, wmap = detector.weights(batch, label, tid, halo=h)
        self.assertEqual(targets.gt_nn(gt, per_fov=True)[tid[positives]].tolist(), [1., 6.])
        lg = torch.randn(1, side, side, device='cuda', requires_grad=True)
        out = dict(logit=lg, dxy=lg[:, None].expand(-1, 2, -1, -1), log_sig=lg*0)
        detector.loss_of(out, label, ign, off, positives, w, wmap, 1., halo=h)[0].backward()
        self.assertEqual(torch.count_nonzero(lg.grad), torch.count_nonzero(lg.grad[..., h:-h, h:-h]))
        c = dict(b=f, ix=x.long(), iy=y.long(), x=x, y=y, logit=x*0+1)
        m = targets.match_gt(batch, c, halo=h)
        self.assertEqual(m['g'].tolist(), [1, 2])
        self.assertEqual(m['nn'].tolist(), [1., 6.])
        self.assertIsNone(targets.match_gt(batch, {k:v[:1] for k,v in c.items()}, halo=h))


if __name__ == '__main__':
    if '--replay' in sys.argv:
        exact_replay(sys.argv[2] if len(sys.argv) > 2 else BASE)
    else:
        unittest.main()
