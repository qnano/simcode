"""Replay the default plain trainers against 43279f8 in independent Python processes.

Set PLAIN_REFERENCE_TORCH_PSF to the original 44b387a checkout to test the dependency
migration too. Both runs otherwise use the installed torch-psf. Requires CUDA and Git history.
"""
import torch
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
BASE = '43279f8'


def record(folder):
    import torch
    from simcode.plain import run
    from simcode import psf as spsf
    from simcode.plain import config, psf, train

    torch.use_deterministic_algorithms(True, warn_only=True)
    # A measured-table style fixture exercises both the knot converter and the PSF zip reader.
    axis = torch.arange(70) / 2 - 17.5
    z = torch.arange(21)[:, None, None] / 10 - 1
    sx, sy = 1.35 + .4 * z, 1.35 - .4 * z
    knots = torch.exp(-.5 * ((axis / sx)**2 + (axis[:, None] / sy)**2)) / (2 * torch.pi * sx * sy)
    spline = psf.knots_to_spline(dict(knots=knots, S=2, hz=.1, z0=-1.), device='cpu')
    path = str(folder/'fixture.psf.zip')
    spsf.save_zip(path, spline)
    c = config.load(psf=[path])
    captured = {}
    for kind in ('detector', 'emitter'):
        c[kind].update(steps=1, batch=2)
        if hasattr(getattr(train, 'loop', None), 'side_rng'):
            c[kind]['eval_every'] = 0   # the TensorBoard validation scene (own RNG) is not part of the reference capture
        step = 0
        simulate = train.PlainSim.scene
        loss_name = 'loss_of' if kind == 'detector' else 'loss_terms'
        owner = train
        if hasattr(train, 'loop'):
            owner = train.loop.losses if kind == 'detector' else train.loop.emitter
            c[kind]['smoke'] = True
        criterion = getattr(owner, loss_name)

        def draw(sim, *args, **kwargs):
            nonlocal step
            scene = simulate(sim, *args, **kwargs)
            for k, v in {**scene, **scene['gt']}.items():
                if torch.is_tensor(v):
                    captured[f'{kind}/{step}/{k}'] = v.detach().cpu().numpy()
            step += 1
            return scene

        def loss(*args, **kwargs):
            result = criterion(*args, **kwargs)
            captured[f'{kind}/{step}/loss'] = result[0].detach().cpu().numpy()
            return result

        with patch.object(train.PlainSim, 'scene', draw), patch.object(owner, loss_name, loss), \
             patch.object(train, 'hold_batches', return_value=[]):
            if kind == 'detector':
                train.train_detector(c, str(folder/kind))
                ck = torch.load(folder/kind/'final.pt', weights_only=False)
                # Two detector updates give few p >= .5 rows. Raise only the score bias so
                # both emitter trainers receive matches from the real T=3 detector.
                ck['model']['head.2.bias'][0] += 6
                torch.save(ck, folder/'candidates.pt')
            else:
                train.train_emitter(c, str(folder/kind), str(folder/'candidates.pt'))
        if '--weights' in sys.argv:
            state = torch.load(folder/kind/'final.pt', map_location='cpu', weights_only=False)['model']
            import hashlib
            for name, tensor in state.items():
                captured[f'{kind}/weights/{name}'] = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
        assert step == 2 and all(f'{kind}/{i}/loss' in captured for i in (1, 2))
    det, head = run.load_model(f"{folder/'candidates.pt'},{folder/'emitter'/'final.pt'}")
    win = torch.from_numpy(captured['emitter/1/frames'][:1, :, :16, :16]).cuda()
    cols = run.localize(det, head, train.Template.of_config(c), win, torch.tensor([1], device='cuda'), .5, chunk=17)
    assert cols is not None
    captured.update({f'localize/{k}': v for k, v in cols.items()})
    np.savez(folder/'capture.npz', **captured)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('revision', [BASE, '4f3e051'])
def test_default_plain_training_exact(revision):
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)/'base'
        cmd = ['git', '-c', f'safe.directory={ROOT.as_posix()}', '-C', str(ROOT), 'archive',
               '--format=zip', revision, 'simcode']
        with zipfile.ZipFile(io.BytesIO(subprocess.check_output(cmd))) as archive:
            archive.extractall(base)
        dumps = []
        for label, code in [('base', base), ('current', ROOT)]:
            out = Path(temp)/f'{label}_output'
            out.mkdir()
            paths = [str(code)]
            if label == 'base' and os.getenv('PLAIN_REFERENCE_TORCH_PSF'):
                paths.append(os.environ['PLAIN_REFERENCE_TORCH_PSF'])
            paths.extend(sys.path)
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), CUBLAS_WORKSPACE_CONFIG=':4096:8')
            subprocess.run([sys.executable, __file__, '--record', *(['--weights'] if revision == '4f3e051' else []), str(out)], env=env, cwd=code, check=True)
            dumps.append(out/'capture.npz')
        with np.load(dumps[0]) as old, np.load(dumps[1]) as new:
            assert set(old.files) == set(new.files)
            for key in old.files:
                a, b = old[key], new[key]
                assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), key


if __name__ == '__main__':
    if '--record' in sys.argv:
        record(Path(sys.argv[-1]))
    else:
        test_default_plain_training_exact(BASE)
        print('default detector and emitter batches and losses are bit-identical')
