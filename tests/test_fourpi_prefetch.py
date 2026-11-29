"""Scene prefetch (simcode.detector.prefetch) on the 4Pi trainers: the 4Pi detection network (train6 with Sim4Pi) and the 4Pi joint
intensity solve (train_jsolve4pi, default 2 workers; the older key 'prefetch' still accepted):
  * the prefetched batches = the in-process stream, bit for bit, from a resume step (2 workers);
  * train_jsolve4pi end to end, prefetch_workers 0 vs 2 (and the legacy 'prefetch' key), 2 steps + a resume to 4, deterministic kernels:
    identical weights and logged losses.
Run: CUDA_VISIBLE_DEVICES=<one GPU> python -m pytest tests/test_fourpi_prefetch.py (skipped without the 4Pi files)."""
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_fourpi_ddp as F
from test_v1net_prefetch import same, DET_SHIM

from simcode.detector import prefetch as PF

BASE = os.path.expanduser('~/simcode2/out/4pi_final/smoke/v4b/det/v1net.pt')    # a small-run 4Pi detection network (bg_frames 1)
pytestmark = F.pytestmark + [pytest.mark.skipif(not os.path.exists(BASE), reason='4Pi smoke detection network not available')]
SMALL_A = {k: v for k, v in F.SMALL_A.items() if k != 'bg_frames'}


def _compare(source, local, start, stop, n=2):
    ref = list(local)
    assert [s for s, _ in ref] == list(range(start, stop))
    with PF.Prefetch(source, start, stop, n=n) as pf:
        for s, b in ref:
            same(pf.get(s), b, f'step {s}')


def test_stream_train6_fourpi(tmp_path):
    from simcode.detector import train as M
    cfg = dict(live=F._live(tmp_path), batch=2, size=32, halo=0, label_min=150, photon_label='detected', stage='base', mix_presets=1,
               model={k: v for k, v in SMALL_A.items() if k != 'bg_frames'})
    S = M.make_sim(cfg, 20261128, cfg['batch'])
    assert type(S).__name__ == 'Sim4Pi'
    start, stop = 3, 7
    local = ((step, S.make(sc)) for step, sc in enumerate(S.training_scenes(stop - start, start, mix=1), start))
    _compare(functools.partial(M.prefetch_source, cfg, 20261128, cfg['batch']), local, start, stop)


JS_MODEL = dict(M=6, nb_r=11.5, logw_clamp=4.0, learn_bg=True, w_frames='per_frame', basis=['inc', 'cr', 'ci', 'dx', 'dy', 'dz'],
                export_flat=True, nb_basis=['inc', 'cr', 'ci'], solve='field')


def _js_cfg(live, **kw):
    return dict(dict(live=live, base=BASE, seed=20261128, batch=4, size=64, halo=0, label_min=150, photon_label='detected', model=JS_MODEL,
                     p_joint=0.5, p_nb=0.3, bg_start='auto', val_batches=2, log_every=2, save_every=2, warmup=2), **kw)


def test_stream_jsolve4pi(tmp_path):
    from simcode.intensity_solve import train_fourpi as M
    from simcode.detector.infer import load_base
    from simcode.detector.sim4pi import Sim4Pi
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True      # the trainer's settings
    cfg = _js_cfg(F._live(tmp_path))
    A, _ = load_base(BASE, 'cuda')
    S = Sim4Pi(cfg['live'], cfg['seed'], cfg['batch'], size=cfg['size'], halo=0, label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    start, stop = 2, 6
    local = ((step, M.prepare(S, A, sc, cfg, None)) for step, sc in enumerate(S.training_scenes(stop - start, start), start))
    _compare(functools.partial(M.prefetch_source, cfg, cfg['seed'], cfg['batch']), local, start, stop)


def _run(out, steps, live, **kw):
    cfg = dict(_js_cfg(live, **kw), out=str(out), steps=steps)
    out.mkdir(parents=True, exist_ok=True)
    cj = out.parent/f'{out.name}.json'; cj.write_text(json.dumps(cfg))
    shim = out.parent/'det_shim.py'; shim.write_text(DET_SHIM)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(F.ROOT), os.path.expanduser('~/tpsf_cc0ce45')]), OMP_NUM_THREADS='2',
               CUBLAS_WORKSPACE_CONFIG=':4096:8')
    r = subprocess.run([sys.executable, str(shim), 'simcode.intensity_solve.train_fourpi', '--config', str(cj)], cwd=out.parent, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return [json.loads(l) for l in (out/'train.log').read_text().splitlines()]


def test_jsolve4pi_prefetch_bit_identical(tmp_path):
    live = F._live(tmp_path)
    runs = {'w0': dict(prefetch_workers=0), 'w2': dict(), 'legacy0': dict(prefetch=0)}      # w2: the default (2 workers)
    logs = {}
    for name, kw in runs.items():
        out = tmp_path/name
        _run(out, 2, live, **kw)
        logs[name] = _run(out, 4, live, **kw)
        assert [d['step'] for d in logs[name]] == [0, 2, 2, 4]
        rc = json.loads((out/'config.resolved.json').read_text())
        assert rc['prefetch_workers'] == (2 if name == 'w2' else 0)
    assert logs['w2'][-1]['prefetch_workers'] == 2 and 'prefetch_wait_s' in logs['w2'][-1]
    for name in ('w2', 'legacy0'):
        for a, b in zip(logs['w0'], logs[name]):
            for k in ('train_loss', 'val_nll'):
                if k in a:
                    assert a[k] == b[k], (name, a['step'], k, a[k], b[k])
        wa = torch.load(tmp_path/'w0'/'intensity_solve_4pi.pt', map_location='cpu'); wb = torch.load(tmp_path/name/'intensity_solve_4pi.pt', map_location='cpu')
        assert set(wa) == set(wb) and all(torch.equal(wa[k], wb[k]) for k in wa), name
