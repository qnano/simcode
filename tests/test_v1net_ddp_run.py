"""Data-parallel training end to end (simcode.v1net.ddp), the real trainers on tiny configs, 2 ranks on ONE GPU (torchrun, gloo with
CUDA tensors: SIMCODE_DDP_BACKEND=gloo, SIMCODE_DDP_DEVICE=0):
train6 (detection network), train_pint (patch intensity network), train_jlearn (joint intensity solve) and train (plain trainer)
run under torchrun, write their outputs on rank 0 only, resume from their last.ckpt (under torchrun and in a single process), and the
saved weights load strictly (no 'module.' prefix) into the single-process model and the pipeline loaders (infer.load_model,
load_pint / load_jsolve, V1AltFront's PatchIntNet / JointLearnedNet construction). Bit identity of the single-process path:
test_v1net_ddp_single.py.
Run with CUDA_VISIBLE_DEVICES=<one GPU>; skipped without CUDA or the m1809 files."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
R = Path('/mnt/data/dmdsf/simcode2_out/v1net_m1809')
LIVE = str(R/'live_v3.args.json')
BASE = str(R/'base_v4/v1net.pt')
CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
LIVE_PLAIN = '/mnt/data/dmdsf/simcode2_out/tubulin_0fea4ac_joint/localization/train/detector/args.json'     # the Tubulin plain trainer's stream
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA'),
              pytest.mark.skipif(not all(os.path.exists(p) for p in (LIVE, BASE, CALIB, LIVE_PLAIN)), reason='m1809 / Tubulin files not available')]
SMALL_A = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, unet_shared_features=[8, 16], unet_combiner_features=[8, 16, 32],
               unet_combiner_output_features=16, output_head_features=8)
COMMON = dict(live=LIVE, batch=4, size=32, label_min=150, photon_label='detected', val_batches=1, log_every=2, save_every=2, warmup=2)
CFG = {
    'train6': dict(COMMON, stage='base', model=SMALL_A, tb_image_every=1000, tb_crlb_every=1000),
    'train_pint': dict(COMMON, base=BASE, calib=CALIB, model=dict(ch=8, nblk=1, n_proj=4, hidden=16, bf16=False), tb_crlb_every=1000),
    'train_jlearn': dict(COMMON, base=BASE, calib=CALIB, model=dict(wch=8, wblk=1, ch=8, nblk=1, n_proj=4, hidden=16, bf16=False)),
    'train': dict(COMMON, live=LIVE_PLAIN, label_min=100, model=dict(SMALL_A, window=3, max_bg=200)),
}
WEIGHTS = {'train6': 'v1net.pt', 'train_pint': 'pint.pt', 'train_jlearn': 'jsolve.pt', 'train': 'v1net.pt'}
TRAINERS = ['train6', 'train_pint', 'train_jlearn', 'train']


def _env(pythonpath):
    e = dict(os.environ, PYTHONPATH=os.pathsep.join([str(pythonpath), os.path.expanduser('~/tpsf_cc0ce45')]),
             SIMCODE_DDP_BACKEND='gloo', SIMCODE_DDP_DEVICE='0', OMP_NUM_THREADS='2')
    return e


DETERMINISTIC = ("import sys, runpy, torch; torch.use_deterministic_algorithms(True, warn_only=True); "
                 "torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; "
                 "m = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_module(m, run_name='__main__', alter_sys=True)")


def _train(trainer, out, steps, ddp, root=ROOT, deterministic=False):
    """one trainer run (deterministic: single process, deterministic CUDA kernels, for the bit-identity comparison)."""
    cfg = dict(CFG[trainer], out=str(out), steps=steps)
    out.mkdir(parents=True, exist_ok=True)
    (out.parent/f'{out.name}.json').write_text(json.dumps(cfg))
    head = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', '2', '-m'] if ddp else \
        ([sys.executable, '-c', DETERMINISTIC] if deterministic else [sys.executable, '-m'])
    env = dict(_env(root), CUBLAS_WORKSPACE_CONFIG=':4096:8') if deterministic else _env(root)
    r = subprocess.run(head + [f'simcode.v1net.{trainer}', '--config', str(out.parent/f'{out.name}.json')], cwd=out.parent,
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return [json.loads(l) for l in (out/'train.log').read_text().splitlines()]


def _load_pipeline(trainer, out):
    """the saved weights through the pipeline's loaders (strict state dict loads)."""
    w = str(out/WEIGHTS[trainer])
    if trainer == 'train':          # the plain trainer's v1net.json has no stage: the bare V1Net
        from simcode.v1net.model import V1Net
        M = json.loads((out/'v1net.json').read_text())
        net = V1Net(**M['model']).cuda(); net.load_state_dict(torch.load(w, map_location='cuda'))
        return net.state_dict()
    if trainer == 'train6':
        from simcode.v1net.infer import load_model
        net, M = load_model(w, dev='cuda', allow_base=True)
        return net.state_dict()
    if trainer == 'train_pint':      # the trainer's loader and V1AltFront's construction (bf16 off)
        from simcode.v1net import patch_int as PI
        from simcode.v1net.train_pint import load_pint
        _, B, _, M = load_pint(w)
        B2 = PI.PatchIntNet(**dict(M['model'], bf16=False)).cuda(); B2.load_state_dict(torch.load(w, map_location='cuda'))
        return B2.state_dict()
    from simcode.v1net import joint_learned as JL
    from simcode.v1net.train_jlearn import load_jsolve
    _, C, _, M = load_jsolve(w)
    C2 = JL.JointLearnedNet(**M['model']).cuda(); C2.load_state_dict(torch.load(w, map_location='cuda'))
    return C2.state_dict()


@pytest.mark.parametrize('trainer', TRAINERS)
def test_ddp_run_resume_and_load(tmp_path, trainer):
    out = tmp_path/'run'
    log = _train(trainer, out, 2, ddp=True)
    assert [d['step'] for d in log] == [0, 2]          # rank 0 alone writes the log
    rc = json.loads((out/'config.resolved.json').read_text())
    assert rc['ddp']['world_size'] == 2 and rc['ddp']['batch_per_rank'] == 2 and rc['ddp']['global_batch'] == 4
    ck = torch.load(out/'last.ckpt', map_location='cpu')
    assert ck['step'] == 2 and not any(k.startswith('module.') for k in ck['net'])
    log = _train(trainer, out, 4, ddp=True)            # resume from last.ckpt
    assert [d['step'] for d in log] == [0, 2, 2, 4]
    assert torch.load(out/'last.ckpt', map_location='cpu')['step'] == 4
    sd = _load_pipeline(trainer, out)
    saved = torch.load(out/WEIGHTS[trainer], map_location='cuda')
    assert set(sd) == set(saved) and all(torch.equal(sd[k], saved[k]) for k in sd)
    # a DDP checkpoint resumes in a single process as well
    log = _train(trainer, out, 6, ddp=False)
    assert log[-1]['step'] == 6 and 'ddp' not in json.loads((out/'config.resolved.json').read_text())
