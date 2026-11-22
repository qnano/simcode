"""Run the pass-1 m1809 ablation in the P1 environment on qnano1, or print its checkpoint table."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


REPO = Path.home() / 'simcode2'
OUTPUT = Path('/mnt/data/dmdsf/simcode2_out/codex_arch')
PILOT = REPO / 'out/unet_pilot/U2C/args.json'
DP = REPO / 'out/dense_pilot'
CHECKOUT = Path(__file__).resolve().parents[1]
GPUS = {'2': 'GPU-f4ba66b9-0a4f-e6c2-0471-05d9c8a62bda'}
FULL = (48, 96, 160)
ARMS = ('U2C-free', 'U2C-free-BN', 'U2C-free-MIXpix', 'U2C-free-MIXcand')
STEPS = tuple(range(4000, 32001, 4000))
BINS = ('<1000', '1000-2500', '>2500')
REFERENCE = OUTPUT / 'validation/free_reference_32000.json'


def model_args(arm):
    if arm not in (*ARMS, 'U2C'):
        raise ValueError(arm)
    return dict(trunk='unet2', unet_norm='batch' if arm == 'U2C-free-BN' else 'pixel',
                unet_ch=FULL, frame_unet_ch=FULL, frame_ch=16, head_ch=64, head_blocks=3,
                readout='psf' if arm == 'U2C' else 'free')


def train_command(arm):
    if arm not in ARMS:
        raise ValueError(f'Not a free study arm: {arm}')
    from simcode.emitter.train import parser
    fields = vars(parser().parse_args([]))
    args = {k: v for k, v in json.loads(PILOT.read_text()).items() if k in fields and v is not None}
    assert (args['batch'], args['size'], args['halo'], args['seed'], args['illum']) == (16, 64, 16, 1, 0)
    args.update(model_args(arm), opt='lion', lr=2e-5, wd=0.01, sched='step', step_every=8000,
                gamma=0.5, w_mr=0., w_slope=0., steps=STEPS[-1], data_seed=1, ckpt_every=4000, eval_every=1000,
                out=str(OUTPUT / arm))
    cmd = [sys.executable, '-u', '-m', 'simcode.emitter.train']
    for k, value in args.items():
        cmd.append('--' + k)
        cmd.extend(str(v) for v in (value if isinstance(value, (list, tuple)) else (value,)))
    if arm == 'U2C-free-MIXpix':
        cmd.extend(('--aux_mix', '0.05'))
    elif arm == 'U2C-free-MIXcand':
        cmd.append('--cand_mix')
    return cmd


def gpu_rows(table, fields):
    output = subprocess.check_output(['nvidia-smi', '--query-' + table + '=' + fields,
                                      '--format=csv,noheader,nounits'], text=True, timeout=15)
    return [r for r in csv.reader(output.splitlines(), skipinitialspace=True) if r]


def idle_gpus():
    """Return free MiB by UUID for eligible cards with zero compute processes."""
    try:
        devices = {i: (u, m) for i, u, m in gpu_rows('gpu', 'index,uuid,memory.free')}
        busy = {r[0] for r in gpu_rows('compute-apps', 'gpu_uuid,pid,used_memory')}
    except (subprocess.SubprocessError, OSError) as exc:
        print(time.ctime(), 'GPU query failed', exc, flush=True)
        return {}
    idle = {}
    for index, uuid in GPUS.items():
        if index not in devices or devices[index][0] != uuid:
            raise RuntimeError(f'GPU {index} UUID mismatch: {devices.get(index)}')
        if uuid not in busy:
            idle[uuid] = int(devices[index][1])
    return idle


def start(cmd, log, gpu):
    with log.open('x') as stream:
        job = subprocess.Popen(cmd, cwd=CHECKOUT, stdout=stream, stderr=subprocess.STDOUT,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
    print(time.ctime(), gpu, 'pid', job.pid, log, shlex.join(cmd), flush=True)
    return job


def evaluate_command(run, step, result):
    return [sys.executable, '-u', '-m', 'examples.free_readout_crlb',
            '--hold', str(DP / 'hold/crlb_hold_v4.pt'), '--detector', str(REPO / 'models/m1809/detector_pass1.pt'),
            '--ckpt', str(run / f'ckpt_{step}.pt'), '--out', str(result)]


def wait_for_gpu(arm, gpu, minimum):
    while idle_gpus().get(gpu, 0) < minimum:
        print(time.ctime(), 'waiting', arm, gpu, flush=True)
        time.sleep(120)


def train_arm(arm):
    from examples.free_readout_crlb import evaluate
    import torch
    from simcode.emitter import train

    run = OUTPUT / arm
    hold = None

    def score(head, detector, step):
        nonlocal hold
        ck = run / f'ckpt_{step}.pt'
        if not ck.is_file():
            raise RuntimeError(f'Checkpoint write failed: {ck}')
        if hold is None:
            hold = torch.load(DP / 'hold/crlb_hold_v4.pt', map_location='cpu', weights_only=False)
        was_training = head.training
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                metrics = evaluate(head, hold, detector, chunk=128)
        finally:
            head.train(was_training)
        result = run / f'crlb_{step}.json'
        tmp = result.with_suffix('.tmp')
        tmp.write_text(json.dumps({str(ck): dict(step=step, **metrics)}, indent=1))
        tmp.replace(result)

    train.main(train_command(arm)[4:], checkpoint_callback=score)


def run_arm(arm, gpu):
    run = OUTPUT / arm
    if not (run / 'final.pt').is_file():
        if run.exists():
            raise FileExistsError(f'incomplete existing run: inspect {run} before restarting')
        cmd = [sys.executable, '-u', '-m', 'examples.u2c_study', 'train', arm]
        wait_for_gpu(arm, gpu, 18000)
        run.mkdir()
        trainer = start(cmd, run / 'train.log', gpu)
        if trainer.wait() or not (run / 'final.pt').is_file():
            raise RuntimeError(f'{arm} trainer exited {trainer.returncode}, see {run}')
    # Verify every saved checkpoint has its score before moving to the next arm.
    for step in STEPS:
        result = run / f'crlb_{step}.json'
        if result.is_file() and any(v['step'] == step for v in json.loads(result.read_text()).values()):
            continue
        if not (run / f'ckpt_{step}.pt').is_file():
            raise FileNotFoundError(run / f'ckpt_{step}.pt')
        wait_for_gpu(arm, gpu, 7000)
        evaluator = start(evaluate_command(run, step, result), run / f'crlb_{step}.log', gpu)
        if evaluator.wait() or not result.is_file():
            raise RuntimeError(f'{arm} evaluation failed at {step}, see {run}')
    print(time.ctime(), arm, 'complete', flush=True)


def queue():
    import fcntl
    gpu = GPUS['2']
    with (OUTPUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not REFERENCE.exists():
            wait_for_gpu('U2C saved reference', gpu, 7000)
            cmd = evaluate_command(OUTPUT / 'U2C', 32000, REFERENCE)
            job = start(cmd, REFERENCE.with_suffix('.log'), gpu)
            if job.wait() or not REFERENCE.exists():
                raise RuntimeError('Failed to score the saved reference')
        for arm in ARMS:
            try:
                run_arm(arm, gpu)
            except RuntimeError as exc:
                (OUTPUT / arm / 'failure.txt').write_text(str(exc) + '\n')
                print(time.ctime(), arm, 'failed', exc, flush=True)


def summary():
    if not REFERENCE.is_file():
        print('Waiting for the saved 32k U2C reference scores.')
        return
    baseline, = json.loads(REFERENCE.read_text()).values()
    keys = ('ratio_x','ratio_y','ratio_z','zs_x','zs_y','zs_z','dIfr_rel_med','mod_slope')
    print('Reference: U2C at 32k. Each cell gives arm/reference. z-scores are RMS; frame error is median relative absolute error.')
    print('arm step group bin n ' + ' '.join(keys))
    for arm in ARMS:
        run = OUTPUT / arm
        if not run.exists():
            print(arm, 'pending')
            continue
        if (run / 'failure.txt').exists():
            print(arm, 'failed', (run / 'failure.txt').read_text().strip())
        if (run / 'log.jsonl').exists():
            rows = [json.loads(s) for s in (run / 'log.jsonl').read_text().splitlines(keepends=True) if s.endswith('\n')]
            if rows:
                bad = [r['step'] for r in rows if r.get('nonfinite', 0) > 0]
                print(arm, 'latest training step', rows[-1]['step'], 'non-finite loss windows', bad)
        for step in STEPS:
            path = run / f'crlb_{step}.json'
            if not path.is_file():
                continue
            scores, = json.loads(path.read_text()).values()
            for group in ('all', 'iso', 'crowded(nn<2.5)'):
                for label in BINS:
                    if label in scores[group] and label in baseline[group]:
                        row, ref = scores[group][label], baseline[group][label]
                        print(arm, step, group, label, row['n'], *(f'{row[k]:.4f}/{ref[k]:.4f}' for k in keys))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('queue', 'summary', 'train'))
    ap.add_argument('arm', choices=ARMS, nargs='?')
    args = ap.parse_args()
    if args.action == 'train':
        if not args.arm: ap.error('train requires an arm')
        train_arm(args.arm)
    else:
        (queue if args.action == 'queue' else summary)()
