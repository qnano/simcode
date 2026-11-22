"""Queue the three qnano1 head-capacity runs from P1's recorded dense trainer arguments.

Run in the P1 Python environment with PYTHONPATH=$HOME/codex-headpilot:$HOME/tpsf_cc0ce45.
The caller redirects this queue's stdout/stderr to a log under out/head_pilot.
"""
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from simcode.emitter.train import parser


REPO = Path.home() / 'simcode2'
CHECKOUT = Path.home() / 'codex-headpilot'
OUTPUT = REPO / 'out/head_pilot'
ARMS = [('A', 32, 2), ('B', 64, 2), ('C', 64, 3)]
# (2026-11-22) only the GPUs agreed with the other qnano1 jobs (GPU 0: DECODE, GPU 1: plain trainings)
ALLOWED_GPUS = set(os.environ.get('HEAD_PILOT_GPUS', '2').split(','))


def free_gpu():
    # Query GPU UUIDs to avoid CUDA/driver index-order differences. Require no compute clients.
    def query(flag, fields):
        result = subprocess.check_output(
            ['nvidia-smi', f'--query-{flag}={fields}', '--format=csv,noheader,nounits'], text=True)
        return [row for row in csv.reader(result.splitlines(), skipinitialspace=True) if row]

    devices = [d for d in query('gpu', 'index,uuid') if d[0] in ALLOWED_GPUS]
    busy = {uuid for uuid, pid in query('compute-apps', 'gpu_uuid,pid')}
    return next(((index, uuid) for index, uuid in devices if uuid not in busy), None)


def train_command(reference, arm, width, depth, *, output=OUTPUT, **overrides):
    # Read only CLI fields. P1 also saved derived quantities like heights and z_range_um.
    cli_fields = vars(parser().parse_args([]))
    args = {k: v for k, v in reference.items() if k in cli_fields and v is not None}
    args.update(out=str(output / arm), init='', size=64, halo=16, steps=8000, ckpt_every=1000,
                eval_every=1000, head_ch=width, head_blocks=depth,
                detector=str(REPO / 'models/m1809/detector_pass1.pt'))
    args.update(overrides)
    # Relative P1 paths are relative to the source repository. Keep its input assets read-only.
    def input_path(name):
        path = Path(name).expanduser()
        if path.is_absolute():
            return str(path.resolve(strict=True))
        for base in [REPO, REPO / 'models', REPO / 'models/calib', REPO / 'models/insitu']:
            if (base / path).is_file():
                return str((base / path).resolve())
        raise FileNotFoundError(name)

    args['detector'] = input_path(args['detector'])
    args['calib'] = ','.join(input_path(name) for name in args['calib'].split(','))
    if args.get('hold'):
        args['hold'] = input_path(args['hold'])
    cmd = [sys.executable, '-u', '-m', 'simcode.emitter.train']
    for key, value in args.items():
        cmd.append(f'--{key}')
        cmd.extend(map(str, value if isinstance(value, (list, tuple)) else [value]))
    return cmd


def main():
    p1 = REPO / 'out/dense_pilot/P1'
    references = []
    for path in sorted(p1.glob('*/args.json')):
        args = json.loads(path.read_text())
        if args.get('emitter_arch') == 'dense' and args.get('steps') == 8000 and args.get('illum') == 0:
            references.append((path, args))
    if len(references) != 1:
        raise RuntimeError(f'Expected one P1 dense pass-1 reference, found {[str(p) for p, _ in references]}')
    path, reference = references[0]
    print(f'P1 recipe: {path}', flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for arm, width, depth in ARMS:
        cmd = train_command(reference, arm, width, depth)
        run = OUTPUT / arm
        if run.exists():
            raise FileExistsError(f'Arm output already exists: {run}')
        while (device := free_gpu()) is None:
            print(time.ctime(), f'{arm}: waiting for a free GPU', flush=True)
            time.sleep(180)
        index, uuid = device
        run.mkdir()
        print(time.ctime(), f'{arm}: GPU {index} ({uuid}): {shlex.join(cmd)}', flush=True)
        with (run / 'train.log').open('x') as log:
            with subprocess.Popen(cmd, cwd=CHECKOUT, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)) as job:
                print(f'{arm}: PID {job.pid}, log {log.name}', flush=True)
                if job.wait():
                    raise RuntimeError(f'{arm} failed: {log.name}')
        print(time.ctime(), f'{arm} finished', flush=True)


if __name__ == '__main__':
    main()
