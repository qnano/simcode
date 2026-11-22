"""Run from the U-Net checkout in P1's Python environment: python -m examples.unet_pilot_queue."""
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from examples.head_pilot_queue import REPO, train_command
from simcode.emitter.heldout import default_path


CHECKOUT = Path(__file__).resolve().parents[1]
OUTPUT = REPO / 'out/unet_pilot'
ARMS = [('U2C', 'unet2', 64, 3), ('U2T', 'unet2', 16, 0), ('U1C', 'unet1', 64, 3)]


def query(table, fields):
    rows = subprocess.check_output(
        ['nvidia-smi', f'--query-{table}={fields}', '--format=csv,noheader,nounits'], text=True)
    return list(csv.reader(rows.splitlines(), skipinitialspace=True))


def main():
    path = REPO / 'out/dense_pilot/P1/dense/args.json'
    reference = json.loads(path.read_text())
    if reference.get('emitter_arch') != 'dense' or reference.get('illum') != 0 or reference.get('seed') is None:
        raise ValueError(f'Expected a seeded dense pass-1 recipe in {path}')
    if not reference.get('hold'):
        reference['hold'] = default_path(4, windows=True, halo=16)
    pending = [(arm, train_command(reference, arm, width, depth, output=OUTPUT, trunk=trunk))
               for arm, trunk, width, depth in ARMS]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for arm, _ in pending:
        if (OUTPUT / arm).exists():
            raise FileExistsError(OUTPUT / arm)
    allowed = {i.strip() for i in os.environ.get('HEAD_PILOT_GPUS', '0').split(',')}
    jobs = {}
    failed = []
    peak = 0
    print(f'P1 recipe {path}, seed {reference["seed"]}, GPUs {sorted(allowed)}', flush=True)
    while pending or jobs:
        for pid, (job, arm, _) in list(jobs.items()):
            status = job.poll()
            if status is not None:
                del jobs[pid]
                print(time.ctime(), arm, 'exit', status, flush=True)
                if status:
                    failed.append(arm)
        if pending:
            devices = [(idx, uuid, int(free)) for idx, uuid, free in query('gpu', 'index,uuid,memory.free')
                       if idx in allowed]
            if {idx for idx, _, _ in devices} != allowed:
                raise ValueError(f'Unknown GPU in HEAD_PILOT_GPUS={sorted(allowed)}')
            clients = query('compute-apps', 'gpu_uuid,pid,used_gpu_memory')
            # U2C has both the frame encoder and the large head. Measure its footprint through
            # its first evaluation/checkpoint before placing a second trainer on the same card.
            for _, pid, mib in clients:
                if int(pid) in jobs and jobs[int(pid)][1] == 'U2C' and mib.isdigit():
                    peak = max(peak, int(mib))
            measured = peak and (OUTPUT / 'U2C/ckpt_1000.pt').is_file()
            resident = {int(pid): int(mib) for _, pid, mib in clients if mib.isdigit()}
            slots = []
            for idx, uuid, free in devices:
                active = [pid for pid, (_, _, u) in jobs.items() if u == uuid]
                busy = any(u == uuid for u, _, _ in clients)
                # A just-started process may have allocated little or no GPU memory yet.
                reserve = sum(max(0, peak - resident.get(pid, 0)) for pid in active)
                single = not active and (not measured or not busy or free >= peak)
                pair = len(active) == 1 and measured and free - reserve >= peak * 1.25 + 1024
                if single or pair:
                    slots.append((len(active), -free, idx, uuid))
            if slots:
                _, _, idx, uuid = min(slots)
                arm, cmd = pending.pop(0)
                run = OUTPUT / arm
                run.mkdir()
                with (run / 'train.log').open('x') as log:
                    job = subprocess.Popen(cmd, cwd=CHECKOUT, stdout=log, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
                jobs[job.pid] = (job, arm, uuid)
                print(time.ctime(), f'{arm} PID {job.pid} GPU {idx}: {shlex.join(cmd)}', flush=True)
                continue
        if pending or jobs:
            time.sleep(15)
    if failed:
        raise SystemExit(f'Failed arms {failed}, see {OUTPUT}/<arm>/train.log')


if __name__ == '__main__':
    main()
