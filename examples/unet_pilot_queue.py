"""Run from the U-Net checkout in P1's Python environment: python -m examples.unet_pilot_queue.
UNET_PILOT_ARMS selects a comma-separated subset (default: U2C,U2T,U1C,U2F).
"""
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
ARMS = [('U2C', 'unet2', 64, 3, 'psf'), ('U2T', 'unet2', 16, 0, 'psf'),
        ('U1C', 'unet1', 64, 3, 'psf'), ('U2F', 'unet2', 64, 3, 'free')]


def selected_arms():
    selection = os.environ.get('UNET_PILOT_ARMS')
    if selection is None:
        return ARMS
    names = {s.strip() for s in selection.split(',')}
    unknown = names - {arm[0] for arm in ARMS}
    if unknown:
        raise ValueError(f'Unknown arm in UNET_PILOT_ARMS: {sorted(unknown)}')
    return [arm for arm in ARMS if arm[0] in names]


def running_arm(pid):
    """Both queues redirect stdout to the arm log, even when setproctitle replaces argv."""
    try:
        log = Path(os.readlink(f'/proc/{pid}/fd/1'))
    except OSError:
        return None
    if log.name == 'train.log' and log.parent.parent == OUTPUT.resolve() and log.parent.name in {arm[0] for arm in ARMS}:
        return log.parent.name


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
    pending = [(arm, train_command(reference, arm, width, depth, output=OUTPUT, trunk=trunk, readout=readout))
               for arm, trunk, width, depth, readout in selected_arms()]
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
            uuids = {uuid for _, uuid, _ in devices}
            clients = [(u, int(pid), mib) for u, pid, mib in query('compute-apps', 'gpu_uuid,pid,used_gpu_memory')
                       if u in uuids]
            arms = {pid: jobs[pid][1] if pid in jobs else running_arm(pid) for _, pid, _ in clients}
            # U2C has both the frame encoder and the large head. Measure its footprint through
            # its first evaluation/checkpoint before placing a second trainer on the same card.
            for _, pid, mib in clients:
                if arms[pid] == 'U2C' and mib.isdigit():
                    peak = max(peak, int(mib))
            measured = peak and (OUTPUT / 'U2C/ckpt_1000.pt').is_file()
            resident = {pid: int(mib) for _, pid, mib in clients if mib.isdigit()}
            slots = []
            for idx, uuid, free in devices:
                active = {pid for pid, (_, _, u) in jobs.items() if u == uuid}
                active.update(pid for u, pid, _ in clients if u == uuid and arms[pid])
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
