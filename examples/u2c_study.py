"""Run the pass-1 m1809 ablation in the P1 environment on qnano1, or print its checkpoint table."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


REPO = Path.home() / 'simcode2'
OUTPUT = REPO / 'out/codex_arch'
PILOT = REPO / 'out/unet_pilot/U2C/args.json'
DP = REPO / 'out/dense_pilot'
CHECKOUT = Path(__file__).resolve().parents[1]
GPUS = {'2': 'GPU-f4ba66b9-0a4f-e6c2-0471-05d9c8a62bda', '0': 'GPU-5745b162-08ed-d8a1-9449-49bbd2401b61'}
FULL = (48, 96, 160)
LEAN = (24, 48, 80)
# Frame width, context width, candidate width, candidate block count.
ARMS = {
    'U2C': (FULL, FULL, 64, 3),
    'U2C-BN': (FULL, FULL, 64, 3),
    'U2C-MIXpix': (FULL, FULL, 64, 3),
    'U2C-MIXcand': (FULL, FULL, 64, 3),
    'LeanFrame': (LEAN, FULL, 64, 3),
    'LeanContext': (FULL, LEAN, 64, 3),
    'LeanBoth': (LEAN, LEAN, 64, 3),
    'Head64x2': (FULL, FULL, 64, 2),
    'Head96x3': (FULL, FULL, 96, 3),
}
STEPS = (4000, 8000, 16000, 24000, 32000)
BINS = ('<1000', '1000-2500', '>2500')


def model_args(arm):
    frame, context, width, blocks = ARMS[arm]
    return dict(trunk='unet2', unet_norm='batch' if arm == 'U2C-BN' else 'pixel',
                unet_ch=context, frame_unet_ch=frame, frame_ch=16,
                head_ch=width, head_blocks=blocks, readout='psf')


def train_command(arm):
    from simcode.emitter.train import parser
    fields = vars(parser().parse_args([]))
    args = {k: v for k, v in json.loads(PILOT.read_text()).items() if k in fields and v is not None}
    assert (args['batch'], args['size'], args['halo'], args['seed'], args['illum']) == (16, 64, 16, 1, 0)
    args.update(model_args(arm), opt='lion', lr=2e-5, wd=0.01, sched='step', step_every=8000,
                gamma=0.5, steps=STEPS[-1], data_seed=1, ckpt_every=4000, eval_every=1000,
                out=str(OUTPUT / arm))
    cmd = [sys.executable, '-u', '-m', 'simcode.emitter.train']
    for k, value in args.items():
        cmd.append('--' + k)
        cmd.extend(str(v) for v in (value if isinstance(value, (list, tuple)) else (value,)))
    if arm == 'U2C-MIXpix':
        cmd.extend(('--aux_mix', '0.05'))
    elif arm == 'U2C-MIXcand':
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


def evaluate_command(run, step):
    return [sys.executable, '-u', str(DP / 'scripts/crlb_hold.py'), 'eval',
            '--hold', str(DP / 'hold/crlb_hold_v4.pt'), '--detector', str(REPO / 'models/m1809/detector_pass1.pt'),
            '--ckpts', str(run / f'ckpt_{step}.pt'), '--out', str(run / f'crlb_{step}.json')]


def wait_for_gpu(arm, gpu, minimum):
    while idle_gpus().get(gpu, 0) < minimum:
        print(time.ctime(), 'waiting', arm, gpu, flush=True)
        time.sleep(120)


def run_arm(arm, gpu):
    run = OUTPUT / arm
    if not (run / 'final.pt').is_file():
        if run.exists():
            raise FileExistsError(f'incomplete existing run: inspect {run} before restarting')
        cmd = train_command(arm)
        wait_for_gpu(arm, gpu, 18000)
        run.mkdir()
        trainer = start(cmd, run / 'train.log', gpu)
        if trainer.wait() or not (run / 'final.pt').is_file():
            raise RuntimeError(f'{arm} trainer exited {trainer.returncode}, see {run}')
    # Give each trainer the full card for its peak-density batches. Evaluate the five
    # fixed checkpoints before starting the next arm. heldout5 is also scored during training.
    for step in STEPS:
        result = run / f'crlb_{step}.json'
        if result.is_file() and any(v['step'] == step for v in json.loads(result.read_text()).values()):
            continue
        if not (run / f'ckpt_{step}.pt').is_file():
            raise FileNotFoundError(run / f'ckpt_{step}.pt')
        wait_for_gpu(arm, gpu, 7000)
        evaluator = start(evaluate_command(run, step), run / f'crlb_{step}.log', gpu)
        if evaluator.wait() or not result.is_file():
            raise RuntimeError(f'{arm} evaluation failed at {step}, see {run}')
    print(time.ctime(), arm, 'complete', flush=True)


def queue():
    import fcntl
    with (OUTPUT / 'queue.lock').open('a') as lock, ThreadPoolExecutor(max_workers=len(GPUS)) as workers:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending, active = list(ARMS), {}
        while pending or active:
            for gpu, (arm, task) in list(active.items()):
                if task.done():
                    del active[gpu]
                    try:
                        task.result()
                    except RuntimeError as exc:
                        if not (OUTPUT / arm).is_dir():
                            raise
                        (OUTPUT / arm / 'failure.txt').write_text(str(exc) + '\n')
                        print(time.ctime(), arm, 'failed', exc, flush=True)
                        if arm == 'U2C':
                            raise
            if pending:
                for gpu, free in idle_gpus().items():
                    if pending and gpu not in active and free >= 18000:
                        arm = pending.pop(0)
                        active[gpu] = (arm, workers.submit(run_arm, arm, gpu))
            if active:
                wait([task for _, task in active.values()], timeout=120, return_when=FIRST_COMPLETED)
            elif pending:
                print(time.ctime(), 'waiting', pending[0], 'for idle GPU 2 or 0 with 18000 MiB free', flush=True)
                time.sleep(120)


def precision(r):
    # The pilot's "all z" column is the robust normalized error, unlike its isolated ratios.
    return {**{f'iso {b} {a}': r['iso'][b]['ratio_' + a] for b in BINS for a in 'xyz'},
            **{f'all {b} robust z': r['all'][b]['ratio_rob_z'] for b in BINS},
            **{f'crowded mid {a}': r['crowded(nn<2.5)'][BINS[1]]['ratio_' + a] for a in 'xyz'}}


def change(early, late):
    first, last = precision(early), precision(late)
    return {k: 100 * (last[k] / v - 1) for k, v in first.items()}


def summary():
    final, slopes32, plateau = {}, {}, {}
    failed = set()
    print('arm step iso_x/z (<1000 | 1000-2500 | >=2500)  all_z_robust (same bins)  crowded_mid_x/y/z  iso_slope_200-2000')
    for arm in ARMS:
        run = OUTPUT / arm
        log = run / 'log.jsonl'
        if log.is_file():
            with log.open() as stream:
                rows = (json.loads(line) for line in stream if line.endswith('\n'))
                bad = [r for r in rows if r.get('nonfinite', 0) > 0]
            if bad:
                print(f"WARNING {arm}: non-finite steps in {len(bad)} log window(s), first at step "
                      f"{bad[0]['step']}, last at {bad[-1]['step']}, peak fraction {max(r['nonfinite'] for r in bad):.2%}")
        if (run / 'failure.txt').is_file():
            failed.add(arm)
            print(arm, 'failed:', (run / 'failure.txt').read_text().strip())
            continue
        elog = run / 'eval.jsonl'
        slopes = {v['step']: v['iso']['all']['slope'] for v in map(json.loads, elog.read_text().splitlines())} if elog.exists() else {}
        if slopes:
            last = max(slopes)
            if not math.isfinite(slopes[last]):
                print(f'WARNING {arm}: non-finite held-out modulation slope at step {last}')
            print(f'  {arm} latest heldout5 step {last}, isolated slope {slopes[last]:.3f}')
        curve = {}
        for step in STEPS:
            path = run / f'crlb_{step}.json'
            if not path.exists():
                continue
            r, = json.loads(path.read_text()).values()
            if r['step'] != step or not all(math.isfinite(v) and v > 0 for v in precision(r).values()):
                print(f'WARNING {arm}: invalid precision results in {path}')
                continue
            if step not in slopes or not math.isfinite(slopes[step]):
                print(f'WARNING {arm}: missing or non-finite held-out modulation slope at step {step}')
                continue
            curve[step] = r
            mid = r['crowded(nn<2.5)'][BINS[1]]
            print(arm, step, ' | '.join('/'.join(f"{r['iso'][b]['ratio_'+a]:.3f}" for a in 'xz') for b in BINS),
                  '  ', ' '.join(f"{r['all'][b]['ratio_rob_z']:.3f}" for b in BINS),
                  '  ', '/'.join(f"{mid['ratio_'+a]:.3f}" for a in 'xyz'), f"  {slopes[step]:.3f}")
        for lo, hi in ((16000, 24000), (24000, 32000)):
            if lo in curve and hi in curve:
                delta = change(curve[lo], curve[hi])
                worst = max(delta, key=lambda k: abs(delta[k]))
                print(f'  {lo}-{hi} change: bright isolated z {delta["iso >2500 z"]:+.1f}%, '
                      f'crowded mid z {delta["crowded mid z"]:+.1f}%, largest movement {worst} {delta[worst]:+.1f}%')
                if hi == 32000:
                    plateau[arm] = abs(delta[worst]) <= 3
        if 32000 in curve:
            final[arm], slopes32[arm] = curve[32000], slopes[32000]
    if 'U2C' not in final or len(final) + len(failed) < len(ARMS):
        print(f'{len(final)}/{len(ARMS)} final CRLB evaluations available, {len(failed)} failed arms.')
        return
    scores = {arm: precision(r) for arm, r in final.items()}
    best = {k: min(row[k] for row in scores.values()) for k in scores['U2C']}
    eligible, deficits = [], {}
    print('32k comparison against the best arm in each precision cell (3% margin).')
    for arm, row in scores.items():
        gaps = {k: 100 * (v / best[k] - 1) for k, v in row.items()}
        worst = max(gaps, key=gaps.get)
        deficits[arm] = gaps[worst]
        # Preserve the reference intensity behavior on the two focal populations.
        eff = max(final[arm][g][b]['peff'] / final['U2C'][g][b]['peff']
                  for g, b in [('iso', BINS[2]), ('crowded(nn<2.5)', BINS[1])])
        slope_ok = abs(1 - slopes32[arm]) <= abs(1 - slopes32['U2C']) + 0.03
        if gaps[worst] <= 3 and eff <= 1.05 and slope_ok:
            eligible.append(arm)
        print(f'  {arm}: worst deficit {gaps[worst]:.2f}% ({worst}), max peff / U2C {eff:.3f}, '
              f'slope {slopes32[arm]:.3f}, last interval flat {plateau.get(arm, "unknown")}')
    if eligible:
        # Both mixture losses use the original U2C inference graph.
        costs = {}
        for arm in eligible:
            inference = 'U2C' if arm in ('U2C-MIXpix', 'U2C-MIXcand') else arm
            costs[arm] = json.loads((OUTPUT / 'validation' / f'profile_{inference}.json').read_text())
        smallest = min(eligible, key=lambda a: sum(costs[a]['params'].values()))
        fastest = min(eligible, key=lambda a: costs[a]['forward_ms'])
        print(f'At 32k the smallest matching arm is {smallest} ({sum(costs[smallest]["params"].values()):,} parameters). '
              f'The fastest is {fastest} ({costs[fastest]["forward_ms"]:.2f} ms on the laptop).')
    else:
        print('The 32k arms trade precision or intensity across bins. None meets all matching margins.')
        closest = min(deficits, key=deficits.get)
        print(f'{closest} has the smallest worst precision deficit ({deficits[closest]:.2f}%).')
    print('U2C last interval:', {True: 'within 3% on every precision cell.',
                                 False: 'still moving by more than 3%. The 32k ranking is budget-limited.',
                                 None: 'incomplete.'}[plateau.get('U2C')])
    print('Margins describe this hold and training seed.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('queue', 'summary'))
    args = ap.parse_args()
    (queue if args.action == 'queue' else summary)()
