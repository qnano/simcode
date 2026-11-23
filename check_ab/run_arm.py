"""Wall-clock limited DECODE live-replay arm: paper config (decode_replay.DecodeTrainer), N seconds of training, then output stats.
usage: run_arm.py ARGS_JSON OUTDIR --seconds 230 --log-every 250 [--batch 16] [--scaling JSON] [--lr 6e-4]"""
import sys, json, time, argparse, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path.home()/'decode2'))
import torch
from examples.baselines import decode_replay as R
ap = argparse.ArgumentParser()
ap.add_argument('args_json', type=Path); ap.add_argument('out', type=Path)
ap.add_argument('--seconds', type=float, default=230); ap.add_argument('--log-every', type=int, default=250)
ap.add_argument('--batch', type=int); ap.add_argument('--scaling', type=json.loads); ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--accum', type=int, default=1, help='micro-batches per update (gradient accumulation: batch 64 does not fit the shared GPU)')
ap.add_argument('--seed', type=int, default=20261122)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
kind = R.SimLive if 'config' not in json.loads(a.args_json.read_text()) else R.Live
tr_s, va_s = kind(a.args_json, a.seed, a.batch), kind(a.args_json, a.seed + 7, a.batch)
T = R.DecodeTrainer(Path.home()/'decode2/decode/utils/reference_files/reference.yaml', tr_s, va_s, 'cuda',
                    dict(lr=a.lr, patience=20, cooldown=10, scaling=a.scaling))
T.log_every = a.log_every
if a.accum > 1:
    # batch B update = a.accum micro-batches of B/accum frames of ONE packet, each loss/accum backpropagated at once (same gradient as
    # the full batch; the scene packet itself is the batch-B packet). The objective returns a gradient-free value carrying 0*params so
    # that update()'s own backward() adds nothing. Validation (no_grad / eval) uses the plain objective on the full packet.
    from types import SimpleNamespace
    obj0 = T.objective
    def split(q, lo, hi):
        m = (q.fov >= lo) & (q.fov < hi)
        ids, t = q.ids[m], q.targets[m]
        return SimpleNamespace(frames=q.frames[lo:hi], bg=q.bg[lo:hi], ids=ids, fov=q.fov[m]-lo, targets=t, labels=ids[t[:, 0] >= T.threshold],
                               photons=t[:, 0][t[:, 0] >= T.threshold], halo=q.halo, size=q.size)
    def objective(q):
        if not torch.is_grad_enabled() or not T.net.training:
            return obj0(q)
        b = len(q.frames) // a.accum; tot = 0.
        for i in range(a.accum):
            l = obj0(split(q, i*b, (i+1)*b)) / a.accum
            if not torch.isfinite(l): return l
            l.backward(); tot += float(l.detach())
        return torch.tensor(tot, device='cuda') + 0.*sum(p.sum() for p in T.net.parameters())
    T.objective = objective
print('scaling', json.dumps(T.params.Scaling.to_dict() if hasattr(T.params.Scaling, 'to_dict') else vars(T.params.Scaling), default=float),
      'batch', tr_s.batch, 'epoch_batches', R.epoch_batches(T.hp, tr_s.batch), 'emitter_avg', T.emitter_avg, flush=True)
names = ['p', 'phot', 'x', 'y', 'z', 'sig_phot', 'sig_x', 'sig_y', 'sig_z', 'bg']
def stats(tag):
    T.net.eval(); out = []
    with torch.no_grad():
        for v in T.valid:
            x = T.frame_scale.forward(torch.from_numpy(v.frames).float().cuda())
            out.append(T.net(x.unsqueeze(2))[..., v.halo:v.halo+v.size, v.halo:v.halo+v.size].float().cpu())
    o = torch.cat(out); p = o[:, 0].flatten()
    print(f'== output stats {tag}: {p.numel()} px; p median {p.median():.3g} p99 {torch.quantile(p[::7], .99):.3g} max {p.max():.3g} '
          f'frac p>0.5 {(p > .5).float().mean():.4g} frac p>0.1 {(p > .1).float().mean():.4g}')
    for sel, nm in ((torch.ones_like(p, dtype=torch.bool), 'all px'), (p > 0.1, 'px p>0.1')):
        if not sel.any(): continue
        r = ' '.join(f'{n}@+-1 {((o[:, c].flatten()[sel].abs() > .99).float().mean()):.3f}' for c, n in ((2, 'x'), (3, 'y'), (4, 'z')))
        s = ' '.join(f'{n}: lo {((o[:, c].flatten()[sel] < .0011).float().mean()):.3f} hi {((o[:, c].flatten()[sel] > 2.99).float().mean()):.3f}'
                     for c, n in ((5, 'sig_phot'), (6, 'sig_x'), (7, 'sig_y'), (8, 'sig_z')))
        print(f'   [{nm}] {r} | sigma clamps (0.001 / 3) {s}')
stats('init')
t0 = time.time(); n = 0; last = (t0, 0)
for step, item in enumerate(tr_s.packets(10**9, seed=a.seed)):
    q = R.packet(item, T.threshold); T.update(step, q); n = step + 1
    if n % a.log_every == 0:
        now = time.time(); print(f'   step {n} t {now-t0:.0f}s  {(n-last[1])/(now-last[0]):.2f} steps/s (incl. eval)', flush=True); last = (now, n)
    if time.time() - t0 > a.seconds: break
dt = time.time() - t0
print(f'== {n} steps in {dt:.0f}s = {n/dt:.2f} steps/s overall, restarts {T.restarts}', flush=True)
T.net.eval()
with torch.no_grad():
    sc = sum(float(T.objective(v))*len(v.frames) for v in T.valid) / sum(len(v.frames) for v in T.valid)
print(f'== final val loss (per frame) {sc:.6g}', flush=True)
stats('final')
torch.save(T.net.state_dict(), a.out/'net.pt')
