"""Per-step time split of the live replay (SimLive m1809, T=18): scene simulation, packet conversion, DECODE update (targets + net
fwd/bwd + opt), net fwd+bwd alone. Wall time with cuda sync (GPU shared!) and the summed CUDA kernel time from torch.profiler
(= GPU busy time of the step, independent of how long the process waited for the other process on the same GPU)."""
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path.home()/'decode2'))
import torch
from torch.profiler import profile, ProfilerActivity
from examples.baselines import decode_replay as R
aj, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 50
scaling = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
S = R.SimLive(aj, 20261122); V = R.SimLive(aj, 20261129)
T = R.DecodeTrainer(Path.home()/'decode2/decode/utils/reference_files/reference.yaml', S, V, 'cuda', dict(lr=6e-4, patience=20, cooldown=10, scaling=scaling))
sync = torch.cuda.synchronize
def kern(prof): return sum(e.device_time_total for e in prof.key_averages() if e.device_type.name == 'CUDA' and not e.key.startswith('Memcpy')) / 1e6 if False else sum(e.self_device_time_total for e in prof.key_averages()) / 1e6
def phase(name, fn):
    sync(); t = time.time(); c = time.process_time()
    import os, contextlib
    ctx = contextlib.nullcontext() if os.environ.get('NOPROF') else profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU])
    with ctx as prof:
        for _ in range(n): fn()
        sync()
    w, cpu = (time.time()-t)/n, (time.process_time()-c)/n
    gpu = kern(prof)/n if prof is not None else float('nan')
    print(f'{name:28s} wall {w*1e3:7.1f} ms/step  process-cpu {cpu*1e3:7.1f} ms  cuda-kernel-busy {gpu*1e3:7.1f} ms (profiler on, overhead included)', flush=True)
    return w, gpu
# warm-up
for _ in range(3): T.update(0, R.packet(next(iter(S.packets(1))), T.threshold))
it = S.packets(n+10, seed=5)
raw = []
def sim(): raw.append(next(it))
print('batch', S.batch, 'scene frames', raw and 0)
ws, gs = phase('scene simulation (SimLive)', sim)
it2 = iter(raw)
pk = []
wp, gp = phase('packet conversion', lambda: pk.append(R.packet(raw[len(pk)], T.threshold)))
q = pk[0]; k = [0]
wu, gu = phase('DECODE update (tgt+fwd+bwd)', lambda: T.update(10 + k[0], pk[k[0] % len(pk)]) or k.__setitem__(0, k[0]+1))
x = T.frame_scale.forward(torch.from_numpy(q.frames).float().cuda()).unsqueeze(2)
def fb():
    T.net.train(); T.opt.zero_grad(set_to_none=True); T.net(x).float().mean().backward()
wf, gf = phase('net fwd+bwd only', fb)
print(f'SUM wall (sim+pkt+update): {(ws+wp+wu)*1e3:.1f} ms/step = {1/(ws+wp+wu):.2f} steps/s (shared GPU)')
print(f'SUM cuda kernel busy: {(gs+gp+gu)*1e3:.1f} ms/step')
