"""Replay (decode_replay.DecodeTrainer, paper config) with optional swap of the data source to DECODE's own simulated frames + targets
(paper preset, as paper_ctrl.py). Logs val loss per N steps, pre-clip per-head grad norms for the first 50 steps, end stats.
usage: swap.py --mode replay|swap ARGS_JSON --seconds 200 [--batch 16] [--preset m25v6]"""
import sys, os, json, time, argparse
from pathlib import Path
from types import SimpleNamespace
CLONE = '/mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261'
sys.path.insert(0, CLONE); sys.path.insert(0, '/home/jc/decode-fast/simcode_side'); sys.path.insert(0, str(Path.home()/'decode2'))
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument('args_json', type=Path); ap.add_argument('--mode', default='replay'); ap.add_argument('--seconds', type=float, default=200)
ap.add_argument('--batch', type=int, default=16); ap.add_argument('--log-every', type=int, default=25); ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--preset', default='m25v6'); ap.add_argument('--pseudo', type=int, default=8192); ap.add_argument('--seed', type=int, default=20261122)
ap.add_argument('--scaling', type=json.loads); ap.add_argument('--out', default=CLONE + '/check_diag/swap_scratch')
ap.add_argument('--nominal-bg', action='store_true'); ap.add_argument('--crop', action='store_true'); ap.add_argument('--bg', type=json.loads); ap.add_argument('--size', type=int); ap.add_argument('--halo', type=int); ap.add_argument('--init-custom', type=int, default=1); ap.add_argument('--gradlog', type=int, default=50)
a = ap.parse_args()
from examples.baselines import decode_replay as R
_pk = R.packet
def packet_c(path, threshold):
    q = _pk(path, threshold)
    if a.crop and q.halo:
        h = q.halo; q.frames = np.ascontiguousarray(q.frames[..., h:-h, h:-h]); q.halo = 0
    return q
R.packet = packet_c
kind = R.SimLive if 'config' not in json.loads(a.args_json.read_text()) else R.Live
kw = dict(size=a.size, halo=a.halo, **({'bg': a.bg} if a.bg else {}))
tr_s, va_s = kind(a.args_json, a.seed, a.batch, **kw), kind(a.args_json, a.seed + 7, a.batch, **kw)
ov = dict(lr=a.lr, patience=20, cooldown=10, scaling=a.scaling, init_custom=bool(a.init_custom))
ref = Path.home()/'decode2/decode/utils/reference_files/reference.yaml'
dec = None
if a.mode == 'swap':
    import train_dec_v6 as T6
    TV = T6.paper_driver(fast=False)
    import decode_paper as DP
    D = DP.D; D.SPD = a.out; D.LUTPSF = f'{a.out}/lutpsf.txt'
    mk = D.make_param
    def make_param(*aa, **kw):
        p = mk(*aa, **kw); p.TestSet.test_size = 128; return p
    D.make_param = make_param
    a.epochs = 1000; a.dens_block = 32; a.name = 'dec_diag_swap'; a.batch_ = a.batch
    pa = SimpleNamespace(preset=a.preset, epochs=1000, pseudo=a.pseudo, batch=a.batch, lr=a.lr, name='dec_diag_swap', dens_block=32)
    torch.manual_seed(13); np.random.seed(13)
    dec, _ = TV.build(pa); dec.setup_trainer(); dec.ds_train.sample(True)
    sc = dec.param.Scaling
    ov['scaling'] = dict(input_scale=sc.input_scale, input_offset=sc.input_offset, bg_max=sc.bg_max, phot_max=sc.phot_max, z_max=sc.z_max)
T = R.DecodeTrainer(ref, tr_s, va_s, 'cuda', ov)
if a.mode == 'swap':
    sc = T.params.Scaling
    print('replay scaling', dict(input_scale=sc.input_scale, input_offset=sc.input_offset, bg_max=sc.bg_max, phot_max=sc.phot_max, z_max=sc.z_max), flush=True)
    dev = torch.device('cuda')
    def to_q(b):
        x, y, w = b
        return SimpleNamespace(x=x.to(dev), y=[t.to(dev) for t in y], frames=np.zeros(len(x)))
    T.valid = [to_q(b) for b in dec.dl_test]
    T.emitter_avg = 32.
    def objective(q):
        return T.loss(T.net(q.x), q.y, None).mean()
    T.objective = objective
    def draws():
        while True:
            for b in dec.dl_train: yield to_q(b)
            dec.ds_train.sample(True)
    stream = draws()
else:
    stream = (R.packet(it, T.threshold) for it in tr_s.packets(10**9, seed=a.seed))
net = T.net
heads = [net.output_layer.mt_heads[i] for i in range(4)]
names = ['p', 'phot_xyz', 'sig', 'bg']
hid = {id(p) for h in heads for p in h.parameters()}
gl = []
orig_clip = torch.nn.utils.clip_grad_norm_
def clip(params, max_norm, *aa, **kw):
    if len(gl) < a.gradlog:
        gn = lambda ps: float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None) or torch.tensor(0.)))
        row = {n: gn(h.parameters()) for n, h in zip(names, heads)}
        row['trunk'] = gn([p for p in net.parameters() if id(p) not in hid]); row['total'] = gn(list(net.parameters()))
        gl.append(row)
    return orig_clip(params, max_norm, *aa, **kw)
torch.nn.utils.clip_grad_norm_ = clip
def valloss():
    net.eval()
    with torch.no_grad():
        return sum(float(T.objective(v))*len(v.frames) for v in T.valid) / sum(len(v.frames) for v in T.valid)
def stats(tag):
    net.eval(); outs = []
    with torch.no_grad():
        for v in T.valid:
            if a.mode == 'swap': outs.append(net(v.x).float().cpu())
            else:
                x = T.frame_scale.forward(torch.from_numpy(v.frames).float().cuda())
                outs.append(net(x.unsqueeze(2))[..., v.halo:v.halo+v.size, v.halo:v.halo+v.size].float().cpu())
    o = torch.cat(outs); p = o[:, 0].flatten()
    print(f'== output stats {tag}: {p.numel()} px; p median {p.median():.3g} p99 {torch.quantile(p[::7], .99):.3g} max {p.max():.3g} frac p>0.5 {(p>.5).float().mean():.4g} frac p>0.1 {(p>.1).float().mean():.4g}')
    for sel, nm in ((torch.ones_like(p, dtype=torch.bool), 'all px'), (p > 0.1, 'px p>0.1')):
        if not sel.any(): continue
        r = ' '.join(f'{nn}@+-1 {((o[:, c].flatten()[sel].abs() > .99).float().mean()):.3f}' for c, nn in ((2, 'x'), (3, 'y'), (4, 'z')))
        s = ' '.join(f'{nn}: lo {((o[:, c].flatten()[sel] < .0011).float().mean()):.3f} hi {((o[:, c].flatten()[sel] > 2.99).float().mean()):.3f}' for c, nn in ((5, 'sig_phot'), (6, 'sig_x'), (7, 'sig_y'), (8, 'sig_z')))
        print(f'   [{nm}] {r} | sigma clamps (0.001 / 3) {s}', flush=True)
print('scaling', vars(T.params.Scaling) if not hasattr(T.params.Scaling, 'to_dict') else T.params.Scaling.to_dict(), 'batch', a.batch, flush=True)
stats('init'); print('val0', valloss(), flush=True)
t0 = time.time(); last = (t0, 0)
for k, item in enumerate(stream):
    q = item if a.mode == 'swap' else item
    T.update(k, q)
    n = k + 1
    if n % a.log_every == 0:
        now = time.time(); v = valloss()
        print(f'step {n} t {now-t0:.0f}s val {v:.6g} lr {T.opt.param_groups[0]["lr"]:.2e} {(n-last[1])/(now-last[0]):.2f} steps/s (incl eval) restarts {T.restarts}', flush=True); last = (time.time(), n)
    if time.time() - t0 > a.seconds: break
print(f'== {n} steps in {time.time()-t0:.0f}s = {n/(time.time()-t0):.2f} steps/s; final val {valloss():.6g}')
print('== grad norms first %d steps (pre-clip) mean:' % len(gl), {kk: round(float(np.mean([r[kk] for r in gl])), 4) for kk in gl[0]}, 'clipped fraction', np.mean([r['total'] > .03 for r in gl]))
json.dump(gl, open(f'{a.out}_{a.mode}_gradlog.json', 'w'))
stats('final')
