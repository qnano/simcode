"""Positive control: the paper DECODE trainer (train_v3.build: DecodeInstance + dec_common.LutDecodeInstance, train_dec_v6 paper presets,
512-step warm-up) run for N seconds with per-step logging, a time-limited loop instead of 1 epoch = 511 steps. Same loss / clip / optimizer as
train_val_impl.train. Outputs to a scratch SPD. usage (env: ~/decode-fast/simcode_side/env.sh <gpu> + PYTHONPATH decode2):
  python paper_ctrl.py --preset m25v6 --seconds 230 --batch 64 --pseudo 8192 --log-every 25 [--accum 1]"""
import os, sys, time, json, argparse
from pathlib import Path
sys.path.insert(0, '/home/jc/decode-fast/simcode_side')
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument('--preset', default='m25v6'); ap.add_argument('--name', default='dec_diag_ctrl')
ap.add_argument('--seconds', type=float, default=230); ap.add_argument('--batch', type=int, default=64); ap.add_argument('--pseudo', type=int, default=8192)
ap.add_argument('--lr', type=float, default=6e-4); ap.add_argument('--warmup', type=int, default=512); ap.add_argument('--seed', type=int, default=13)
ap.add_argument('--log-every', type=int, default=25); ap.add_argument('--out', default='/mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261/check_diag/ctrl_scratch')
ap.add_argument('--test-size', type=int, default=128); ap.add_argument('--gradlog', type=int, default=50)
ap.add_argument('--no-init-custom', action='store_true')
a = ap.parse_args()
import train_dec_v6 as T6
TV = T6.paper_driver(fast=False)
import decode_paper as DP
D = DP.D
D.SPD = a.out; D.LUTPSF = f'{a.out}/lutpsf.txt'
mk = D.make_param
def make_param(*args, **kw):
    p = mk(*args, **kw); p.TestSet.test_size = a.test_size
    if a.no_init_custom: p.HyperParameter.arch_param.init_custom = False
    return p
D.make_param = make_param
from simcode.util.proctitle import auto
torch.manual_seed(a.seed); np.random.seed(a.seed)
a.epochs = 1000; a.dens_block = 32
inst, desc = TV.build(a)
inst.setup_trainer(); inst.ds_train.sample(True)
print('scaling', inst.param.Scaling.to_dict() if hasattr(inst.param.Scaling, 'to_dict') else inst.param.Scaling, 'batch', a.batch,
      'params', sum(p.numel() for p in inst.model.parameters()), flush=True)
model, opt, loss, dev = inst.model, inst.optimizer, inst.loss, torch.device(inst.param.Hardware.device)
clip = inst.param.HyperParameter.grad_mod
print('grad_mod', clip, 'moeller', inst.param.HyperParameter.moeller_gradient_rescale, 'opt', opt.__class__.__name__, flush=True)
step0 = opt.step; n = [0]
def step(*aa, **kw):
    if n[0] < a.warmup:
        for g in opt.param_groups: g['lr'] = a.lr * (0.01 + 0.99 * n[0] / a.warmup)
    elif n[0] == a.warmup:
        for g in opt.param_groups: g['lr'] = a.lr
    n[0] += 1
    return step0(*aa, **kw)
opt.step = step
def val():
    model.eval(); ls = []
    with torch.no_grad():
        for x, y, w in inst.dl_test:
            x, y, w = TV.decode.neuralfitter.train_val_impl.ship_device([x, y, w], dev)
            ls.append(loss(model(x), y, w).detach().cpu())
    return float(torch.cat(ls).mean())     # DECODE: mean of the (N,2) per-frame loss = what test_ds reports
def stats(tag):
    model.eval(); outs = []
    with torch.no_grad():
        for x, y, w in inst.dl_test:
            outs.append(model(x.to(dev)).float().cpu())
    o = torch.cat(outs); p = o[:, 0].flatten()
    print(f'== output stats {tag}: {p.numel()} px; p median {p.median():.3g} p99 {torch.quantile(p[::7], .99):.3g} max {p.max():.3g} frac p>0.5 {(p>.5).float().mean():.4g} frac p>0.1 {(p>.1).float().mean():.4g}')
    for sel, nm in ((torch.ones_like(p, dtype=torch.bool), 'all px'), (p > 0.1, 'px p>0.1')):
        if not sel.any(): continue
        r = ' '.join(f'{nn}@+-1 {((o[:, c].flatten()[sel].abs() > .99).float().mean()):.3f}' for c, nn in ((2, 'x'), (3, 'y'), (4, 'z')))
        s = ' '.join(f'{nn}: lo {((o[:, c].flatten()[sel] < .0011).float().mean()):.3f} hi {((o[:, c].flatten()[sel] > 2.99).float().mean()):.3f}' for c, nn in ((5, 'sig_phot'), (6, 'sig_x'), (7, 'sig_y'), (8, 'sig_z')))
        print(f'   [{nm}] {r} | sigma clamps (0.001 / 3) {s}', flush=True)
stats('init'); print('val0', val(), flush=True)
heads = {'p': model.output_layer.mt_heads[0], 'phot_xyz': model.output_layer.mt_heads[1], 'sig': model.output_layer.mt_heads[2], 'bg': model.output_layer.mt_heads[3]}
hp = {id(p) for h in heads.values() for p in h.parameters()}
def gn(ps): return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None) or torch.tensor(0.)))
t0 = time.time(); k = 0; last = (t0, 0); nclip = 0; gl = []; done = False
while not done:
    model.train()
    for x, y, w in inst.dl_train:
        x, y, w = TV.decode.neuralfitter.train_val_impl.ship_device([x, y, w], dev)
        lv = loss(model(x), y, w)
        opt.zero_grad(); lm = lv.mean(); lm.backward()
        if k < a.gradlog:
            row = {nm: gn(h.parameters()) for nm, h in heads.items()}
            row['trunk'] = gn([p for p in model.parameters() if id(p) not in hp]); row['total'] = gn(list(model.parameters()))
            row['clipped'] = row['total'] > .03; nclip += row['clipped']; row['step'] = k; row['loss'] = float(lm); gl.append(row)
        if clip: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.03, norm_type=2)
        opt.step(); k += 1
        if k % a.log_every == 0:
            now = time.time(); v = val(); model.train()
            print(f'step {k} t {now-t0:.0f}s train {float(lm):.4g} val {v:.6g} lr {opt.param_groups[0]["lr"]:.2e} {(k-last[1])/(now-last[0]):.2f} steps/s (incl eval)', flush=True)
            last = (time.time(), k)
        if time.time() - t0 > a.seconds: done = True; break
    if not done: inst.ds_train.sample(True)
print(f'== {k} steps in {time.time()-t0:.0f}s = {k/(time.time()-t0):.2f} steps/s; final val {val():.6g}')
print('== grad norms first %d steps (pre-clip), mean over steps:' % a.gradlog, {kk: round(float(np.mean([r[kk] for r in gl])), 4) for kk in ('p', 'phot_xyz', 'sig', 'bg', 'trunk', 'total')}, 'clipped fraction', nclip / max(len(gl), 1))
json.dump(gl, open(f'{a.out}/gradlog.json', 'w'))
stats('final')
