"""ORIGINAL DECODE training path (unmodified ~/decode2 DecodeInstance.training_iterator -> train_val_impl.train / test_ds, auto-restart,
no warm-up unless --warmup), with the paper preset's instance (train_v3.build) in a scratch dir. Stops after --seconds."""
import sys, time, argparse, numpy as np, torch
from types import SimpleNamespace
sys.path.insert(0, '/home/jc/decode-fast/simcode_side')
ap = argparse.ArgumentParser(); ap.add_argument('--preset', default='m25v6'); ap.add_argument('--seconds', type=float, default=200)
ap.add_argument('--batch', type=int, default=64); ap.add_argument('--pseudo', type=int, default=4096); ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--out', default='/mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261/check_diag/orig_scratch')
a = ap.parse_args()
import train_dec_v6 as T6
TV = T6.paper_driver(fast=False)
import decode_paper as DP
D = DP.D; D.SPD = a.out; D.LUTPSF = f'{a.out}/lutpsf.txt'
mk = D.make_param
def make_param(*aa, **kw):
    p = mk(*aa, **kw); p.TestSet.test_size = 128; return p
D.make_param = make_param
torch.manual_seed(13); np.random.seed(13)
pa = SimpleNamespace(preset=a.preset, epochs=1000, pseudo=a.pseudo, batch=a.batch, lr=a.lr, name='dec_diag_orig', dens_block=32)
inst, _ = TV.build(pa); inst.setup_trainer()
inst.ds_train.sample(True)
print('scaling', inst.param.Scaling, 'steps/epoch', len(inst.dl_train), flush=True)
dev = torch.device(inst.param.Hardware.device)
def stats(tag):
    inst.model.eval(); outs = []
    with torch.no_grad():
        for x, y, w in inst.dl_test: outs.append(inst.model(x.to(dev)).float().cpu())
    o = torch.cat(outs); p = o[:, 0].flatten()
    print(f'== output stats {tag}: p median {p.median():.3g} p99 {torch.quantile(p[::7], .99):.3g} max {p.max():.3g} frac p>0.5 {(p>.5).float().mean():.4g} frac p>0.1 {(p>.1).float().mean():.4g}')
    for sel, nm in ((torch.ones_like(p, dtype=torch.bool), 'all px'), (p > 0.1, 'px p>0.1')):
        if not sel.any(): continue
        r = ' '.join(f'{nn}@+-1 {((o[:, c].flatten()[sel].abs() > .99).float().mean()):.3f}' for c, nn in ((2, 'x'), (3, 'y'), (4, 'z')))
        s = ' '.join(f'{nn}: lo {((o[:, c].flatten()[sel] < .0011).float().mean()):.3f} hi {((o[:, c].flatten()[sel] > 2.99).float().mean()):.3f}' for c, nn in ((5, 'sig_phot'), (6, 'sig_x'), (7, 'sig_y'), (8, 'sig_z')))
        print(f'   [{nm}] {r} | sigma clamps (0.001 / 3) {s}', flush=True)
stats('init')
t0 = time.time(); ep = 0
for tl in inst.training_iterator(save_checkpoints=False):
    v = float(inst.test_ds(inst.ds_test, epoch=ep, dataloader=inst.dl_test)[0])
    print(f'epoch {ep} ({(ep+1)*len(inst.dl_train)} steps) t {time.time()-t0:.0f}s train {tl:.5g} val {v:.6g} lr {inst.optimizer.param_groups[0]["lr"]:.2e}', flush=True)
    ep += 1
    if time.time() - t0 > a.seconds: break
stats('final')
