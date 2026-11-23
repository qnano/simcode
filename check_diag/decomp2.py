import sys, json
sys.path.insert(0, '/mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261'); sys.path.insert(0, '/home/jc/decode-fast/simcode_side'); sys.path.insert(0, '/home/jc/decode2')
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from torch import distributions
from examples.baselines import decode_replay as R
aj = Path(sys.argv[1]); seed = 20261122
kind = R.SimLive if 'config' not in json.loads(aj.read_text()) else R.Live
tr, va = kind(aj, seed, 16), kind(aj, seed+7, 16)
T = R.DecodeTrainer(Path.home()/'decode2/decode/utils/reference_files/reference.yaml', tr, va, 'cuda', dict(lr=6e-4))
import train_dec_v6 as T6
TV = T6.paper_driver(fast=False); import decode_paper as DP; D = DP.D
D.SPD = '/tmp/diag_spd'; D.LUTPSF = '/tmp/diag_spd/lutpsf.txt'
mk = D.make_param
D.make_param = lambda *a, **k: (lambda p: (setattr(p.TestSet, 'test_size', 64), p)[1])(mk(*a, **k))
torch.manual_seed(13); np.random.seed(13)
dec, _ = TV.build(SimpleNamespace(preset='m25v6', epochs=1000, pseudo=2048, batch=16, lr=6e-4, name='dec_diag_dc', dens_block=32)); dec.setup_trainer()
def terms(out, tar):
    L = T.loss
    p, mu, sig, bg = L._format_model_output(out); N = tar[1].float()
    pm = p.sum(-1).sum(-1); pv = (p - p**2).sum(-1).sum(-1)
    pterm = -(distributions.Normal(pm, torch.sqrt(pv)).log_prob(N.sum(-1)) * N.sum(-1))
    tot = L(out, tar, None)
    return dict(total_gmm=float(tot[:, 0].mean()), p_term=float(pterm.mean()), xyz_term=float((tot[:, 0]-2*pterm).mean()) , bg=float(tot[:, 1].mean()),
                N=float(N.sum(-1).mean()), p_sum=float(pm.mean()))
T.net.eval()
with torch.no_grad():
    q = T.valid[0]
    from decode import EmitterSet
    from decode.neuralfitter.em_filter import PhotonFilter
    from decode.neuralfitter.target_generator import ParameterListTarget
    gt = torch.from_numpy(q.targets).float()
    em = PhotonFilter(T.threshold).forward(EmitterSet(gt[:, 1:], gt[:, 0], torch.from_numpy(q.fov).long(), id=torch.from_numpy(q.ids), xy_unit='px'))
    counts = torch.bincount(em.frame_ix, minlength=len(q.frames))
    tg = [t.cuda() for t in T.target_scale.forward(*ParameterListTarget(int(counts.max()), (-1., q.size), (-1., q.size), ix_low=0, ix_high=len(q.frames)-1).forward(em, torch.from_numpy(q.bg)))]
    x = T.frame_scale.forward(torch.from_numpy(q.frames).float().cuda()); s = slice(q.halo, q.halo+q.size)
    out = T.net(x.unsqueeze(2))
    print('replay (halo crop)', terms(out[..., s, s], tg))
    print('replay (full 96 px, crop only for p-sum): p over halo area mean', float(out[:, 0].mean()), 'p in square', float(out[..., s, s][:, 0].mean()))
    # DECODE batch through the same net
    b = next(iter(dec.dl_test)); xb, yb, _ = b
    ob = T.net(xb.cuda()); print('DECODE batch', terms(ob, [t.cuda() for t in yb]), 'input mean/max', float(xb.mean()), float(xb.max()))
    print('replay input mean/max/min', float(x.mean()), float(x.max()), float(x.min()))
    # error stats at init: replay target x vs output mu
    p, mu, sig, bgo = T.loss._format_model_output(out[..., s, s])
    print('replay: sigma_xyz mean', sig.mean((0, 2, 3)).tolist(), '| decode:', T.loss._format_model_output(ob)[2].mean((0, 2, 3)).tolist())
