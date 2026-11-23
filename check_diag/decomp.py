import sys, json
sys.path.insert(0, '/mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261'); sys.path.insert(0, '/home/jc/decode2')
from pathlib import Path
import numpy as np, torch
from examples.baselines import decode_replay as R
aj = Path(sys.argv[1]); seed = 20261122
kind = R.SimLive if 'config' not in json.loads(aj.read_text()) else R.Live
tr, va = kind(aj, seed, 16), kind(aj, seed+7, 16)
T = R.DecodeTrainer(Path.home()/'decode2/decode/utils/reference_files/reference.yaml', tr, va, 'cuda', dict(lr=6e-4))
q = T.valid[0]
print('scaling', T.params.Scaling.to_dict() if hasattr(T.params.Scaling,'to_dict') else T.params.Scaling)
print('frames', q.frames.shape, 'emitters/frame', len(q.ids)/len(q.frames), 'size', q.size, 'halo', q.halo)
import torch
from decode import EmitterSet
from decode.neuralfitter.target_generator import ParameterListTarget
fov = torch.from_numpy(q.fov).long(); gt = torch.from_numpy(q.targets).float()
em = EmitterSet(gt[:, 1:], gt[:, 0], fov, id=torch.from_numpy(q.ids), xy_unit='px')
from decode.neuralfitter.em_filter import PhotonFilter
em = PhotonFilter(T.threshold).forward(em)
b = len(q.frames); counts = torch.bincount(em.frame_ix, minlength=b)
pack = ParameterListTarget(int(counts.max()), (-1., q.size), (-1., q.size), ix_low=0, ix_high=b-1)
raw = pack.forward(em, torch.from_numpy(q.bg))
tg = T.target_scale.forward(*raw)
print('raw tar (phot,x,y,z) per-col mean/min/max over mask:')
m = raw[1].bool()
for i, n in enumerate('phot x y z'.split()): v = raw[0][..., i][m]; print(' ', n, float(v.mean()), float(v.min()), float(v.max()))
print('scaled tar:')
m = tg[1].bool()
for i, n in enumerate('phot x y z'.split()): v = tg[0][..., i][m]; print(' ', n, float(v.mean()), float(v.min()), float(v.max()))
print('bg raw', float(raw[2].mean()), float(raw[2].min()), float(raw[2].max()), 'scaled', float(tg[2].mean()), float(tg[2].max()))
x = T.frame_scale.forward(torch.from_numpy(q.frames).float().cuda()); print('scaled input mean/min/max', float(x.mean()), float(x.min()), float(x.max()))
s = slice(q.halo, q.halo+q.size)
T.net.train()
out = T.net(x.unsqueeze(2))[..., s, s]
L = T.loss(out, [v.cuda() for v in tg], None)
print('loss per frame cols (gmm, bg) mean', L.mean(0).tolist())
print('out p mean', float(out[:,0].mean()), 'p sum per frame', float(out[:,0].sum((-1,-2)).mean()), 'targets per frame', float(counts.float().mean()))
