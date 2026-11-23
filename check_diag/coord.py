import sys, json
sys.path.insert(0, '/mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261'); sys.path.insert(0, '/home/jc/decode2')
from pathlib import Path
import numpy as np, torch
from examples.baselines import decode_replay as R
aj = Path(sys.argv[1])
L = R.Live(aj, 20261122, 16)
item = next(iter(L.packets(1, seed=20261122)))
print({k: (v.shape if hasattr(v, 'shape') else v) for k, v in item.items() if k in ('frames','bg','gt_x','gt_y','gt_z','gt_z_px','gt_phot','halo','z_unit','photon_unit','z_range_px')})
q = R.packet(item, 100.)
h = q.halo; S = q.size
fr = item['frames']; ids = item['gt_id']
gx, gy, gz, gp = item['gt_x'], item['gt_y'], item['gt_z'], item['gt_phot'][:, 1]
print('halo', h, 'size', S, 'gt x range', gx.min(), gx.max(), 'gt y range', gy.min(), gy.max(), 'gt_z (um) range', gz.min(), gz.max())
# packing
from decode import EmitterSet
from decode.neuralfitter.target_generator import ParameterListTarget
from decode.neuralfitter import scale_transform
gt = torch.from_numpy(q.targets).float()
em = EmitterSet(gt[:, 1:], gt[:, 0], torch.from_numpy(q.fov).long(), id=torch.from_numpy(q.ids), xy_unit='px')
b = len(q.frames); counts = torch.bincount(em.frame_ix, minlength=b)
pack = ParameterListTarget(int(counts.max()), (-1., S), (-1., S), ix_low=0, ix_high=b-1)
par, mask, bgt = pack.forward(em, torch.from_numpy(q.bg))
print('emitter xyz stored:', em.xyz[:3].tolist(), 'xy_unit', em.xy_unit)
print('packed par[0,0] (phot,x,y,z) frame0 first emit:', par[0, 0].tolist(), 'mask', mask[0, :4].tolist())
rows = []
fov = item['gt_fov']
sel = [i for i in np.flatnonzero(item['gt_label']) if gp[i] > 800][:8]
print('id fov | GT x,y (full 96) | packed x,y,(z nm),phot | bright pixel(full, col,row) in centre frame | expected output pixel (x-h,y-h) | brightest minus GT')
dxs, dys = [], []
for i in sel:
    f = int(fov[i]); x, y = gx[i], gy[i]
    ix, iy = int(round(x)), int(round(y))
    win = fr[f, 1, max(iy-3, 0):iy+4, max(ix-3, 0):ix+4]
    jy, jx = np.unravel_index(win.argmax(), win.shape); by, bx = jy+max(iy-3, 0), jx+max(ix-3, 0)
    k = int(np.flatnonzero(q.ids == ids[i])[0]) ; t = q.targets[k]
    print(i, f, f'| x {x:.2f} y {y:.2f} z {gz[i]*1000:.0f}nm phot {gp[i]:.0f} | packed x {t[1]:.2f} y {t[2]:.2f} z {t[3]:.0f} phot {t[0]:.0f} | bright (col {bx}, row {by}) | out px ({round(t[1])},{round(t[2])}) | d_col {bx-x:.2f} d_row {by-y:.2f}')
    dxs.append(bx-x); dys.append(by-y)
print('mean bright-GT col', np.mean(dxs), 'row', np.mean(dys), '| mean(packed x - GT x)', np.mean([q.targets[np.flatnonzero(q.ids == ids[i])[0]][1]-gx[i] for i in sel]))
# global: correlation of GT density map with frame, to test x/y swap & shifts
def peak_offset(xs, ys):
    img = fr[:, 1].mean(0) if False else None
best = {}
cen = np.zeros_like(fr[:, 1]); 
for i in np.flatnonzero(gp > 500):
    f = int(fov[i]); ix, iy = int(round(gx[i])), int(round(gy[i]))
    if 0 <= ix < fr.shape[-1] and 0 <= iy < fr.shape[-2]: cen[f, iy, ix] += gp[i]
import itertools
for name, tr in (('as is (x=col,y=row)', lambda a: a), ('x/y swapped', lambda a: a.transpose(0, 2, 1))):
    c = tr(cen); out = []
    for dy, dx in itertools.product(range(-3, 4), repeat=2):
        out.append((float((np.roll(c, (dy, dx), (1, 2)) * fr[:, 1]).sum()), dy, dx))
    print(name, 'best correlation shift (dy,dx):', max(out)[1:], 'score', max(out)[0], 'score at (0,0):', [o for o in out if o[1:] == (0, 0)][0][0])
sc = json.loads(aj.read_text())['config']
print('z range config zr(um)', sc['sim']['zr'], 'phot cfg', sc['sim']['phot'], 'packed z nm range', q.targets[:, 3].min(), q.targets[:, 3].max(), 'z_max autoset ~900 nm; phot max labelled', q.targets[:, 0].max(), 'min', q.targets[:,0].min())
