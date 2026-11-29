"""Bitwise checks on small chunks; no checkpoints or Triton needed (2026-11-21)."""
import pytest
import io
import os
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simcode.processing import inference_fast as IF
from simcode.emitter.model import EmitterNet
from simcode.detector.select import select_subpixel
from simcode.psf import ArrayMovie
from simcode.solve import z_conditioning as ZC


def same(a, b):
    if torch.is_tensor(a): a = a.detach().cpu().numpy()
    if torch.is_tensor(b): b = b.detach().cpu().numpy()
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


class Peaks(torch.nn.Module):
    """Distinct scores, with a crop-edge pair close enough to share a neighbour patch."""
    illum = True

    def forward(self, x, il):
        logits = torch.full_like(x[:, 0], -20)
        for j, (y, col) in enumerate(((5, 2), (5, 6), (13, 14), (19, 19), (12, 23))):
            logits[:, y, col] = 1.0 + j + x[:, 0, y, col] / 500
        dxy = torch.zeros_like(x[:, :2]) + 0.125
        return dict(logit=logits, dxy=dxy)


def front():
    torch.manual_seed(325)
    net = EmitterNet(ch=16, nblk=1, illum=True).cuda().eval()
    with torch.no_grad():
        for layer in (net.out, net.wmap[-1], net.dmap[-1], net.cin_il):
            layer.weight.normal_(0, 0.02)
    return IF.QueuedFront(Peaks(), {'h': net}, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@torch.no_grad()
def test_queue_bits():
    """Fixed batches spanning detector pieces, compared with the stacked windows and original FIFO order."""
    qf = front()
    frames = torch.rand(48, 24, 24, device='cuda') * 120
    starts = [0, 3, 9, 10, 15, 21, 27, 32, 39]
    pw = torch.rand(len(starts), 6, 5, device='cuda')
    from simcode.pattern.illumination import illum_maps
    x = torch.stack([frames[s:s+6] for s in starts])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        d = qf.detector(x, illum_maps(pw, 24, 24))
    c = select_subpixel(d['logit'], d['dxy'], 10, p_min=0.2)
    nb = IF.nbr_map_padded(d['logit'], c['b'], c['iy'], c['ix'], c['x'], c['y'], c['logit'])
    ix = torch.nonzero(torch.sigmoid(c['logit']) >= IF.CAND_PMIN)[:, 0]
    src = [c[k][ix] for k in ('b', 'iy', 'ix', 'x', 'y', 'logit')]
    got = qf.run(frames, starts, 10, pw, det_batch=4, emitter_batch=7)
    for k, v in zip(('w', 'iy', 'ix', 'x', 'y', 'lg'), src): same(got[k], v)
    pad = (10, 10, 10, 10)
    for pos in range(0, len(ix), 7):
        i = torch.arange(pos, pos+7, device='cuda').clamp_max(len(ix)-1)
        cur = [v[i] for v in src]
        off, pt, nbp, ilp, _ = IF._batch_inputs(F.pad(frames, pad)[:, None], F.pad(nb, pad),
                                                torch.tensor(starts, device='cuda'), *cur, pw)
        o = qf._head_call('h', pt, off, nbp, ilp)
        o['x'], o['y'] = cur[3] + o['dxy'][:, 0], cur[4] + o['dxy'][:, 1]
        for k, v in got['emitters']['h'].items():
            same(v[pos:pos+7], o[k][:min(7, len(ix)-pos)])

    # Sparse early windows underestimate the chunk capacity; earlier head gathers can still be using the old buffers.
    frames[:, 0, 0] = torch.arange(len(frames), device='cuda')
    def sparse(x, il):
        d = qf.detector(x, il)
        d['logit'][:, :, 6:] = torch.where(x[:, :1, :1, 0] < 16, -20., d['logit'][:, :, 6:])
        return d
    qf.det_fn = sparse
    args = dict(PWall=pw, det_batch=2, emitter_batch=3)
    full = qf.run(frames, starts, 10, **args)
    packed = qf.run(frames, starts, 10, possible=lambda w, x, y: x >= 5, **args)
    valid = packed['possible']
    for k in ('w', 'iy', 'ix', 'x', 'y', 'lg'): same(full[k], packed[k])
    for k, v in full['emitters']['h'].items(): same(v[valid], packed['emitters']['h'][k][valid])


def test_bounds():
    """Half-open crop, extreme shifts, first/last/single window, and rounded absolute frames."""
    for starts in ([0], [0, 3, 6, 9, 12]):
        for l0 in (0, 2**24):
            for begin, end in ((0, 1), (4, 9), (9, 18)):
                own0, own1 = l0 + begin, l0 + end
                points = torch.tensor([1.4999, 1.5, 1.5001, 5.4999, 5.5, 5.5001])
                w, t, j, k = torch.cartesian_prod(torch.arange(len(starts)), torch.arange(6),
                                                   torch.arange(len(points)), torch.arange(3)).T
                ws = torch.tensor(starts)[w] + l0
                I = F.one_hot(t, 6).float()
                x = points[j]; shift = torch.tensor([-0.5, 0, 0.5])[k]
                crop = (12, 22, 3)
                possible = IF._pass2_possible(starts, l0, own0, own1, crop, 10, 20, 'cpu')(w, x, x)
                _, _, keep = IF._flags(I, ws, (x + shift) + 10, (x + shift) + 20,
                                       l0, starts[-1], crop, own0, own1, 'cpu')
                assert not (keep & ~possible).any()


def test_slots():
    """Empty pieces and a permanently unused slot while other slots fill past the overlap limit."""
    batch = 7
    possible = np.arange(174) % batch != 2
    possible[23:115] = False
    plan = IF._EmitterSlots(len(possible), batch)
    emitted = []
    for part in np.split(possible, [0, 4, 4, 23, 73, 156]):
        plan.append(part)
        emitted.append(plan.ready().copy())
    packed = np.concatenate(emitted + [plan.ready(final=True)]).ravel()
    inverse = np.concatenate(plan.inverse)
    rows = np.flatnonzero(possible)
    same(inverse >= 0, possible)
    same(packed[inverse[possible]], rows)
    same(inverse[possible] % batch, rows % batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_nms_bits():
    """Tied scores, threshold failures and chains of suppressing neighbours across rows and image borders."""
    torch.manual_seed(71)
    lg = torch.randint(-2, 5, (3, 17, 23), device='cuda').float()
    dxy = torch.randn(3, 2, 17, 23, device='cuda').clamp(-1.5, 1.5)
    for iters in (0, 1, 2, 4):
        ref = select_subpixel(lg, dxy, 110, p_min=0.2, iters=iters)
        got = select_subpixel(lg, dxy, 110, p_min=0.2, iters=iters, fixed_iterations=True)
        for k in ref: same(ref[k], got[k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_column_copies():
    """Chunk-wide host copies preserve strided views, special float values, flags and integer links."""
    x = torch.tensor([float('nan'), -0., -float('inf'), 2.], device='cuda').repeat(3, 1).T
    src = dict(x=x, b=x > 0, j=torch.arange(12, device='cuda')[::2], h=x.half())
    from simcode.processing.pattern_solve import _np
    host = _np(src)
    for k, v in src.items():
        same(host[k], (v.float() if v.is_floating_point() else v).cpu().numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_link_distances():
    from simcode.util.spatial_hash import nearest
    p = np.array([2., 2., 4., 4.])
    q = np.array([2., 3., 9.])
    for dev in ('cpu', 'cuda'):
        stats = {}
        d, j = nearest(p, p*0, p*0, q, q*0, q*0, 1.5, device=dev, stats=stats, cand_cap=2)
        same(d, np.array([0., 1., np.inf]))
        same(j, np.array([0, 0, len(p)], np.int64))
        assert stats['ties'] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_solve_prefetch():
    from simcode.processing.run_uncalibrated import _solve_chunks
    from simcode.processing.pattern_solve import run_chunk_pattern_solve
    from simcode.io.work import Units
    pat = torch.load(os.path.join(os.path.dirname(__file__), 'data', 'pattern_est_1809_2.pt'), weights_only=False)
    cal = dict(prior_off=[0.02, -0.01], box=1.5, mix_T=1., cmult=0.)
    p = np.array([0.5, 0.7], np.float32)
    r = dict(X0=2, Y0=3, out=p>0.6, wstart=np.array([3, 6]), frame=p+5, p=p, phot=p*100,
             I=np.tile(p[:, None]*30, (1, 6)), L=np.tile(np.eye(6, dtype=np.float32), (2, 1, 1)),
             C=np.zeros((2, 6, 2), np.float32), x=p+5, y=p+8, x_det=p+5, y_det=p+8, sx=p, sy=p, z=p, sz=p,
             bzx=p, bzy=-p, bg=p, phot_t=p)
    info = dict(X0=2, Y0=3)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as path:
        for f0 in (0, 12):
            np.savez(os.path.join(path, f'pass1_{f0}.npz'), **dict(r, out=r['out'] & (f0 == 0)))
        for claim in (False, True):
            units = Units(path, 'solve', claim=claim, title=False)
            seen = []
            for f0, subset in _solve_chunks(units, [0, 12]):
                with np.load(os.path.join(path, f'pass1_{f0}.npz')) as saved:
                    full = dict(saved)
                a = run_chunk_pattern_solve(full, info, pat, cal, compile='off')
                b = run_chunk_pattern_solve(subset, info, pat, cal, compile='off')
                assert a.keys() == b.keys()
                for k in a: same(a[k], b[k])
                seen.append(f0)
            assert seen == [0, 12]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@torch.no_grad()
def test_pass2_pruning():
    qf = front()
    p2 = IF.Pass2FrontFast.__new__(IF.Pass2FrontFast)
    p2.front, p2.dev, p2.ZC, p2.compile = qf, 'cuda', ZC, 'off'
    movie = ArrayMovie(np.random.default_rng(51).uniform(10, 120, (60, 24, 24)).astype(np.float32))
    cam = dict(offset=np.zeros((24, 24), np.float32), gain=1.)
    pat = torch.load(os.path.join(os.path.dirname(__file__), 'data', 'pattern_est_1809_2.pt'), weights_only=False)
    cal = dict(prior_off=[0.01, -0.03], box=1.5, mix_T=1., cmult=0.)
    w = np.arange(0, 56, 3)
    p1 = dict(wstart=w, x_det=w*0.+6.125, y_det=w*0.+5.125, x=w*0.+6.1, y=w*0.+5.2,
              z=w*0.+0.2, sz=w*0.+0.3, bzx=w*0.+0.4, bzy=w*0.-0.1)
    calls = []
    hook = qf.emitters['h'].register_forward_pre_hook(lambda m, args: calls.append(len(args[0])))
    archive = io.BytesIO()
    np.savez(archive, **p1)
    for crop, f0, f1 in (((5, 5, 15), 12, 36), ((0, 0, 1), 0, 12)):
        results = []
        batches = []
        for prune in (False, True):
            calls.clear()
            archive.seek(0)
            with np.load(archive) as stored:
                results.append(p2.run_chunk(movie, cam, f0, f1, pat, cal, stored if prune else p1, cal, crop=crop, margin=24,
                                            det_batch=3, emitter_batch=7, return_head=True, prune_candidates=prune))
            batches.append(len(calls))
        (a, ha), (b, hb) = results
        assert a.keys() == b.keys()
        for k in a: same(a[k], b[k])
        for k in ha['o']: same(ha['o'][k], hb['o'][k])
        for k in ('PWall', 'bw'): same(ha[k], hb[k])
        assert batches[1] < batches[0]
        if f0:
            assert len(a['p']) and (a['p1_row'] >= 0).any() and (a['p1_row'] < 0).any()
            tt = lambda v: torch.from_numpy(v).cuda()
            xy = torch.stack([tt(a['x_hy0']), tt(a['y_hy0'])], 1)
            sd = torch.stack([tt(a['sx_cal']), tt(a['sy_cal'])], 1)
            link = (a['wstart'], a['x_det'], a['y_det'])
            z = ZC.pass1_z_columns(p1, cal, *link, xy, sd)
            z.update(ZC.network_columns(p1, cal, cal, *link, tt(a['x_prior']), tt(a['y_prior']), ha['o']['lsxy'].exp()))
            for k in z: same(z[k], b[k])
        else:
            assert batches[1] == len(a['p']) == 0
        print('pass2', crop, 'batches', batches, 'kept', len(a['p']))
    hook.remove()


if __name__ == '__main__':
    for test in (test_bounds, test_slots, test_nms_bits, test_queue_bits, test_column_copies, test_link_distances,
                 test_solve_prefetch, test_pass2_pruning):
        test()
        print(test.__name__, 'ok', flush=True)
