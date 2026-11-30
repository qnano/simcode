"""Data-parallel training (simcode.detector.ddp): the gradient of a 2-rank run on a fixed batch split over the ranks = the single-process
gradient on the full batch for the detection network (SyncBatchNorm + DistributedDataParallel, DetectorLoss; also the BatchNorm running
statistics after the step = those of the full batch).
The 2 ranks run on ONE GPU (gloo backend with CUDA tensors; NCCL refuses two ranks on one device), small models / batches: real live
scenes of the m1809 recipe (live_v3.args.json).
Run with CUDA_VISIBLE_DEVICES=<one GPU>; skipped without CUDA or the m1809 files."""
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

R = Path('/mnt/data/dmdsf/simcode2_out/v1net_m1809')
LIVE = R/'live_v3.args.json'
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA'),
              pytest.mark.skipif(not LIVE.exists(), reason='m1809 files not available')]
W = 2
SMALL_A = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, unet_shared_features=(8, 16), unet_combiner_features=(8, 16, 32),
               unet_combiner_output_features=16, output_head_features=8)
DET_CASES = [dict()]


def _exact():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _sim(batch, size, seed=4242):
    from simcode.detector.sim import SimWindow
    return SimWindow(str(LIVE), seed, batch, size=size, label_min=150, photon_label='detected')


def _perturb(m, s=0.02, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g).to(p.device)*s)


def _rel(a, b):
    return float((a - b).norm()/b.norm().clamp(min=1e-30))


def _run(worker, data, tmp):
    torch.save(data, tmp/'data.pt')
    mp.spawn(worker, args=(str(tmp),), nprocs=W, join=True)
    return torch.load(tmp/'res.pt')


def _init(rank, tmp):
    os.environ.update(WORLD_SIZE=str(W), RANK=str(rank), LOCAL_RANK=str(rank), SIMCODE_DDP_DEVICE='0')
    dist.init_process_group('gloo', init_method=f'file://{tmp}/pg', rank=rank, world_size=W)
    from simcode.detector import ddp
    ctx = ddp.Context().init()
    _exact()
    return ctx, torch.load(Path(tmp)/'data.pt', weights_only=False)


# ------------------------------------------------------------------------------------------------ detection network
def _det_worker(rank, tmp):
    from simcode.detector import ddp
    from simcode.detector.model import DetectorNet
    ctx, D = _init(rank, tmp)
    res = []
    for case, ref in zip(DET_CASES, D):
        net = DetectorNet(**SMALL_A, **case).cuda()
        net.load_state_dict(ref['sd0'])
        net.train()
        net, dnet = ddp.wrap_detection(net, ctx)
        loss_fn = net.create_loss(count_loss_weight=0.01).cuda()
        b = len(ref['f'])//W; sl = slice(rank*b, (rank + 1)*b)
        t = (ref['t'][0][sl], ref['t'][1][sl]) if isinstance(ref['t'], tuple) else ref['t'][sl]
        loss = loss_fn(dnet(ref['f'][sl]), t)
        loss.backward()
        res.append(dict(loss=ctx.mean_scalar(loss.detach()), grads={n: p.grad.clone().cpu() for n, p in net.named_parameters()},
                        sd={k: v.cpu() for k, v in net.state_dict().items()}))
    if rank == 0:
        torch.save(res, Path(tmp)/'res.pt')
    ctx.close()


def test_detection_gradient_equals_full_batch():
    from simcode.detector.model import DetectorNet
    _exact()
    S = _sim(4, 32)
    sc, = S.scenes(1)
    D = []
    for case in DET_CASES:
        f, t = S.make(sc)
        torch.manual_seed(1)
        net = DetectorNet(**SMALL_A, **case).cuda()
        _perturb(net)
        sd0 = {k: v.clone() for k, v in net.state_dict().items()}
        net.train()
        loss = net.create_loss(count_loss_weight=0.01).cuda()(net(f), t)
        loss.backward()
        D.append(dict(sd0=sd0, f=f, t=t, loss=float(loss.detach()), grads={n: p.grad.clone().cpu() for n, p in net.named_parameters()},
                      sd={k: v.clone().cpu() for k, v in net.state_dict().items()}))
    with tempfile.TemporaryDirectory() as tmp:
        res = _run(_det_worker, D, Path(tmp))
    for case, ref, r in zip(DET_CASES, D, res):
        assert abs(r['loss'] - ref['loss']) <= 1e-5*abs(ref['loss']), (case, r['loss'], ref['loss'])
        g0 = torch.cat([g.ravel() for g in ref['grads'].values()]); g1 = torch.cat([r['grads'][n].ravel() for n in ref['grads']])
        assert _rel(g1, g0) < 1e-4, (case, _rel(g1, g0))
        for n in ref['grads']:      # per tensor (biases before a BatchNorm have a zero true gradient: rounding noise only)
            assert (r['grads'][n] - ref['grads'][n]).abs().max() <= 1e-3*g0.abs().max(), (case, n)
        # SyncBatchNorm: running statistics of the global batch; the state dict keys are the bare module's (no 'module.' prefix)
        assert set(r['sd']) == set(ref['sd'])
        for k in ref['sd']:
            if 'running' in k:
                assert _rel(r['sd'][k], ref['sd'][k]) < 1e-4, (case, k)
