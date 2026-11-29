"""Data-parallel training (simcode.v1net.ddp): the gradient of a 2-rank run on a fixed batch split over the ranks = the single-process
gradient on the full batch, for the losses of the two trainers:
  * detection network (train6 / train): SyncBatchNorm + DistributedDataParallel, V1NetLoss (window bg, per-frame bg, full covariance);
    also the BatchNorm running statistics after the step = those of the full batch;
  * joint intensity solve (train_jlearn): jsolve_loss with the Reducer (nll, bg map, fraction, slope terms; with and without the
    solve anchor w_solve).
The 2 ranks run on ONE GPU (gloo backend with CUDA tensors; NCCL refuses two ranks on one device), small models / batches: real live
scenes of the m1809 recipe (live_v3.args.json) and the frozen base_v4 detection network for the intensity trainers.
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
BASE = R/'base_v4/v1net.pt'
CALIB = '/mnt/data/dmdsf/simcode2_out/m1809_retrain_0fea4ac_joint/calib_z0700.psf.zip'
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA'),
              pytest.mark.skipif(not (LIVE.exists() and BASE.exists() and os.path.exists(CALIB)), reason='m1809 files not available')]
W = 2
SMALL_A = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, unet_shared_features=(8, 16), unet_combiner_features=(8, 16, 32),
               unet_combiner_output_features=16, output_head_features=8)
DET_CASES = [dict(), dict(bg_frames=6), dict(cov='full_xyz')]
JS_CASES = [dict(w_bg=0.1, w_frac=0.1, w_slope=1., slope_bins=None), dict(w_bg=0.1, w_frac=0.1, w_slope=1., slope_bins=None, w_solve=0.5)]
JS_MODEL = dict(wch=16, wblk=2, ch=16, nblk=2, n_proj=4, hidden=32, bf16=False)


def _exact():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _sim(batch, size, seed=4242):
    from simcode.v1net.sim6 import Sim6
    return Sim6(str(LIVE), seed, batch, size=size, label_min=150, photon_label='detected')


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
    from simcode.v1net import ddp
    ctx = ddp.Context().init()
    _exact()
    return ctx, torch.load(Path(tmp)/'data.pt', weights_only=False)


# ------------------------------------------------------------------------------------------------ detection network
def _det_worker(rank, tmp):
    from simcode.v1net import ddp
    from simcode.v1net.model import V1Net
    ctx, D = _init(rank, tmp)
    res = []
    for case, ref in zip(DET_CASES, D):
        net = V1Net(**SMALL_A, **case).cuda()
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
    from simcode.v1net.model import V1Net
    _exact()
    S = _sim(4, 32)
    sc, = S.scenes(1)
    D = []
    for case in DET_CASES:
        f, t = S.make(sc, False, case.get('bg_frames', 1))
        torch.manual_seed(1)
        net = V1Net(**SMALL_A, **case).cuda()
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


# ------------------------------------------------------------------------------------------------ joint intensity solve
DROW = ('b', 'x', 'y', 'z', 'p', 'N', 'sx', 'sy', 'sz', 'bg', 'cov_xyz')


def _split_js(v, rank):
    b = len(v['frames'])//W; lo, hi = rank*b, (rank + 1)*b
    k = (v['det']['b'] >= lo) & (v['det']['b'] < hi)
    new = torch.cumsum(k.long(), 0) - 1                     # new index of the kept rows
    det = {key: x[k] for key, x in v['det'].items()}
    det['b'] = det['b'] - lo
    ie = v['ie']; ki = k[ie]
    out = dict(v, det=det, ie=new[ie[ki]], Ni=v['Ni'][ki], angle=v['angle'][k])
    for key in ('frames', 'head', 'feat', 'bgA', 'bg_true'):
        out[key] = v[key][lo:hi]
    if torch.is_tensor(v['rn2']) and v['rn2'].ndim:
        out['rn2'] = v['rn2'][lo:hi]
    return out


def _js_out(o, ie):
    """the loss input of train_jlearn (matched emitters)."""
    return dict(I=o['I'][ie], L=o['L'][ie], bgmap=o['bgmap'], I_solve=o['I_solve'][ie], var_solve=o['var_solve'][ie])


def _js_worker(rank, tmp):
    from simcode.v1net import ddp, joint_learned as JL
    ctx, D = _init(rank, tmp)
    jf = JL.JointLearnedNet.make_fitter(CALIB, S=21, bg_poly=3, n_irls0=3, device='cuda')
    red = ddp.Reducer()
    res = []
    for lk, ref in zip(JS_CASES, D['cases']):
        C = JL.JointLearnedNet(input_scale=0.01, input_offset=3., **JS_MODEL).cuda(); C.load_state_dict(ref['sd0']); C.train()
        v = _split_js(D['v'], rank)
        o = C(v['frames'], v['head'], v['feat'], v['bgA'], v['det'], jf, v['rn2'], None, bg_t0=v['bg_t0'])
        ie = v['ie']
        loss, _ = JL.jsolve_loss(_js_out(o, ie), v['Ni'], v['bg_true'], red=red, **lk)
        loss.backward()
        ddp.allreduce_grads(C.parameters())
        res.append(dict(loss=float(loss.detach()), n=len(ie), grads={n: p.grad.clone().cpu() for n, p in C.named_parameters() if p.requires_grad}))
    if rank == 0:
        torch.save(res, Path(tmp)/'res.pt')
    ctx.close()


def test_jsolve_gradient_equals_full_batch():
    from simcode.v1net import joint_learned as JL
    from simcode.v1net.infer import load_base
    from simcode.v1net.train_jlearn import calibrate_inputs
    from simcode.v1net.train_jlearn import prepare
    _exact()
    A, _ = load_base(str(BASE))
    S = _sim(4, 64)
    sc, = S.scenes(1)
    v = prepare(S, A, sc, 0.5)
    jf = JL.JointLearnedNet.make_fitter(CALIB, S=21, bg_poly=3, n_irls0=3, device='cuda')
    cases = []
    for lk in JS_CASES:
        torch.manual_seed(1)
        C = JL.JointLearnedNet(input_scale=0.01, input_offset=3., **JS_MODEL).cuda()
        calibrate_inputs(C, A, S); _perturb(C); C.train()
        sd0 = {k: x.clone() for k, x in C.state_dict().items()}
        o = C(v['frames'], v['head'], v['feat'], v['bgA'], v['det'], jf, v['rn2'], None, bg_t0=v['bg_t0'])
        ie = v['ie']
        loss, parts = JL.jsolve_loss(_js_out(o, ie), v['Ni'], v['bg_true'], **lk)
        assert 'slope' in parts and 'frac' in parts and (('solve' in parts) == (lk.get('w_solve', 0) > 0)), parts
        loss.backward()
        cases.append(dict(sd0=sd0, loss=float(loss.detach()), grads={n: p.grad.clone().cpu() for n, p in C.named_parameters() if p.requires_grad}))
    keep = ('frames', 'head', 'feat', 'bgA', 'det', 'ie', 'Ni', 'rn2', 'bg_true', 'angle', 'bg_t0')
    with tempfile.TemporaryDirectory() as tmp:
        res = _run(_js_worker, dict(cases=cases, v={k: v[k] for k in keep}), Path(tmp))
    assert 0 < res[0]['n'] < len(v['ie'])
    for lk, ref, r in zip(JS_CASES, cases, res):
        assert abs(r['loss'] - ref['loss']) <= 1e-5*abs(ref['loss']) + 1e-6, (lk, r['loss'], ref['loss'])
        g0 = torch.cat([g.ravel() for g in ref['grads'].values()]); g1 = torch.cat([r['grads'][n].ravel() for n in ref['grads']])
        assert _rel(g1, g0) < 1e-4, (lk, _rel(g1, g0))
