"""Train V1Net on the live scenes of examples.baselines.decode_replay (the same stream as the DECODE baseline).

python -m simcode.v1net.train --config RUN/run.json

Config keys (json): live (args.json of the SIMCODE stage), steps, seed, batch, size, halo, out (dir), model {V1Net kwargs},
lr, weight_decay, warmup, decay_every, decay_gamma, count_loss_weight, label_min, val_batches, save_every, log_every, resume.
Optimizer and loop follow the preprint trainer (Lion, StepLR) with the step budget scaled: see RESULT.md of the run.
Data-parallel training (optional, off by default): torchrun --standalone --nproc_per_node 2 -m simcode.v1net.train --config RUN/run.json
(simcode.v1net.ddp, as simcode.v1net.train6: per-rank stream seed + rank x 1000003, ddp_batch, SyncBatchNorm + DDP, rank 0 I/O).
Scene prefetch (optional, off by default): prefetch_workers 1 (simcode.v1net.prefetch; the plain stream is ONE sequential RNG
stream, so at most one worker: it runs the same Live.packets stream, from the resume seed, bit for bit), prefetch_threads, prefetch_depth.
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import V1Net, build_targets


def packet_to_batch(q, threshold, device):
    """Packet of decode_replay.packet() -> (frames [B, 3, H, W], targets [B, 1, S, 6]).
    Labels: the DECODE/SIMCODE rule (eligible and centre-frame photons >= threshold); x, y in pixels (pixel centre = integer, the
    simulator's convention, as DECODE's targets), z in um, photons of the centre frame (detected photoelectrons, per frame),
    bg: the centre-frame background map at the emitter's pixel."""
    b, _, h, w = q.frames.shape
    t = q.targets                                             # photons, x, y, z (nm)
    keep = t[:, 0] >= threshold
    t, fov = t[keep], q.fov[keep]
    assert len(t) == len(q.labels)
    s = max(1, int(np.bincount(fov, minlength=b).max(initial=0)))
    arr = np.zeros((b, s, 6), np.float32)
    fill = np.zeros(b, int)
    for row, f in zip(t, fov):
        i = fill[f]; fill[f] += 1
        xi, yi = int(np.clip(round(row[1]), 0, w-1)), int(np.clip(round(row[2]), 0, h-1))
        arr[f, i] = (1, row[1], row[2], row[3]/1000., q.bg[f, yi, xi], row[0])
    a = torch.from_numpy(arr).to(device)
    return (torch.from_numpy(q.frames).float().to(device),
            build_targets(a[..., 0], a[..., 1:4], a[..., 4], a[..., 5]))


def plain_labels(targets, names):
    batch, spot = torch.where(targets[:, 0, :, 0] > 0)
    return dict(fov=batch, **{k: targets[batch, 0, spot, i] for i, k in enumerate(names, 1)})


def torch_backend():
    """Numerical settings used for this run, alongside the seed in the resolved config."""
    return dict(torch_version=str(torch.__version__), deterministic=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32)


def lr_at(step, cfg):
    base = cfg['lr']*cfg['decay_gamma']**(step//cfg['decay_every'])
    w = cfg['warmup']
    return base*(0.01 + 0.99*step/w) if step < w else base


def run_tag(out):
    """Short run tag of the process title: the out dir's parent name without the 'v1net_' prefix (e.g. v1net_m1809/int_v4 -> 'm1809')."""
    n = Path(out).resolve().parent.name
    return n[len('v1net_'):] if n.startswith('v1net_') else n


def prefetch_source(cfg, seed, batch, start, steps):
    """(prefetch worker) the training batches of the plain stream from step start (one sequential worker: steps = range(start, ...)),
    as the in-process loop: Live(seed), then the stream reseeded with seed + 1000 x start"""
    from examples.baselines.decode_replay import Live, packet
    live = Live(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'])
    torch.manual_seed(seed + 1000*start)
    for q in live.packets(len(steps), seed=seed + 1000*start):
        yield packet_to_batch(packet(q, cfg['label_min']), cfg['label_min'], 'cuda')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--steps', type=int, help='override (smoke runs)')
    ap.add_argument('--out', type=Path, help='override')
    a = ap.parse_args(argv)
    cfg = dict(seed=20261122, batch=16, size=40, halo=0, lr=1e-4, weight_decay=1e-3, warmup=512, decay_every=40000, decay_gamma=0.5,
               count_loss_weight=0.01, label_min=100., val_batches=8, save_every=10000, log_every=1000, model={}, resume=True,
               prefetch_workers=0)
    cfg.update(json.loads(a.config.read_text()))
    if a.steps: cfg['steps'] = a.steps
    if a.out: cfg['out'] = str(a.out)
    from . import ddp, prefetch
    ctx = ddp.Context().init()
    from simcode.util.proctitle import set_title
    if ctx.main:
        set_title('v1-plain', run_tag(cfg['out']))
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    from examples.baselines.decode_replay import Live, packet
    seed = ctx.seed(cfg['seed'])                              # DDP: the rank's stream (rank 0 / single process: the config seed)
    live = Live(cfg['live'], seed, ctx.batch(cfg), size=cfg['size'], halo=cfg['halo'])
    dev = 'cuda'
    if ctx.main:
        valid = Live(cfg['live'], cfg['seed'] + 7, cfg['batch'], size=cfg['size'], halo=cfg['halo'])
        vb = [packet_to_batch(packet(v, cfg['label_min']), cfg['label_min'], dev)
              for v in valid.packets(cfg['val_batches'], seed=valid.generator_seed)]
    net = V1Net(**cfg['model']).to(dev)
    start = 0
    ck = out/'last.ckpt'
    s = torch.load(ck, map_location=dev) if cfg['resume'] and ck.exists() else None
    if s is not None:
        net.load_state_dict(s['net'])
    dnet = net
    if ctx.on:          # SyncBatchNorm + DDP (rank 0's init broadcast); net = the bare module
        net, dnet = ddp.wrap_detection(net, ctx, cfg.get('ddp_find_unused', False))
    loss_fn = net.create_loss(count_loss_weight=cfg['count_loss_weight']).to(dev)
    from lion_pytorch import Lion
    opt = Lion(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    if s is not None:
        opt.load_state_dict(s['opt']); start = s['step']
        if ctx.main: print('resumed at step', start, flush=True)
    del s
    torch.manual_seed(seed + 1000*start)                      # the stream starts at its own seed (and a fresh one after a resume)
    if ctx.main:
        (out/'config.resolved.json').write_text(json.dumps(dict(cfg, ddp=ctx.info(cfg)) if ctx.on else cfg, indent=1))

    tb = None
    if net.cov and ctx.main:
        from .tb import TB
        tb = TB(out, start, model=net, rule="v1")
        val_labels = [plain_labels(t, net.param_names) for _, t in vb]

    def validate(step):
        net.eval()
        with torch.no_grad():
            if tb is None:
                v = float(np.mean([float(loss_fn(net(f), t)) for f, t in vb]))
            else:
                outputs = [net(f) for f, _ in vb]
                v = float(np.mean([float(loss_fn(o, t)) for o, (_, t) in zip(outputs, vb)]))
                tb.validation(step, v, outputs, val_labels)
        net.train()
        return v

    log = open(out/'train.log', 'a') if ctx.main else None
    def emit(d):
        s = json.dumps(d); print(s, flush=True); log.write(s + '\n'); log.flush()
    if ctx.main:
        emit(dict(step=start, validation_loss=validate(start), params=sum(p.numel() for p in net.parameters()), config=cfg))
    net.train()
    t0, run = time.time(), []
    stream = prefetch.Stream(cfg, functools.partial(prefetch_source, cfg, seed, ctx.batch(cfg), start), start, cfg['steps'],
                             ((step, packet_to_batch(packet(q, cfg['label_min']), cfg['label_min'], dev)) for step, q in
                              enumerate(live.packets(cfg['steps'] - start, seed=seed + 1000*start), start)), sequential=True)
    for step, (f, t) in stream:
        for g in opt.param_groups: g['lr'] = lr_at(step, cfg)
        loss = loss_fn(dnet(f), t)
        lv = ctx.mean_scalar(loss.detach()) if ctx.on else loss      # DDP: the global-batch loss
        if not torch.isfinite(torch.as_tensor(lv)):
            raise ValueError(f'non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run.append(float(lv))
        if not ctx.main:
            continue
        if (step + 1) % cfg['log_every'] == 0:
            emit(dict(step=step + 1, train_loss=float(np.mean(run)), validation_loss=validate(step + 1), lr=opt.param_groups[0]['lr'],
                      s_per_step=(time.time() - t0)/len(run), **stream.log(len(run))))
            run, t0 = [], time.time()
        if (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step + 1), ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
            torch.save(net.state_dict(), out/f'v1net.step{step + 1}.pt')
    stream.close()
    if ctx.main:
        torch.save(net.state_dict(), out/'v1net.pt')
        (out/'v1net.json').write_text(json.dumps(dict(model=cfg['model'], steps=cfg['steps'], units='x, y px (centre integer), z um, N photoelectrons/frame',
                                                      **(dict(stage='base', scene='plain') if net.cov else {}))))
    ctx.close()


if __name__ == '__main__':
    main()
