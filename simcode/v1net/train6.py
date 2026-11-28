"""Staged training of V1Net / V1NetI on the live 6-frame SIM scenes (simcode.v1net.sim6), loop and optimiser as simcode.v1net.train.

python -m simcode.v1net.train6 --config RUN/run.json

Config keys (json): live (args.json of the SIMCODE stage), steps, seed, batch, size, halo, out, model {kwargs},
mix_presets (base only, default 1): subgroups per training batch. Use 4 for future A runs to mix presets, backgrounds
and modulation draws in each BatchNorm update while keeping the configured total batch size.
stage: 'base' (V1Net, window 6: p, x, y, z, bg, total N) | 'int' (V1NetI: + the preprint intensity U-Net, N_0..N_5 per frame) | 'p2' (stage 3, pass 2: V1NetP2 = V1NetI whose intensity U-Net also gets
the per-frame illumination pattern (true pattern + estimation error, generic patterns, as the pass-2 training of the SIMCODE emitters; pert_model),
zero-initialised from the stage-2 V1NetI 'init', base frozen) | 'p2det' (2026-11-28: the pattern-aware detection network V1NetD2
(simcode.v1net.model_d2) = a V1Net whose shared per-frame U-Net also gets the estimated illumination of its frame through a zero-initialised
input path; initialised from the stage-1 V1Net 'init' (= that V1Net exactly at step 0), nothing frozen; illumination scenes as 'p2'; lr = the
new input path's lr, base_lr = the V1Net modules' lr (default null = lr for all)),
illum_mix (stages 'p2' / 'p2det': photon mix of the illumination scenes, simcode.v1net.sim6.Sim6; default null = 'paper', the pass-2 mix;
'emitter' = the stage-1 scenes' photon draw), title (optional process title, e.g. 'v1-p2 det m1809'; default v1-<stage>),
calib (PSF zip for the CRLB scalars), init (state_dict .pt: for 'int' a stage-1 V1Net .pt (base init) or a V1NetI .pt), freeze_base (stage 'int': base frozen, BN eval),
lr, weight_decay, warmup, decay_every, decay_gamma, count_loss_weight, val_batches, save_every, log_every, resume,
base_lr (stages 'int' / 'p2' with an unfrozen base: lr of the base modules (shared U-Net, combiner, main head); the rest uses lr; same schedule;
default null = lr for all),
label_min (window-photon cut of the labels, train and validation; default null = the SimLive rule, 60 photons),
photon_label ('model' default: N / N_i labels = the PSF model's total photons | 'detected': the photons rendered into the image,
model x the PSF mass on the render support, simcode.v1net.sim6; label_min then cuts the detected window photons, and the TensorBoard
photon metrics compare with detected photons; the CRLB uses the model photons),
model.bg_frames (V1Net / V1NetI kwarg, default 1 = one window bg in the GMM; 6 = six per-frame background maps, a separate least-squares
head, not in the GMM: simcode.v1net.model; targets = the simulator's per-frame bg maps, Sim6.bg_frames), bg_loss_weight (weight of that
per-frame bg term, default 1; ignored with bg_frames 1); TensorBoard panel bg_frames/ (per-frame bg errors) every log interval.
4Pi-SIMFLUX (2026-11-27): a live args json with "scene": "fourpi" (simcode.v1net.sim4pi.Sim4Pi6: the multichannel 4Pi scenes, input = the
registered channel sum per frame, model.window 6, or the stacked channels, model.window 24; set calib null: no widefield CRLB panels).
Data-parallel training (optional, off by default): torchrun --standalone --nproc_per_node 2 -m simcode.v1net.train6 --config RUN/run.json
(simcode.v1net.ddp: per-rank scenes seed + rank x 1000003, per-rank batch = batch / world size (ddp_batch 'split', default) or batch
('per_rank'), SyncBatchNorm + DistributedDataParallel; rank 0 validates, logs and saves the bare state dict; ddp_find_unused: DDP's
find_unused_parameters, default false).
Scene prefetch (optional, off by default): prefetch_workers N (simcode.v1net.prefetch: the training scenes and their targets
simulated in N worker processes ahead of the trainer, the same per-step stream bit for bit; under torchrun per rank), prefetch_threads
(per worker, default 2), prefetch_depth (default 2).
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import V1Net
from .model_i import V1NetI, V1NetP2
from .model_d2 import V1NetD2
from .sim6 import Sim6
from .sim4pi import scene_source
from .train import lr_at, run_tag, torch_backend
from .tb import TB
from . import ddp
from . import prefetch


def make_sim(cfg, seed, batch):
    """the scene source of the config (Sim6, or Sim4Pi6 for a 4Pi live args json; training: the rank's seed and batch; validation: seed + 7, the config batch)"""
    ilk = dict(illum_mix=cfg['illum_mix']) if cfg.get('illum_mix') else {}      # stages 'p2' / 'p2det': photon mix of the illumination scenes
    return scene_source(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'], illum=cfg['stage'] in ('p2', 'p2det'), pert_model=cfg.get('pert_model', 'real'),
                label_min=cfg['label_min'], photon_label=cfg['photon_label'], **ilk)


def prefetch_source(cfg, seed, batch, steps):
    """(prefetch worker) the training batches (frames, targets) of the absolute steps, as the in-process loop makes them"""
    S = make_sim(cfg, seed, batch)
    inten, bgT = cfg['stage'] in ('int', 'p2'), int(cfg['model'].get('bg_frames', 1))
    for sc in prefetch.step_scenes(S, steps, mix=cfg['mix_presets']):
        yield S.make(sc, inten, bgT)


def build(cfg, dev='cuda'):
    if cfg['stage'] == 'base':
        return V1Net(**cfg['model']).to(dev)
    if cfg['stage'] == 'p2det':
        return V1NetD2(**cfg['model']).to(dev)
    return (V1NetP2 if cfg['stage'] == 'p2' else V1NetI)(**cfg['model']).to(dev)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--steps', type=int, help='override (smoke runs)')
    ap.add_argument('--out', type=Path, help='override')
    a = ap.parse_args(argv)
    cfg = dict(seed=20261124, batch=16, size=40, halo=0, lr=1e-4, weight_decay=1e-3, warmup=512, decay_every=40000, decay_gamma=0.5,
               count_loss_weight=0.01, val_batches=16, save_every=10000, log_every=1000, model={}, resume=True, stage='base',
               init=None, freeze_base=False, base_lr=None, tb_image_every=5000, tb_crlb_every=10000, label_min=None, photon_label='model',
               bg_loss_weight=1., mix_presets=1, prefetch_workers=0)
    cfg.update(json.loads(a.config.read_text()))
    if a.steps: cfg['steps'] = a.steps
    if a.out: cfg['out'] = str(a.out)
    ctx = ddp.Context().init()
    from simcode.util.proctitle import set_title
    bgT = int(cfg['model'].get('bg_frames', 1))
    if ctx.main:
        if cfg.get('title'):
            set_title(*cfg['title'].split(' ', 1))
        else:
            set_title(f"v1-{cfg['stage']}" + (str(bgT) if bgT > 1 else ''), run_tag(cfg['out']))
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    if cfg['mix_presets'] != 1 and cfg['stage'] != 'base':
        raise ValueError('mix_presets is supported for base training')
    p2 = cfg['stage'] == 'p2'
    det2 = cfg['stage'] == 'p2det'
    inten = cfg['stage'] in ('int', 'p2')
    S = make_sim(cfg, ctx.seed(cfg['seed']), ctx.batch(cfg))
    call = lambda net, f: net(*f) if isinstance(f, tuple) else net(f)
    dev = 'cuda'
    if ctx.main:        # validation batches: rank 0 only (the config batch)
        Sv = make_sim(cfg, cfg['seed'] + 7, cfg['batch'])
        vsc = list(Sv.scenes(cfg['val_batches'], seed=Sv.seed))
        vb = [Sv.make(sc, inten, bgT) for sc in vsc]
        vl = [Sv.labels(sc) for sc in vsc]
        vang = [Sv.angles(sc) for sc in vsc] if bgT > 1 else None
        del vsc
    with torch.random.fork_rng():
        torch.manual_seed(cfg['seed'] + 1)
        net = build(cfg, dev)
    if cfg['init'] and not (cfg['resume'] and (out/'last.ckpt').exists()):
        sd = torch.load(cfg['init'], map_location=dev)
        sd = sd.get('net', sd)
        if p2:
            print('pass-1 init:', net.load_pass1(sd), flush=True)
        elif det2:
            print('V1Net init:', net.load_base(sd).missing_keys, flush=True)
        elif inten and not any(k.startswith('unet_intensity') for k in sd):
            print('base init:', net.load_base(sd).missing_keys[:3], '...', flush=True)
        else:
            net.load_state_dict(sd)
    if inten and cfg['freeze_base']:
        net.freeze_base(True)
    start = 0
    ck = out/'last.ckpt'
    s = torch.load(ck, map_location=dev) if cfg['resume'] and ck.exists() else None
    if s is not None:
        net.load_state_dict(s['net'])
    dnet = net
    if ctx.on:          # SyncBatchNorm + DDP; net stays the bare module (validation, checkpoints)
        net, dnet = ddp.wrap_detection(net, ctx, cfg.get('ddp_find_unused', False))
    loss_fn = net.create_loss(count_loss_weight=cfg['count_loss_weight'], bg_loss_weight=cfg['bg_loss_weight']).to(dev)
    from lion_pytorch import Lion
    if (inten or det2) and cfg['base_lr'] is not None:
        bp = {id(p) for n in net.present_base_modules() for p in getattr(net, n).parameters()}
        groups = [dict(params=[p for p in net.parameters() if p.requires_grad and id(p) not in bp], lr_scale=1.),
                  dict(params=[p for p in net.parameters() if p.requires_grad and id(p) in bp], lr_scale=cfg['base_lr']/cfg['lr'])]
        groups = [g for g in groups if g['params']]
        print('param groups (n params, lr scale):', [(sum(p.numel() for p in g['params']), g['lr_scale']) for g in groups], flush=True)
    else:
        groups = [dict(params=[p for p in net.parameters() if p.requires_grad], lr_scale=1.)]
    opt = Lion(groups, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    if s is not None:
        opt.load_state_dict(s['opt']); start = s['step']
        if ctx.main: print('resumed at step', start, flush=True)
    del s
    if ctx.main:
        (out/'config.resolved.json').write_text(json.dumps(dict(cfg, torch_backend=torch_backend(), **({'ddp': ctx.info(cfg)} if ctx.on else {})), indent=1))
        tb = TB(out, start, n_base=5, n_int=6 if inten else 0, calib=cfg.get('calib'), labs=vl, model=net)

    def validate(step=None, images=False, crlb_ratio=False):
        net.eval()
        with torch.no_grad():
            outs = [Sv.supervised_grid(call(net, f)) for f, _ in vb]
            v = float(np.mean([float(loss_fn(o, t)) for o, (_, t) in zip(outs, vb)]))
            ic = {}
            if step is not None:
                m = tb.validation(step, v, outs, vl, crlb_ratio)
                ic = {k: x for k, x in m.items() if k not in ('matched', 'estimates', 'gt')}
                if bgT > 1:
                    bl = [loss_fn.bg_loss(o, t[1]).mean() for o, (_, t) in zip(outs, vb)]
                    tb.w.add_scalar('validation/loss_bg', float(torch.stack(bl).mean()), step)
                    ic['bg'] = tb.bg_frames(step, outs, [t[1] for _, t in vb], vang)
                if images:
                    tb.images(step, vb[0][0][0] if isinstance(vb[0][0], tuple) else vb[0][0], outs[0], vl[0])
        net.train()
        return (v, ic) if step is not None else v

    log = open(out/'train.log', 'a') if ctx.main else None
    def emit(d):
        s = json.dumps(d); print(s, flush=True); log.write(s + '\n'); log.flush()
    net.train()
    # training batches: in process (default) or from the prefetch workers (started here: they simulate while rank 0 validates)
    stream = prefetch.Stream(cfg, functools.partial(prefetch_source, cfg, ctx.seed(cfg['seed']), ctx.batch(cfg)), start, cfg['steps'],
                             ((step, S.make(sc, inten, bgT)) for step, sc in
                              enumerate(S.training_scenes(cfg['steps'] - start, start, mix=cfg['mix_presets']), start)))
    if ctx.main:
        emit(dict(step=start, validation_loss=validate(), params=sum(p.numel() for p in net.parameters()),
                  trainable=sum(p.numel() for p in net.parameters() if p.requires_grad), config=cfg))
    t0, run, run_bg = time.time(), [], []
    for step, (f, t) in stream:
        for g in opt.param_groups: g['lr'] = lr_at(step, cfg)*g.get('lr_scale', 1.)
        loss = loss_fn(S.supervised_grid(call(dnet, f)), t)
        lv = ctx.mean_scalar(loss.detach()) if ctx.on else loss      # DDP: the global-batch loss (mean over the ranks' equal batches)
        if not torch.isfinite(torch.as_tensor(lv)):
            raise ValueError(f'non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run.append(float(lv.detach()) if torch.is_tensor(lv) else lv)
        if bgT > 1:
            run_bg.append(ctx.mean_scalar(loss_fn.last['bg']) if ctx.on else loss_fn.last['bg'])
        if not ctx.main:
            continue
        if (step + 1) % 100 == 0:
            tb.train(step + 1, float(np.mean(run[-100:])), opt.param_groups[0]['lr'])
            if bgT > 1:
                tb.w.add_scalar('train/loss_bg', float(np.mean(run_bg[-100:])), step + 1)
        if (step + 1) % cfg['log_every'] == 0:
            v, ic = validate(step + 1, (step + 1) % cfg['tb_image_every'] == 0, (step + 1) % cfg['tb_crlb_every'] == 0)
            bgd = ic.pop('bg', None) if ic else None
            emit(dict(step=step + 1, train_loss=float(np.mean(run)), validation_loss=v, lr=opt.param_groups[0]['lr'],
                      s_per_step=(time.time() - t0)/len(run), **stream.log(len(run)), **({'int_crlb': ic} if ic else {}),
                      **({'train_loss_bg': float(np.mean(run_bg)), 'bg': bgd} if bgT > 1 else {})))
            run, run_bg, t0 = [], [], time.time()
        if (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step + 1), ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
            torch.save(net.state_dict(), out/f'v1net.step{step + 1}.pt')
    stream.close()
    if ctx.main:
        torch.save(net.state_dict(), out/'v1net.pt')
        (out/'v1net.json').write_text(json.dumps(dict(model=cfg['model'], stage=cfg['stage'], steps=cfg['steps'],
                  units='x, y px (centre integer), z um, N / N_i photoelectrons (window sum / per frame), bg window sum'
                        + (', bg_t per frame (photoelectrons / px / frame)' if bgT > 1 else ''),
                  photon_label=cfg['photon_label'],
                  **(dict(illumination=dict(pert_model=cfg.get('pert_model', 'real'), illum_mix=cfg.get('illum_mix') or 'paper', init=cfg['init']))
                     if det2 else {}))))
    ctx.close()


if __name__ == '__main__':
    main()
