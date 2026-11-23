"""Optimization, logging, evaluation and checkpoints for labelled windows."""
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch

from simcode.util import training_events as events
from simcode.emitter.monitor import EmitterMonitor
from simcode.io.work import atomic_json
from simcode.simulate.targets import assign, complete_positives, weights
from simcode.training import emitter, losses
from simcode.training.scenes import export_scene
from simcode.util.checkpoint import save
from simcode.util.optim import check_emitter_divergence, make_optimizer, make_scheduler


def options(parser):
    parser.add_argument('--image_every', type=int, default=2000, help='TensorBoard image interval (0 disables images)')
    from argparse import SUPPRESS
    for name in ('smoke', 'deterministic', 'all_labels'):
        parser.add_argument('--' + name, action='store_true', default=SUPPRESS)
    parser.add_argument('--grad_steps', type=int, nargs='+', default=SUPPRESS)
    parser.add_argument('--export_scenes', default=SUPPRESS)


def seed(value, deterministic=False):
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(value)


def detector_batch(net, source, o, a, logging=True, image_writer=None, step=0):
    with torch.no_grad():
        gt = source.truth(o)
        h = a.halo
        if a.all_labels:
            height, width = o['frames'].shape[-2:]
            core = dict(gt, x=gt['x']-h, y=gt['y']-h)
            label, ign, tid, off = assign(core, o['nb'], height-2*h, width-2*h, source.min_on, source.min_phot)
            complete_positives(core, label, ign, tid, off, source.min_on, source.min_phot)
        else:
            label, ign, tid, off = source.detector_targets(o)
            if h: label, ign, tid, off = (v[..., h:-h, h:-h] for v in (label, ign, tid, off))
        pm, w, wmap = weights(dict(gt=gt), label, tid, a.nnw, halo=h)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = net(o['frames'], o.get('illum_input'))
    if image_writer is not None:
        events.detector_images(image_writer, dict(o, gt=gt), pred, step)
    if h: pred = {k:v[..., h:-h, h:-h] for k,v in pred.items()}
    if a.loss == 'bce_count':
        loss, det, offset, error, lg = losses.bce_count_loss(pred, label, ign, off, pm, w, a.w_off, a.w_count)
    else:
        loss, det, offset, error, lg = losses.loss_of(pred, label, ign, off, pm, w, wmap, a.w_off)
    if not logging: return loss, {}
    with torch.no_grad():
        rec = dict(loss=loss.item(), det=det.item(), off=offset.item(), n_pos=int(pm.sum()),
                   cell_recall=float((lg[pm].sigmoid() > .5).float().mean()),
                   off_rmse_px=float(error.square().mean().sqrt()) if error is not None else float('nan'))
    return loss, rec


def validation_metrics(net, detector, source, scene, a):
    with events.evaluation(net):
        if detector is None:
            return detector_batch(net, source, scene, a)[1]
        props = emitter.proposals(source, scene, detector, net, a.halo, a.all_labels)
        loss, metrics, *_ = emitter.training_objective(
            a, net, source.column(scene), scene, scene.get('illum_input'), *props,
            lambda z: source.z_px(scene, z), None)
        return metrics if loss is not None else dict(n=0)


def side_rng():
    """A separate random state for TensorBoard validation and images: they never consume the training stream, so a run
    with or without them trains on the same scenes."""
    return torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else [])


VALIDATION_SEED = 2026112301


def watch_outputs(net, stack):
    """Retain gradients at the raw readout channels for one explicitly requested update."""
    layers = {'position':net.out} if hasattr(net, 'out') else {'detector':net.head[-1]}
    if getattr(net, 'frame_readout', None) is not None: layers['frame'] = net.frame_readout.output
    outputs = {}
    def hook(name):
        def retain(module, inputs, value):
            if not value.requires_grad:
                return
            value.retain_grad()
            outputs[name] = value
        return retain
    for name, layer in layers.items(): stack.callback(layer.register_forward_hook(hook(name)).remove)
    return outputs


def gradient_record(outputs):
    result = {}
    for name, value in outputs.items():
        if value.grad is None:
            result[name] = None
            continue
        axis = 1 if name == 'detector' else -1
        grad = value.grad.detach().movedim(axis, 0).flatten(1)
        peak = grad.abs().amax(1)
        result[name] = dict(zero=torch.where(peak == 0)[0].tolist(), absmax=peak.tolist(),
                            zero_fraction=(grad == 0).float().mean(1).tolist())
    return result


def write_log(stream, record):
    line = json.dumps(record)
    stream.write(line + '\n')
    stream.flush()
    print(line, flush=True)


def train(net, source, settings, args, folder, *, detector=None, evaluate=None, eval_initial=False, checkpoint_callback=None, validation_scenes=()):
    """Run one stage. A frozen detector supplies proposals for an emitter stage."""
    cfg = dict(halo=0, nnw=True, all_labels=False, loss='focal', w_count=1., aux_mix=0., cand_mix=False,
               image_every=2000, eval_every=2500, log_every=200 if detector is not None else 250, grad_steps=(), checkpoint_steps=(), export_scenes=None)
    cfg.update(settings)
    a = SimpleNamespace(**cfg)
    if a.all_labels and a.cand_mix:
        raise ValueError('all_labels requires the matched emitter objective; cand_mix marginalizes over detector candidates')
    from torch.utils.tensorboard import SummaryWriter
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    (path/'args.json').write_text(json.dumps(args, indent=1))
    opt = make_optimizer(net.parameters(), a.opt, a.lr, cfg.get('wd'))
    sched = make_scheduler(opt, cfg, a.steps)
    monitor = EmitterMonitor(net) if detector is not None else None
    acc, intensities, truth = {}, [], []
    start = time.time()
    if cfg.get('data_seed') is not None: torch.manual_seed(a.data_seed)
    with (path/'log.jsonl').open('w') as log, (path/'eval.jsonl').open('w') as elog, ExitStack() as stage, ExitStack() as hooks:
        writer = stage.enter_context(SummaryWriter(str(path)))
        validation_scene = validation_scenes[0] if validation_scenes else None
        if validation_scene is None and a.eval_every > 0:
            with side_rng(), torch.no_grad():
                torch.manual_seed(VALIDATION_SEED)
                validation_scene = source.batch(a.batch)
        if a.export_scenes:
            directory = Path(a.export_scenes)
            directory.mkdir(parents=True, exist_ok=True)
            from simcode.util.runconfig import locked
            stage.enter_context(locked(directory, 'export', wait=False))
            manifest = str(directory/'stream.json')
            atomic_json(manifest, dict(complete=False))
            if validation_scenes:
                validation = directory/'validation'
                for i, scene in enumerate(validation_scenes):
                    export_scene(validation, i, source, scene, a.halo)
                atomic_json(str(validation/'stream.json'), dict(complete=True, batches=len(validation_scenes)))
        for step in range(a.steps + 1):
            hooks.close()
            checking = step in a.grad_steps
            logging = step % a.log_every == 0 or step == a.steps or checking
            if validation_scene is not None and a.eval_every > 0 and (step % a.eval_every == 0 or step == a.steps):
                with side_rng():
                    metrics = validation_metrics(net, detector, source, validation_scene, a)
                events.scalars(writer, 'validation', metrics, step)
            images = a.image_every > 0 and step % a.image_every == 0
            outputs = watch_outputs(net, hooks) if checking else {}
            with torch.no_grad(): scene = source.batch(a.batch)
            if a.export_scenes: export_scene(a.export_scenes, step, source, scene, a.halo)
            if detector is None:
                loss, rec = detector_batch(net, source, scene, a, logging, writer if images else None, step)
            else:
                c, m, nbr, lgm, features = emitter.proposals(source, scene, detector, net, a.halo, a.all_labels)
                if images:
                    with side_rng():
                        events.emitter_images(writer, dict(scene, gt=source.truth(scene)), c, net, source.column(scene),
                                              scene.get('illum_input'), nbr, step, features)
                if m is None and not (a.aux_mix or a.cand_mix):
                    if checking: write_log(log, dict(step=step, gradients=None, n=0))
                    sched.step()
                    continue
                loss, rec, out, target, tz = emitter.training_objective(
                    a, net, source.column(scene), scene, scene.get('illum_input'), c, m, nbr, lgm, features,
                    lambda z: source.z_px(scene, z), monitor)
                if target is not None:
                    intensities.append(out['I'].detach())
                    truth.append(target['Ig'])
                    rec.update(emitter.z_metrics(out, target['tx'], target['ty'], tz, target['Ig'].sum(1)))
            opt.zero_grad(set_to_none=True)
            if loss is not None and torch.isfinite(loss):
                loss.backward()
                gradients = gradient_record(outputs) if checking else None
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                if monitor: monitor.grad_norm(norm)
                opt.step()
            else:
                gradients = None
                if loss is not None: rec['nonfinite'] = 1
            hooks.close()
            sched.step()
            if monitor:
                for k,v in rec.items(): acc[k] = acc.get(k, 0) + v
                acc['_n'] = acc.get('_n', 0) + 1
            if logging:
                if monitor:
                    row = emitter.log_record(step, start, sched, acc, intensities, truth, **monitor.flush())
                else:
                    row = dict(step=step, t=round(time.time()-start), lr=sched.get_last_lr()[0], **rec,
                               mem_gb=round(torch.cuda.max_memory_allocated()/1e9, 2))
                    if net.illum and not getattr(net, 'shared_frame_ch', 0): row['w_st'] = float(net.stem[0].weight[:, 1:].abs().mean())
                if getattr(net, 'cin_il', None) is not None: row['w_il'] = float(net.cin_il.weight.abs().mean())
                if checking: row['gradients'] = gradients
                events.scalars(writer, 'train', row, step)
                write_log(log, row)
                if monitor: check_emitter_divergence(row)
            if evaluate and a.eval_every > 0 and step % a.eval_every == 0 and (step or eval_initial):
                metrics = evaluate()
                events.scalars(writer, 'heldout', metrics, step)
                write_log(elog, dict(step=step, t=round(time.time()-start), **metrics))
            if step and (step % a.ckpt_every == 0 or step in a.checkpoint_steps):
                save(dict(model=net.state_dict(), args=args, step=step), str(path/f'ckpt_{step}.pt'))
                if checkpoint_callback: checkpoint_callback(net, detector, step)
        if a.export_scenes: atomic_json(manifest, dict(complete=True, batches=a.steps + 1, all_labels=a.all_labels))
    if save(dict(model=net.state_dict(), args=args, step=a.steps), str(path/'final.pt')) is False:
        raise OSError(f'could not save final checkpoint in {path}')
