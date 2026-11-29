"""Optimization, logging, evaluation and checkpoints for labelled windows."""
import json
import math
import os
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch

from simcode.util import training_events as events
from simcode.emitter.monitor import EmitterMonitor
from simcode.io.work import atomic_json
from simcode.simulate.targets import assign, complete_positives, weights
from simcode.training import emitter, losses
from simcode.simulate.scenes import export_scene
from simcode.util.checkpoint import save
from simcode.util.optim import check_emitter_divergence, make_optimizer, make_scheduler


def options(parser):
    parser.add_argument('--image_every', type=int, default=2000, help='TensorBoard image interval (0 disables images)')
    from argparse import SUPPRESS
    for name in ('smoke', 'deterministic', 'all_labels'):
        parser.add_argument('--' + name, action='store_true', default=SUPPRESS)
    parser.add_argument('--grad_steps', type=int, nargs='+', default=SUPPRESS)
    parser.add_argument('--export_scenes', default=SUPPRESS)


def joint_options(parser):
    from argparse import SUPPRESS
    parser.add_argument('--joint_detector', action='store_true', default=SUPPRESS,
                        help='optimize the paired detector on the emitter scene')
    parser.add_argument('--joint_det_lr', type=float, default=SUPPRESS, help='detector learning rate (default: emitter lr)')
    parser.add_argument('--joint_det_weight', type=float, default=SUPPRESS, help='weight of the detector objective (default: 1)')


def seed(value, deterministic=False):
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(value)


def detector_batch(net, source, o, a, logging=True, image_writer=None, step=0, *, pred=None):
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
    parts = {} if pred is not None and logging else None
    if pred is None:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = net(o['frames'], o.get('illum_input'))
    if image_writer is not None:
        events.detector_images(image_writer, dict(o, gt=gt), pred, step)
    if h: pred = {k:v[..., h:-h, h:-h] for k,v in pred.items()}
    if a.loss == 'bce_count':
        loss, det, offset, error, lg = losses.bce_count_loss(pred, label, ign, off, pm, w, a.w_off, a.w_count,
                                                            terms=parts)
    else:
        loss, det, offset, error, lg = losses.loss_of(pred, label, ign, off, pm, w, wmap, a.w_off)
    if not logging: return loss, {}
    with torch.no_grad():
        rec = dict(loss=loss.item(), det=det.item(), off=offset.item(), n_pos=int(pm.sum()),
                   cell_recall=float((lg[pm].sigmoid() > .5).float().mean()),
                   off_rmse_px=float(error.square().mean().sqrt()) if error is not None else float('nan'))
    if parts: rec.update(parts)
    return loss, rec


def emitter_inputs(net, detector, source, scene, a, det_settings):
    pred = emitter.detector_predictions(detector, net, scene, track_grad=det_settings is not None)
    props = emitter.proposals_from_maps(source, scene, net, a.halo, a.all_labels, pred)
    det_loss, metrics = None, {}
    if det_settings is not None:
        det_loss, terms = detector_batch(detector, source, scene, det_settings, pred=pred)
        metrics = {'detector_' + k: v for k, v in terms.items()}
    return props, det_loss, metrics


def joint_objective(loss, rec, det_loss, det_metrics, weight):
    rec['emitter_loss'] = rec.get('loss', 0.)
    rec.setdefault('n', 0)
    if weight:
        weighted = weight * det_loss
        loss = weighted if loss is None else loss + weighted
    rec.update(det_metrics, loss=loss.item() if loss is not None else 0.)
    return loss


def validation_metrics(net, detector, source, scene, a, det_settings=None):
    with events.evaluation(net), events.evaluation(detector) if det_settings is not None else nullcontext():
        if detector is None:
            return detector_batch(net, source, scene, a)[1]
        props, det_loss, det_metrics = emitter_inputs(net, detector, source, scene, a, det_settings)
        loss, metrics, *_ = emitter.training_objective(
            a, net, source.column(scene), scene, scene.get('illum_input'), *props,
            lambda z: source.z_px(scene, z), None)
        if det_loss is None:
            return metrics if loss is not None else dict(n=0)
        joint_objective(loss, metrics, det_loss, det_metrics, a.joint_det_weight)
        metrics['detector_recall'] = emitter.proposal_recall(source, scene, props[0], a.halo)
        return metrics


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


def train(net, source, settings, args, folder, *, detector=None, detector_args=None, evaluate=None, eval_initial=False, checkpoint_callback=None, validation_scenes=()):
    """Run one stage. An emitter stage can also optimize its proposal detector."""
    cfg = dict(joint_detector=False, joint_det_lr=None, joint_det_weight=1., halo=0, nnw=True, all_labels=False, loss='focal', w_count=1., aux_mix=0., cand_mix=False,
               image_every=2000, eval_every=2500, log_every=200 if detector is not None else 250, grad_steps=(), checkpoint_steps=(), export_scenes=None)
    cfg.update(settings)
    a = SimpleNamespace(**cfg)
    if a.all_labels and a.cand_mix:
        raise ValueError('all_labels requires the matched emitter objective; cand_mix marginalizes over detector candidates')
    from torch.utils.tensorboard import SummaryWriter
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    (path/'args.json').write_text(json.dumps(args, indent=1))
    params = list(net.parameters())
    opt_params = params
    det_settings = None
    if a.joint_detector:
        if detector is None or detector_args is None:
            raise ValueError('joint_detector requires an emitter stage with a detector checkpoint')
        det_lr = a.lr if a.joint_det_lr is None else a.joint_det_lr
        if not math.isfinite(det_lr) or det_lr < 0 or not math.isfinite(a.joint_det_weight) or a.joint_det_weight < 0:
            raise ValueError('joint detector learning rate and loss weight must be finite and nonnegative')
        detector.train().requires_grad_(True)
        det_params = list(detector.parameters())
        opt_params = [dict(params=params, lr=a.lr), dict(params=det_params, lr=det_lr)]
        params = params + det_params
        recipe = detector_args.get('config', {}).get('detector', detector_args)
        det_settings = SimpleNamespace(halo=a.halo, all_labels=a.all_labels, nnw=recipe.get('nnw', True),
                                       loss=recipe.get('loss', 'focal'), w_count=recipe.get('w_count', 1.),
                                       w_off=recipe.get('w_off', 1.))
    opt = make_optimizer(opt_params, a.opt, a.lr, cfg.get('wd'))
    sched = make_scheduler(opt, cfg, a.steps)

    def checkpoint(step):
        ck = dict(model=net.state_dict(), args=args, step=step)
        if a.joint_detector:
            ck['detector'] = dict(model=detector.state_dict(), args=detector_args, step=step)
        return ck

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
                    metrics = validation_metrics(net, detector, source, validation_scene, a, det_settings)
                events.scalars(writer, 'validation', metrics, step)
            images = a.image_every > 0 and step % a.image_every == 0
            outputs = watch_outputs(net, hooks) if checking else {}
            with torch.no_grad(): scene = source.batch(a.batch)
            if a.export_scenes: export_scene(a.export_scenes, step, source, scene, a.halo)
            if detector is None:
                loss, rec = detector_batch(net, source, scene, a, logging, writer if images else None, step)
            else:
                props, det_loss, det_metrics = emitter_inputs(net, detector, source, scene, a, det_settings)
                c, m, nbr, lgm, features = props
                if images:
                    with side_rng():
                        events.emitter_images(writer, dict(scene, gt=source.truth(scene)), c, net, source.column(scene),
                                              scene.get('illum_input'), nbr, step, features)
                if m is None and not (a.aux_mix or a.cand_mix or a.joint_detector):
                    if checking: write_log(log, dict(step=step, gradients=None, n=0))
                    sched.step()
                    continue
                loss, rec, out, target, tz = emitter.training_objective(
                    a, net, source.column(scene), scene, scene.get('illum_input'), c, m, nbr, lgm, features,
                    lambda z: source.z_px(scene, z), monitor)
                if det_loss is not None:
                    loss = joint_objective(loss, rec, det_loss, det_metrics, a.joint_det_weight)
                if target is not None:
                    intensities.append(out['I'].detach())
                    truth.append(target['Ig'])
                    rec.update(emitter.z_metrics(out, target['tx'], target['ty'], tz, target['Ig'].sum(1)))
            opt.zero_grad(set_to_none=True)
            if loss is not None and torch.isfinite(loss):
                loss.backward()
                gradients = gradient_record(outputs) if checking else None
                norm = torch.nn.utils.clip_grad_norm_(params, 1.)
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
                if a.joint_detector: row['detector_lr'] = sched.get_last_lr()[1]
                if checking: row['gradients'] = gradients
                events.scalars(writer, 'train', row, step)
                write_log(log, row)
                if monitor: check_emitter_divergence(row)
            if evaluate and a.eval_every > 0 and step % a.eval_every == 0 and (step or eval_initial):
                with events.evaluation(detector) if a.joint_detector else nullcontext():
                    metrics = evaluate()
                events.scalars(writer, 'heldout', metrics, step)
                write_log(elog, dict(step=step, t=round(time.time()-start), **metrics))
            if step and (step % a.ckpt_every == 0 or step in a.checkpoint_steps):
                save(checkpoint(step), str(path/f'ckpt_{step}.pt'))
                if checkpoint_callback:
                    with events.evaluation(detector) if a.joint_detector else nullcontext():
                        checkpoint_callback(net, detector, step)
        if a.export_scenes: atomic_json(manifest, dict(complete=True, batches=a.steps + 1, all_labels=a.all_labels))
    if save(checkpoint(a.steps), str(path/'final.pt')) is False:
        raise OSError(f'could not save final checkpoint in {path}')
