"""TensorBoard diagnostics shared by the detector and emitter trainers."""
from contextlib import contextmanager
from numbers import Real

import torch


@contextmanager
def evaluation(model):
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


def scalars(writer, group, values, step):
    for key, value in values.items():
        tag = f'{group}/{key}'
        if isinstance(value, dict):
            scalars(writer, tag, value, step)
        elif isinstance(value, (list, tuple)):
            # The detector reports recall as (fraction, number of targets).
            names = ('fraction', 'count') if group.endswith('/recall') else range(len(value))
            scalars(writer, tag, dict(zip(names, value)), step)
        elif isinstance(value, Real) and key != 'step':
            writer.add_scalar(tag, value, step)


def _levels(image, lo=None, hi=None):
    image = image.detach().float().cpu().nan_to_num()
    if lo is None:
        lo = image.min()
    if hi is None:
        hi = image.max()
    return ((image - lo) / max(float(hi - lo), 1e-8)).clamp(0, 1)


@torch.no_grad()
def overview(writer, batch, candidates, step):
    """Plot the first window at 6× scale, preserving subpixel marker positions."""
    from PIL import Image, ImageDraw
    import numpy as np

    frames = batch['frames'][0].detach().float().cpu()
    for i, frame in enumerate(frames):
        writer.add_image(f'train/input/frame_{i+1}', _levels(frame), step, dataformats='HW')
    base = _levels(frames.sum(0))
    height, width = base.shape
    scale = 6
    image = Image.fromarray((base.numpy() * 255).astype('uint8')).convert('RGB')
    image = image.resize((width * scale, height * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    gt = batch['gt']
    active = (gt['fov'] == 0) & (gt['onf'].sum(1) > 0) & (gt['phot'].sum(1) > 0)
    keep = (candidates['b'] == 0) & (candidates['logit'] >= 0)
    for data, mask, truth in ((gt, active, True), (candidates, keep, False)):
        coords = torch.stack([data['x'][mask], data['y'][mask]], -1).cpu().tolist()
        for x, y in coords:
            x, y = (x + .5) * scale, (y + .5) * scale
            if truth:
                draw.ellipse((x-5, y-5, x+5, y+5), outline='#00ffff', width=2)
            else:
                draw.line((x-3, y, x+3, y), fill='#ff489c', width=2)
                draw.line((x, y-3, x, y+3), fill='#ff489c', width=2)
    writer.add_image('train/overview/truth_cyan_detections_magenta', np.array(image), step, dataformats='HWC')


@torch.no_grad()
def detector_images(writer, batch, out, step):
    from simcode.detector.select import select_points
    first = {key: value[:1] for key, value in out.items()}
    overview(writer, batch, select_points(first, p_min=.5), step)
    maps = {'probability': out['logit'][0].sigmoid(), 'sigma_px': out['log_sig'][0].exp()}
    for axis, delta in zip('xy', out['dxy'][0]):
        maps[f'd{axis}_px'] = _levels(delta, -1.5, 1.5)
    for name, values in maps.items():
        image = _levels(values) if name == 'sigma_px' else values
        writer.add_image(f'train/detector/{name}', image.detach().float().cpu(), step, dataformats='HW')


@torch.no_grad()
def emitter_images(writer, batch, candidates, head, col, illum, nbr, step, det_features=None):
    from simcode.emitter.model import apply_to_candidates
    overview(writer, batch, candidates, step)
    keep = (candidates['b'] == 0) & (candidates['logit'] >= 0)
    if not keep.any():
        return
    b, iy, ix, x, y = (candidates[k][keep] for k in ('b','iy','ix','x','y'))
    with evaluation(head):
        out = apply_to_candidates(head, col, batch['frames'][:1], illum[:1] if illum is not None else None,
                                  b, iy, ix, x, y, nbr[:1], candidates['logit'][keep].sigmoid(),
                                  det_features=det_features[:1] if det_features is not None else None)
    L, C = out['L'], out['C']
    cov = L @ L.transpose(1, 2) + C @ C.transpose(1, 2)
    maps = {'dx_px': out['x'] - ix, 'dy_px': out['y'] - iy, 'z_px': out['z'],
            'sigma_x_px': out['lsxy'][:,0].exp(), 'sigma_y_px': out['lsxy'][:,1].exp(),
            'sigma_z_given_xy_px': out['lsz'].exp(), 'dz_dx': out['bz'][:,0], 'dz_dy': out['bz'][:,1]}
    for t in range(out['I'].shape[1]):
        maps[f'photons/frame_{t+1}'] = out['I'][:,t]
        maps[f'background/frame_{t+1}'] = out['bg'][:,t]
        maps[f'sigma_I/frame_{t+1}'] = cov[:,t,t].clamp_min(0).sqrt()
        for axis, component in zip('xy', C[:,t].unbind(-1)):
            maps[f'coupling_{axis}/frame_{t+1}'] = component
        for j in range(t):
            maps[f'intensity_covariance/{j+1}_{t+1}'] = cov[:,j,t]
    ix, iy = ix.cpu(), iy.cpu()
    shape = batch['frames'].shape[-2:]
    for name, values in maps.items():
        # Zero is reserved for background. A mid-gray offset represents zero px.
        levels = _levels(values, -2, 2) if name in ('dx_px','dy_px') else _levels(values)
        image = torch.zeros(shape)
        image[iy, ix] = .1 + .9 * levels
        writer.add_image('train/emitter/' + name, image, step, dataformats='HW')
