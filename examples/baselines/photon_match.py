"""Measure an existing model on scaled scenes and on its real localizations.

python -m examples.baselines.photon_match simcode/pipeline/configs/1809_2_retrain.py \
    --model m1809 --real /path/to/processing/run --scales .35 .45 .6 1 --dry-run

For patterned acquisitions use the pass-1 chunk directory (includes fitted
background), or its locs_p1_net.hdf5. Use --wrap with the acquisition's
wrap_train.json for non-default instrument presets. Plain acquisitions use
their locs_plain.hdf5. Scales multiply the configured plain median range or
the widefield training brightness. No GT enters the detection statistics.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from simcode.pipeline import acquisition_config

PERCENTILES = [5, 25, 50, 75, 95]


def summarize(phot, bg, pixels):
    if pixels <= 0:
        raise ValueError('positive observation area times frame/window count required')
    def quantiles(v):
        return np.percentile(v, PERCENTILES).tolist() if v is not None and len(v) else None
    return dict(detections=len(phot), pixel_windows=int(pixels), detections_per_px=len(phot)/pixels,
                photons=quantiles(phot), background_per_px_per_frame=quantiles(bg))


def central(intensities):
    positive = np.maximum(intensities, 0)
    tc = (positive * np.arange(6)).sum(1) / positive.sum(1).clip(1e-3)
    return (tc >= 1) & (tc < 4)


def in_region(rows, x, y, w, h):
    return (rows['x'] >= x) & (rows['x'] < x+w) & (rows['y'] >= y) & (rows['y'] < y+h)


def real_chunks(folder, threshold, table=None):
    # Each owned, stride-three start with all six frames inside its chunk is
    # counted once, even when the detector found no emitters in that window.
    phot, bg, pixels, offset = [], [], 0, 0
    paths = sorted(folder.glob('pass1_*.npz'), key=lambda path:int(path.stem.split('_')[-1]))
    for path in paths:
        with np.load(path, allow_pickle=False) as r:
            lo, hi = map(int, r['own'])
            x, y, size = r['crop']
            windows = range(((lo+2)//3)*3, hi-5, 3)
            pixels += len(windows)*int(size)**2
            keep = ((r['wstart'] >= lo) & (r['wstart']+6 <= hi) & (r['p'] >= threshold) &
                    in_region(r, x, y, size, size) & central(r['I']))
            if table is None:
                phot.append(r['phot'][keep])
            else:
                # locs_p1_net rows are the concatenated chunk 'out' rows.
                # Check the join before attaching their fitted backgrounds.
                out = r['out'].astype(bool)
                end = offset + int(out.sum())
                photons = table['photons'][offset:end]
                if (not np.array_equal(table['frame'][offset:end], r['wstart'][out]) or
                    not np.array_equal(photons, r['phot'][out]) or np.any(keep & ~out)):
                    raise ValueError(f'{path}: chunk rows do not match the pass-1 network table')
                phot.append(photons[keep[out]])
                offset = end
            bg.append(r['bg'][keep].mean(1))
    if not phot or (table is not None and offset != len(table['frame'])):
        raise ValueError(f'{folder}: incomplete or missing pass-1 localization chunks')
    return summarize(np.concatenate(phot), np.concatenate(bg), pixels)


def check_model(recorded, requested, plain):
    if isinstance(recorded, dict):
        if recorded.get('files_are_the_models') is False:
            from simcode import config
            model = config.model_set(requested)
            for key in ('detector', 'emitter'):
                used = recorded.get('files', {}).get(key, {}).get('path')
                if not used or Path(used).resolve() != Path(config.resolve(model[key])).resolve():
                    raise ValueError(f'real run used a different {key} checkpoint')
            return
        recorded = recorded.get('name')
    if not recorded or recorded == requested or Path(recorded).resolve() == Path(requested).resolve():
        return
    if not plain:
        from simcode.config import model_set
        if model_set(requested)['name'] == recorded:
            return
    raise ValueError(f'real table model {recorded} differs from {requested}')


def real_table(a, plain):
    if a.real.is_dir() and not plain:
        record = a.real/'run_config.json'
        if record.exists():
            check_model(json.loads(record.read_text()).get('model'), a.model, plain)
        return real_chunks(a.real, a.p_min)
    from simcode.dataset import Dataset
    ds = Dataset.load(str(a.real))
    meta, rows = ds.meta, ds.columns()
    check_model((meta.get('run_config') or {}).get('model') or meta.get('model'), a.model, plain)
    if a.p_min < meta.get('p_min', 0):
        raise ValueError('requested p_min is below the threshold stored in the real table')
    keep = rows['p'] >= a.p_min
    if plain:
        lo, hi = meta['frames']
        h, w = meta['image_size']
        keep &= in_region(rows, 0, 0, w, h)
        pixels = (hi-lo)*h*w
    else:
        if meta.get('tag') != 'est' or meta.get('kind') != 'net':
            raise ValueError('widefield calibration needs the pass-1 network table or pass1 chunk directory')
        if any(a.real.parent.glob('pass1_*.npz')):
            return real_chunks(a.real.parent, a.p_min, table=rows)
        if a.real_windows is None:
            raise ValueError('standalone table needs --real-windows, including empty windows')
        x, y, size = meta['crop']
        keep &= in_region(rows, x, y, size, size) & central(rows['I'])
        pixels = a.real_windows*size**2
    if 'bg' not in rows:
        raise ValueError('real background unavailable: supply the pass-1 chunks beside the table')
    bg = rows['bg'][keep]
    return summarize(rows['photons'][keep], bg.mean(1) if bg.ndim == 2 else bg, pixels)


def widefield(c, a):
    from simcode import config
    from simcode.emitter.train import parser
    from simcode.pipeline.training import T_BASE
    from simcode.processing.inference_fast import Pass1FrontFast
    from simcode.simulate.scenes import sim_scene_source
    from simcode.simulate.batches import TrainingBatches, parse_bnoise
    if a.wrap:
        from simcode.pipeline.run_with_overrides import apply
        apply(json.loads(a.wrap.read_text()))
    model = config.model_set(a.model)
    instrument_psf = config.resolve(model['psf'])
    instrument = Pass1FrontFast(instrument_psf, config.resolve(model['emitter']), config.resolve(model['detector']))
    # The pass-1 emitter recipe samples paper_bright. Both the acquisition and
    # the measuring instrument keep their own supplied PSF.
    opts = parser().parse_args(T_BASE['emitter'][2:] + c['train']['extra']['emitter'].split())
    opts.illum, opts.readout = False, 'free'
    calib = config.resolve(a.calib or c['psf']['file'] or model['psf'])
    gen = TrainingBatches(a.size, a.size, 6, seed=a.seed, calib=[calib], bnoise=parse_bnoise(opts.bnoise),
                          bright_tail=c['train']['bright_tail'])
    source = sim_scene_source(opts, gen, emitter=True)

    def measure(scale):
        gen.photon_scale = scale
        frames = source.batch(a.batch)['frames']
        q = instrument.front.run(frames.flatten(0, 1), list(range(0, 6*a.batch, 6)),
                                 int(640*a.size**2/64**2), streams=False, outs=('I','bg','x','y'))
        rows = {k:v.float().cpu().numpy() for k,v in q['emitters']['h'].items()}
        keep = ((q['lg'].float().sigmoid().cpu().numpy() >= a.p_min) & central(rows['I']) &
                in_region(rows, 0, 0, a.size, a.size))
        return rows['I'][keep].sum(1), rows['bg'][keep].mean(1)
    return measure


def plain_measure(c, a):
    import torch
    from simcode.plain import run, train
    from simcode.emitter.model import uses_psf
    p = dict(c['plain'])
    p['psf'] = [a.calib] if a.calib else p['psf'] or [c['psf']['file']]
    sim = train.make_sim(p, a.size)
    phot = np.array(sim.p['phot'])
    det, head = run.load_model(a.model)
    col = train.Template.of_config(p) if uses_psf(head) else None

    def measure(scale):
        sim.p['phot'] = tuple(scale*phot)
        frames = sim.scene(a.batch)['frames']
        rows = run.localize(det, head, col, frames, torch.arange(a.batch, device=frames.device), a.p_min,
                            dedupe_px=p['run']['dedupe_px'])
        if rows is None:
            return np.empty(0), np.empty(0)
        keep = in_region(rows, 0, 0, a.size, a.size)
        return rows['photons'][keep], rows['bg'][keep]
    return measure


def sweep(scales, batches, pixels, measure, seed_batch):
    for scale in scales:
        samples = []
        for i in range(batches):
            # Shot-noise sampling may use a different number of draws at a new scale.
            seed_batch(i)
            samples.append(measure(scale))
        yield dict(scale=scale, **summarize(*(np.concatenate(v) for v in zip(*samples)), pixels))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--model', required=True)
    parser.add_argument('--real', type=Path, required=True)
    parser.add_argument('--scales', type=float, nargs='+', required=True)
    parser.add_argument('--p-min', type=float)
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--batches', type=int, default=16)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--seed', type=int, default=31415)
    parser.add_argument('--wrap', type=Path)
    parser.add_argument('--calib', help='acquisition simulation PSF')
    parser.add_argument('--real-windows', type=int)
    parser.add_argument('--dry-run', action='store_true')
    a = parser.parse_args(argv)
    c = acquisition_config.load(a.config)
    if c['setup'] not in ('plain','widefield'):
        parser.error('expected a plain or widefield training scene source')
    plain = c['setup'] == 'plain'
    if a.p_min is None:
        a.p_min = c['plain']['run']['p_min'] if plain else .63
    if min(a.size, a.batch, a.batches) <= 0 or not all(np.isfinite(s) and s > 0 for s in a.scales):
        parser.error('scales and budgets must be finite and positive')
    if not (0 if plain else .3) <= a.p_min <= 1:
        parser.error('threshold outside the instrument candidate range')
    pixels = a.size**2 * a.batch * a.batches
    print(json.dumps(dict(setup=c['setup'], model=a.model, real=str(a.real), scales=a.scales,
                          unit='centre frame' if plain else '6-frame window', batches=a.batches,
                          batch_size=a.batch, pixel_windows_per_scale=pixels, p_min=a.p_min,
                          percentiles=PERCENTILES, bright_tail=None if plain else c['train']['bright_tail'])))
    if a.dry_run:
        return
    print(json.dumps(dict(real=real_table(a, plain))))
    import torch
    torch.manual_seed(a.seed)
    measure = (plain_measure if plain else widefield)(c, a)
    with torch.inference_mode():
        for result in sweep(a.scales, a.batches, pixels, measure, lambda i: torch.manual_seed(a.seed+i)):
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
