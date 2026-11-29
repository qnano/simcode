"""
Expert entry point of the SIMCODE v2 pipeline (same flags and file layout as the development pipeline; the user-facing CLI
is `python -m simcode.run`, which calls this module's stages with the production defaults).

  pass1    detector + per-candidate head: network per-frame intensities with covariance, per-frame bg,
           pattern-free position prior; candidates p >= cand_pmin are stored         (simcode/processing/pass1_inference.py, inference_fast.py)
  pattern  pattern k, per-step phases, depth, relative intensities and the per-angle phase drift eps(t), from the pass-1
           network intensities alone, with the per-orientation intensity map over the field of view, and the brightness noise c
           of the solve on the same clean emitter-windows
           (simcode/processing/pattern_estimation.py; stored in pattern_est.pt, used by every solve of the run)
  pass1_solve  the explicit intensity-domain pattern solve of the pass-1 rows (pass2_est_<f0>.npz, table tag est)
  pass2    the pattern-aware pass 2 (pass-2 detector + emitter network fed the estimated pattern, then the same solve;
           pass2_est2_<f0>.npz, table tag est2: the solve's columns and the pass-2 network's own (x_net, y_net, sx_net, sy_net,
           z_net, ...)). A V1Net model with --v1net_det_pass2 (2026-11-28, optional, default off): a pass-2 sub-run in <out>/pass2det
           (pass 1 there = the pattern-aware detection network fed this run's pattern_est.pt + the model's joint intensity solve on
           the base network's maps at the pass-2 positions, its own pattern re-estimate and pattern solve); pass2_est2_<f0>.npz = its
           solve, p1_row = the linked pass-1 candidate of the same window (1 px, -1 = a pass-2-only detection)
The stages run in this order (--stages, default all); each uses the files of the earlier ones (pattern_est.pt: the pattern of
pass1_solve and pass2).
Only the camera maps and the PSF are taken from --calib (in-situ calibration json).
Output region --crop x0,y0,size (px): default the region of the run's pass-1 files if they exist, else the whole frame
(square sensors; otherwise the largest top-left square).

Code path: the fast front-ends (simcode/processing/inference_fast.py: queued detector -> head batching, 2 CUDA streams) and the
fast solve (simcode/solve/solve_fast.py, torch.compile of its LM step when available); the reference implementations
(pass1_inference.py, processing/pass2_inference.py, solve/solve.solve_emitters) are the test oracle only (tests/test_fast_paths.py).

Chunks are the units of the shared work driver (simcode/io/work.py): a finished chunk is skipped (--redo 1 repeats it),
every output is written atomically (a killed run leaves no truncated chunk file), the free disk space is checked before a
chunk starts (--min_free_gb), and each chunk leaves a small record (pass1_<f0>.json ...) from which runtime.json is merged.
With --claim 1 several copies of the same command (one per GPU, python -m simcode.io.launch) share the chunks of the
pass-1 and pass-2 stages; the pattern stage then runs in one of them, after all pass-1 chunks exist.

usage: python -m simcode.processing.run_uncalibrated --movie <tif> --calib <calib.json> --out <dir>
       [--stages pass1,pattern,pass1_solve,pass2] [--crop x0,y0,size] [--nframes N] [--chunk 6000] [--claim 1]
Outputs in --out: pass1_<f0>.npz, pattern_est.pt / pattern_est.json, pass2_<tag>_<f0>.npz, runtime.json, log.txt
"""
import argparse, glob, json, os, time
import numpy as np, torch
from simcode import config


COMPILE = 'auto'          # torch.compile of the solve's LM step when available (simcode/util/compile.py)
COMPILE_EMITTER = 'auto'  # torch.compile of the emitter-network path when available (2026-11-20; 'off' = the earlier eager path)
EMITTER_PRECISION = 'bf16'


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--movie', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stages', default='pass1,pattern,pass1_solve,pass2')
    ap.add_argument('--crop', default='')
    ap.add_argument('--margin', type=int, default=5)
    ap.add_argument('--chunk', type=int, default=6000)
    ap.add_argument('--nframes', type=int, default=0)
    ap.add_argument('--nn_min', type=float, default=3.0)
    ap.add_argument('--min_phot', type=float, default=300.0, help='window-photon cut of the clean emitter-windows of the pattern estimation, in '
                    'model photons (the PSF-model total of the detector / emitter models); applied as min_phot x the photon scale of the rows '
                    '(--phot_scale: 1 for those models, V1_PHOT_RATIO for detected photon labels)')
    ap.add_argument('--phot_scale', type=float, default=0.0, help='photon convention of the pass-1 rows relative to model photons (the pattern '
                    'estimation scales its photon constants and --min_phot with it); 0 = auto: 1, or processing/v1net_front.V1_PHOT_RATIO (detected / '
                    'model photons) for detected labels')
    # deprecated (2026-11-19): the pattern stage always estimates the per-orientation intensity map (pattern_estimation.estimate_relmap);
    # 1 = that, 0 is ignored with a warning
    ap.add_argument('--intensity_map', type=int, default=1, choices=(0, 1))
    ap.add_argument('--redo', type=int, default=0)
    ap.add_argument('--claim', type=int, default=0)     # 1: claim each chunk (several workers on one output directory); no prefetch then
    ap.add_argument('--min_free_gb', type=float, default=2.0)   # a chunk is not started with less free space on the output file system
    ap.add_argument('--emitter', default=config.EMITTER)         # pass-1 networks and their solve calibration
    ap.add_argument('--detector', default=config.DETECTOR)
    ap.add_argument('--cal', default=config.CAL_SIM)
    # stage pass2 (simcode/processing/pass2_inference.py): pass 2 with the pattern-aware networks (pass-2 detector + emitter network
    # fed the estimated pattern) and the explicit solve -> pass2_est2_<f0>.npz (solve + network columns)
    ap.add_argument('--detector_pass2', default=config.DETECTOR_PASS2)
    ap.add_argument('--emitter_pass2', default=config.EMITTER_PASS2)
    ap.add_argument('--cal_pass2', default=config.CAL_SIM_PASS2)
    ap.add_argument('--chunk_list', default='')         # explicit chunk starts, e.g. '12000,60000' (default: all)
    ap.add_argument('--det_batch', type=int, default=64)
    ap.add_argument('--emitter_batch', type=int, default=4096)     # 2026-11-20: 4096 (was 1024; bit-identical outputs on the RTX 3090, out/speed_v4)
    ap.add_argument('--solve_batch', type=int, default=16384)
    # inference options of the fast fronts (2026-11-20, speed-tune; processing/inference_fast.py module doc 'options')
    ap.add_argument('--compile_emitter', default=COMPILE_EMITTER, choices=('auto', 'on', 'off'),
                    help='torch.compile of the emitter-network path (auto: when torch.compile works here, else eager; off: the eager path)')
    ap.add_argument('--compile_mode', default='default', help="torch.compile mode of the compiled pieces ('default', 'reduce-overhead', "
                    "'max-autotune-no-cudagraphs', ...)")
    ap.add_argument('--emitter_precision', default=EMITTER_PRECISION, choices=('bf16', 'fp16', 'tf32', 'fp32'),
                    help='precision of the emitter-network trunk: bf16 = autocast as trained (default); fp16 autocast, tf32 or fp32 '
                    'opt-in (fp32 / tf32 are slower)')
    # a V1NetI model (simcode/v1net; processing/v1net_front.py) instead of the detector + emitter networks of pass 1; it has no pass 2
    ap.add_argument('--v1net', default='', help='weights (v1net.pt, its v1net.json next to it) of a V1NetI model: pass 1 with it; pass 2 = its pass-1 solve')
    ap.add_argument('--v1net_rule', default='', help='detection rule of --v1net pass 1 (simcode.v1net.decode_rules): a name or a json {"rule": name, kwargs}; default merge, "v1" = the previous rule')
    ap.add_argument('--v1net_meta', default='', help='the v1net.json of --v1net if not next to the weights')
    ap.add_argument('--v1net_pass2', default='', help='weights of the pass-2 model (stage p2: the intensity net with the illumination input) of a V1NetI model; '
                    'without it pass 2 = the pass-1 solve')
    ap.add_argument('--v1net_pass2_meta', default='')
    ap.add_argument('--v1net_sigma_scale', default='', help='json of the per-photon-bin sigma rescale of a V1NetI model (model.json key '
                    'v1net_sigma_scale; simcode/v1net/sigma_scale.py), applied to the network sigmas at inference')
    ap.add_argument('--v1net_int', default='', help='json of another per-frame intensity read-out at the V1NetI detections (model.json key '
                    'v1net_int; processing/v1net_alt_front.py: network B, the joint intensity fit, jfit fractions x B total); default the V1NetI head')
    ap.add_argument('--cov_scale_fit', type=int, default=0, choices=(0, 1), help='pattern stage: fit the covariance scale a of the network '
                    'intensity covariance together with the brightness noise c (Sigma = a^2 Sigma_net + c^2 diag(mu^2); '
                    'solve/brightness_noise_fit.estimate_scale; pattern_est.pt cov_scale, used by every solve); 0 = c only (default)')
    ap.add_argument('--v1net_batch', type=int, default=16, help='6-frame windows per network batch (--v1net)')
    ap.add_argument('--pattern_frames', default='', help='frame-to-angle assignment in a 6-frame cycle, e.g. "0,2,4;1,3,5" or "[[0,2,4],[1,3,5]]" (default: [[0,1,2],[3,4,5]])')
    ap.add_argument('--per_step_drift', type=int, default=0, choices=(0, 1), help='1: estimate per-step piezo phase drift dphi [6,K] with spatial split-half EB shrinkage')
    ap.add_argument('--allow_neg_trough', type=int, default=-1, help='1: allow negative trough frames in pattern estimation (per-angle sum > 0); 0: require all I > 0; -1: auto from v1net_int json')
    ap.add_argument('--v1net_det_pass2', default='', help='json of the pass 2 with a pattern-aware detection network (model.json key '
                    'v1net_det_pass2; a V1Net model with v1net_int mode jsolve): {"v1net": weights (stage p2det), "sigma_scale": its '
                    'sigma rescale (optional), "prior": "base" (default: the base network\'s pattern-free position prior) | "net" '
                    '(the pass-2 network\'s own), "relmap": false}; default off (pass 2 = the pass-1 solve)')
    ap.add_argument('--compile_detector', default='off', choices=('auto', 'on', 'off'), help='torch.compile of the detectors')
    return ap


def front_options(a):
    """the QueuedFront inference options of the parsed arguments"""
    return dict(compile_emitter=a.compile_emitter, compile_mode=a.compile_mode, precision=a.emitter_precision,
                compile_detector=a.compile_detector)


class _SolveRows:
    """Columns read by the pass-1 pattern solve; the file also stores phot_t (another copy of I), bg and diagnostics."""
    def __init__(self, out):
        self.out = out

    def read(self, f0):
        with np.load(f'{self.out}/pass1_{f0}.npz') as rows:
            keys = ('X0', 'Y0', 'out', 'wstart', 'frame', 'p', 'phot', 'I', 'L', 'C', 'x', 'y',
                    'sx', 'sy', 'x_det', 'y_det', 'z', 'sz', 'bzx', 'bzy')
            if 'cov_xyz' in rows:
                keys += ('cov_xyz',)
            return {k: rows[k] for k in keys}


def _solve_chunks(units, chunks):
    """(2026-11-21) Read the next input during the current solve, with the same one-chunk lookahead as the movie."""
    from simcode.io.movie import Prefetch
    reader = _SolveRows(units.out)
    if not units.use_claim:
        reader = Prefetch(reader, [(k,) for k in chunks if not units.done(k) and not units.failed(k)])
    try:
        for f0 in units.todo(chunks):
            yield f0, reader.read(f0)
    finally:
        if not units.use_claim: reader.close()


def photon_scale(a):
    """Conversion for the active pass-1 intensity readout, including pattern-only reruns."""
    if a.phot_scale:
        return a.phot_scale
    if not a.v1net:
        return 1.
    from pathlib import Path
    from simcode.v1net.infer import metadata_path
    from simcode.processing.v1net_front import V1_PHOT_RATIO
    if a.v1net_int:
        from simcode.processing.v1net_alt_front import alt_config
        alt = alt_config(config.resolve(a.v1net_int))
        if alt['mode'] == 'jfit':
            return V1_PHOT_RATIO
        net = 'jsolve' if alt['mode'] == 'jsolve' else 'pint'
        meta = Path(alt[net]).with_name(net + '.json')
        default = 'detected'
    else:
        meta = Path(metadata_path(config.resolve(a.v1net), config.resolve(a.v1net_meta)))
        default = 'model'
    label = json.loads(meta.read_text()).get('photon_label', default)
    return {'model': 1., 'detected': V1_PHOT_RATIO}[label]


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.intensity_map == 0:
        import warnings
        warnings.warn('--intensity_map 0 is deprecated and ignored: the pattern stage always estimates the per-orientation intensity '
                      'map (2026-11-19)', stacklevel=2)
    from simcode.util.proctitle import set_title; set_title('pipeline')     # recognizable name in nvidia-smi / ps
    for k in ('calib', 'emitter', 'detector', 'cal', 'detector_pass2', 'emitter_pass2', 'cal_pass2', 'v1net', 'v1net_meta', 'v1net_pass2', 'v1net_pass2_meta', 'v1net_sigma_scale', 'v1net_int', 'v1net_det_pass2'):
        setattr(a, k, config.resolve(getattr(a, k)))
    a.phot_scale = photon_scale(a)
    a.movie = os.path.abspath(os.path.expanduser(a.movie))
    from simcode.io.movie import open_movie
    os.makedirs(a.out, exist_ok=True)
    movie = open_movie(a.movie)
    try:
        with open(f'{a.out}/log.txt', 'a') as log:
            _run_stages(a, movie, log)
    finally:
        if hasattr(movie, 'close'):
            movie.close()


def _run_stages(a, movie, log):
    from simcode.processing.common import load_calib, load_pass1_rows, chunk_read_plan
    from simcode.io.movie import Prefetch
    from simcode.io.work import Units, atomic_json, atomic_torch_save
    rt_path = f'{a.out}/runtime.json'
    RT = json.load(open(rt_path)) if os.path.exists(rt_path) else {}
    def say(*s):
        msg = ' '.join(str(v) for v in s); print(msg, flush=True); log.write(msg + '\n'); log.flush()
    units = lambda stage: Units(a.out, stage, claim=a.claim, redo=a.redo, min_free_gb=a.min_free_gb, log=say)
    def save_rt(stage=None, U=None):
        """runtime.json = the set-up entries of this process + the per-chunk records of the stage (merged, never overwritten by
        another worker's partial view)"""
        if U is not None: RT.setdefault(stage, {}).update({str(k): v for k, v in U.records(chunks).items()})
        atomic_json(rt_path, RT, indent=1)
    if a.crop: crop = tuple(int(v) for v in a.crop.split(','))
    elif glob.glob(f'{a.out}/pass1_*.npz'):
        from simcode.table import run_crop
        crop = tuple(int(v) for v in run_crop(a.out))                       # the region of the run's pass-1 files
    else:
        crop = (0, 0, int(min(movie.shape)))                                 # the whole frame
    nf = min(movie.n, a.nframes) if a.nframes else movie.n
    chunks = list(range(0, nf, a.chunk))
    if a.chunk_list: chunks = [int(v) for v in a.chunk_list.split(',')]
    t0 = time.time(); cal = load_calib(a.calib); RT['setup_psf_s'] = time.time() - t0
    say(f'movie {a.movie}: {movie.n} frames ({len(movie.parts)} parts), processing {nf} in {len(chunks)} chunks')
    stages = a.stages.split(',')
    bad = set(stages) - {'pass1', 'pattern', 'pass1_solve', 'pass2'}
    if bad: raise SystemExit(f'unknown stages {sorted(bad)} (pass1, pattern, pass1_solve, pass2)')
    prefetch = not a.claim                       # the next chunk's frames are read in a background thread (io/movie.Prefetch)

    if 'pass1' in stages:
        t0 = time.time()
        if a.v1net:
            from simcode.processing.v1net_front import V1Front
            det2 = getattr(a, 'det_pass2_run', None)       # the pass-2 sub-run of --v1net_det_pass2 (pass 1 there = pass 2)
            if det2:
                from simcode.processing.v1net_alt_front import V1AltFront
                p1 = V1AltFront(det2['v1net'], a.v1net_int, None, rule=a.v1net_rule, sigma_scale=det2.get('sigma_scale') or None, pass2=True,
                                det_prior=det2.get('prior', 'base'), base_sigma_scale=a.v1net_sigma_scale or None,
                                illum_relmap=bool(det2.get('relmap', False)))
                p1_pattern = torch.load(det2['pattern'], weights_only=False)
                say(f'pass1 (pass 2, pattern-aware detection network): {json.dumps(det2)}; intensities {json.dumps(p1.cfg)}')
            elif a.v1net_int:
                from simcode.processing.v1net_alt_front import V1AltFront
                p1 = V1AltFront(a.v1net, a.v1net_int, a.v1net_meta or None, rule=a.v1net_rule, sigma_scale=a.v1net_sigma_scale or None)
                say(f'pass1: per-frame intensities from {a.v1net_int}: {json.dumps(p1.cfg)}')
            else:
                p1 = V1Front(a.v1net, a.v1net_meta or None, rule=a.v1net_rule, sigma_scale=a.v1net_sigma_scale or None)
            RT['networks_pass1'] = dict(v1net=a.v1net, cal=a.cal, rule=a.v1net_rule or 'default', sigma_scale=a.v1net_sigma_scale or None,
                                        intensities=(p1.cfg if a.v1net_int else 'v1net head'),
                                        phot_scale=a.phot_scale, **({'det_pass2': det2} if det2 else {}))
            RT['fast'] = dict(v1net_batch=a.v1net_batch, solve_batch=a.solve_batch)
        else:
            from simcode.processing.inference_fast import Pass1FrontFast
            p1 = Pass1FrontFast(a.calib, emitter=a.emitter, detector=a.detector, **front_options(a))
            RT['networks_pass1'] = dict(emitter=a.emitter, detector=a.detector, cal=a.cal)
            RT['fast'] = dict(compile=COMPILE, det_batch=a.det_batch, emitter_batch=a.emitter_batch, solve_batch=a.solve_batch,
                              **front_options(a), emitter_compiled=p1.front.compiled)
        torch.cuda.synchronize(); RT['setup_nets_s'] = time.time() - t0
        RT.setdefault('pass1', {})
        U = units('pass1')
        mv1 = movie
        if prefetch:
            mv1 = Prefetch(movie, chunk_read_plan(movie, [f0 for f0 in chunks if not U.done(f0)], a.chunk, nf, crop, a.margin))
        for f0 in U.todo(chunks):
            tm = {}; t0 = time.time()
            if a.v1net:
                R, info = p1.run_chunk(mv1, cal, f0, min(f0 + a.chunk, nf), crop=crop, margin=a.margin, timing=tm, batch=a.v1net_batch,
                                       **({'pattern': p1_pattern} if det2 else {}))
            else:
                R, info = p1.run_chunk(mv1, cal, f0, min(f0 + a.chunk, nf), crop=crop, margin=a.margin, timing=tm,
                                       det_batch=a.det_batch, emitter_batch=a.emitter_batch)
            tm['total'] = time.time() - t0
            U.save(f0, **R, X0=info['X0'], Y0=info['Y0'], S=info['S'], own=np.array(info['own']),
                   loaded=np.array(info['loaded']), crop=np.array(crop))
            U.record(f0, dict(tm, n_det=int(len(R['x'])), n_out=int(R['out'].sum()), frames=int(min(f0 + a.chunk, nf) - f0)))
            if getattr(p1, 'stats', None) is not None: RT['v1net_int_stats'] = dict(p1.stats)
            save_rt('pass1', U)
            say(f'pass1 f0={f0}: {len(R["x"])} detections, {int(R["out"].sum())} localizations; ' +
                ' '.join(f'{k} {v:.1f}s' for k, v in tm.items()))
        if prefetch: mv1.close()

    if 'pattern' in stages:
        # one unit: with --claim 1 only one worker estimates the pattern (the others wait for pattern_est.pt); without
        # claiming the stage always runs when it is requested (as before)
        UP = Units(a.out, 'pattern', pattern='pattern_est.pt', claim=a.claim, redo=not a.claim, log=say)
        for _ in UP.todo(['']):
            from simcode.processing.pattern_estimation import estimate_pattern
            t0 = time.time()
            # the constant prior-position bias of the head (cal 'prior_off', px) is removed before the pattern estimation too;
            # otherwise the estimated phases absorb it and it reappears in the final positions
            po = json.load(open(a.cal)).get('prior_off')
            R = load_pass1_rows(a.out, chunks, crop, po)
            if po is not None: say(f'pattern: prior_off {po} px removed from the pass-1 priors')
            t_load = time.time() - t0
            t0 = time.time()
            if a.phot_scale != 1.0: say(f'pattern: rows in a photon convention {a.phot_scale:.3f} x model photons: min_phot {a.min_phot:g} -> '
                                        f'{a.min_phot * a.phot_scale:g}, photon weight cap / bins scaled alike')
            allow_neg = (a.allow_neg_trough == 1)
            if a.allow_neg_trough < 0 and a.v1net_int:
                try:
                    allow_neg = bool(json.load(open(a.v1net_int)).get('allow_neg_trough', False))
                except Exception:
                    allow_neg = False
            if allow_neg:
                say('pattern: allow_neg_trough=True (unbiased per-angle sum > 0 selection)')
            P, info, clean = estimate_pattern(R, movie.shape, nn_min=a.nn_min, min_phot=a.min_phot * a.phot_scale, verbose=say, clean_rows=True,
                                              phot_scale=a.phot_scale, allow_neg_trough=allow_neg,
                                              per_step_drift=bool(a.per_step_drift),
                                              pattern_frames=(a.pattern_frames or None))
            t_pat = time.time() - t0; t0 = time.time()
            # the dataset's brightness noise c on the same clean emitter-windows (pattern_estimation step 6); every solve of the
            # run (pass 1, pass 2) uses it (solve.pattern_cal)
            from simcode.processing.pattern_estimation import estimate_brightness_noise
            c, binfo = estimate_brightness_noise(a.out, R, clean, P, a.cal, verbose=say, fit_scale=bool(a.cov_scale_fit))
            P['cmult'] = float(c); info['brightness_noise'] = binfo
            RT['pattern'] = dict(load_s=t_load, estimate_s=t_pat, brightness_noise_s=time.time() - t0, cmult=float(c))
            if a.cov_scale_fit:
                P['cov_scale'] = float(binfo['cov_scale']); RT['pattern']['cov_scale'] = P['cov_scale']
            atomic_json(f'{a.out}/pattern_est.json', info, indent=1, default=float)
            atomic_torch_save(P, f'{a.out}/pattern_est.pt')
            save_rt(); say(f'pattern estimation {RT["pattern"]["estimate_s"]:.1f}s -> {a.out}/pattern_est.pt')

    if 'pass1_solve' in stages:
        # the pattern solve of the pass-1 rows (pass2_est)
        pats = [('est', f'{a.out}/pattern_est.pt')]
        for tag, pf in pats:
            Pt = torch.load(pf)
            from simcode.solve.solve import pattern_cal
            scal1 = pattern_cal(a.cal, Pt)                 # the model's calibration + the run's brightness noise c
            RT.setdefault(f'pass2_{tag}', {})
            U = units(f'pass2_{tag}')
            for f0, L in _solve_chunks(U, chunks):
                info = dict(X0=int(L['X0']), Y0=int(L['Y0']))
                tm = {}; t0 = time.time()
                from simcode.processing.inference_fast import run_chunk_pattern_solve_fast
                O = run_chunk_pattern_solve_fast(L, info, Pt, scal1, timing=tm, solve_batch=a.solve_batch, compile=COMPILE)
                tm['total'] = time.time() - t0
                U.save(f0, **O, pattern=pf)
                U.record(f0, tm); save_rt(f'pass2_{tag}', U)
                say(f'pass2 [{tag}] f0={f0}: ' + ' '.join(f'{k} {v:.1f}s' for k, v in tm.items()))
    if 'pass2' in stages and a.v1net and getattr(a, 'v1net_det_pass2', ''):
        _det_pass2(a, movie, chunks, crop, units, RT, save_rt, say)
    elif 'pass2' in stages and a.v1net and a.v1net_pass2:
        # pass 2 of a V1NetI model: the pass-1 intensity net with the estimated pattern's illumination as input (stage p2, base frozen: the same
        # detections and positions as pass 1, new per-frame intensities + sigmas), then the same explicit pattern solve
        from simcode.processing.v1net_front import V1Front
        from simcode.processing.inference_fast import run_chunk_pattern_solve_fast
        from simcode.solve.solve import pattern_cal
        p2 = V1Front(a.v1net_pass2, a.v1net_pass2_meta or None, pass2=True, rule=a.v1net_rule, sigma_scale=a.v1net_sigma_scale or None)
        pf = f'{a.out}/pattern_est.pt'; Pt = torch.load(pf)
        RT['networks_pass2'] = dict(v1net=a.v1net_pass2, cal=a.cal_pass2 or a.cal)
        scal2 = pattern_cal(a.cal_pass2 or a.cal, Pt)
        RT.setdefault('pass2_est2', {})
        U = units('pass2_est2')
        mv2 = movie
        if prefetch:
            mv2 = Prefetch(movie, chunk_read_plan(movie, [f0 for f0 in chunks if not U.done(f0)], a.chunk, nf, crop, a.margin))
        for f0 in U.todo(chunks):
            tm = {}; t0 = time.time()
            R, info = p2.run_chunk(mv2, cal, f0, min(f0 + a.chunk, nf), crop=crop, margin=a.margin, timing=tm, batch=a.v1net_batch, pattern=Pt)
            with np.load(f'{a.out}/pass1_{f0}.npz') as P1:      # base frozen: the detections are those of pass 1, row for row
                if len(P1['x']) != len(R['x']) or not np.allclose(P1['x'], R['x'], atol=1e-2) or not np.array_equal(P1['wstart'], R['wstart']):
                    raise RuntimeError(f'v1net pass 2, chunk {f0}: the detections differ from pass 1 (the pass-2 model must have the pass-1 base)')
            O = run_chunk_pattern_solve_fast(R, info, Pt, scal2, timing=tm, solve_batch=a.solve_batch, compile=COMPILE)
            O['p1_row'] = np.flatnonzero(R['out']).astype(np.int64)
            tm['total'] = time.time() - t0
            U.save(f0, **O, pattern=pf); U.record(f0, tm); save_rt('pass2_est2', U)
            say(f'pass2 [est2] f0={f0}: v1net pass 2, {len(O["x_hy0"])} localizations; ' + ' '.join(f'{k} {v:.1f}s' for k, v in tm.items()))
        if prefetch: mv2.close()
    elif 'pass2' in stages and a.v1net:
        # a V1NetI model without a pass-2 model: the 'pass 2' files (tag est2, the result tables) are the pass-1 solve (tag est) with p1_row = the
        # row itself (the i-th 'out' row of pass1_<f0>.npz), so that the tables, Dataset.from_run and the selection work as for the other models
        Pt = f'{a.out}/pattern_est.pt'
        RT.setdefault('pass2_est2', {})
        U = units('pass2_est2')
        for f0 in U.todo(chunks):
            with np.load(f'{a.out}/pass2_est_{f0}.npz') as E, np.load(f'{a.out}/pass1_{f0}.npz') as P1:
                O = {k: E[k] for k in E.files if k != 'pattern'}
                O['p1_row'] = np.flatnonzero(P1['out'].astype(bool)).astype(np.int64)
            assert len(O['p1_row']) == len(O['x_hy0'])
            U.save(f0, **O, pattern=Pt); U.record(f0, {}); save_rt('pass2_est2', U)
            say(f'pass2 [est2] f0={f0}: v1net model, the pass-1 solve ({len(O["x_hy0"])} localizations)')
    elif 'pass2' in stages:
        from simcode.processing.inference_fast import Pass2FrontFast
        t0 = time.time()
        p2 = Pass2FrontFast(a.calib, emitter=a.emitter_pass2, detector=a.detector_pass2, compile=COMPILE, **front_options(a))
        torch.cuda.synchronize(); RT['setup_p2_s'] = time.time() - t0
        RT['networks_pass2'] = dict(detector=a.detector_pass2, emitter=a.emitter_pass2, cal=a.cal_pass2)
        pats = [('est2', f'{a.out}/pattern_est.pt')]
        for tag, pf in pats:
            Pt = torch.load(pf)
            from simcode.solve.solve import pattern_cal
            scal2 = pattern_cal(a.cal_pass2, Pt)           # the pass-2 model calibration + the run's brightness noise c
            RT.setdefault(f'pass2_{tag}', {})
            U = units(f'pass2_{tag}')
            mv2 = movie
            if prefetch:
                mv2 = Prefetch(movie, chunk_read_plan(movie, [f0 for f0 in chunks if not U.done(f0)], a.chunk, nf, crop, a.margin))
            for f0 in U.todo(chunks):
                tm = {}; t0 = time.time()
                # NpzFile loads columns on access: the z link reads only the priors and detector points, after the
                # GPU solve has been submitted. No pass-1 covariance / intensity arrays on the chunk's read path.
                with np.load(f'{a.out}/pass1_{f0}.npz') as P1:
                    O = p2.run_chunk(mv2, cal, f0, min(f0 + a.chunk, nf), Pt, scal2, P1, a.cal, crop=crop, margin=a.margin, timing=tm,
                                     det_batch=a.det_batch, emitter_batch=a.emitter_batch, solve_batch=a.solve_batch)
                tm['total'] = time.time() - t0
                U.save(f0, **O, pattern=pf)
                U.record(f0, tm); save_rt(f'pass2_{tag}', U)
                say(f'pass2 [{tag}] f0={f0}: {len(O["x_hy0"])} localizations ({int((O["p1_row"] < 0).sum())} without a pass-1 partner: z NaN); '
                    + ' '.join(f'{k} {v:.1f}s' for k, v in tm.items()))
            if prefetch: mv2.close()
    say('done')


DET2_DEFAULT = dict(prior='base', relmap=False)


def det_pass2_config(filename):
    """the --v1net_det_pass2 json (paths beside it resolved) with the defaults"""
    from simcode.processing.v1net_alt_front import read_paths
    C = {**DET2_DEFAULT, **read_paths(filename, ('v1net', 'sigma_scale'))}
    if C['prior'] not in ('base', 'net'): raise ValueError(f"v1net_det_pass2 prior {C['prior']!r}: 'base' or 'net'")
    return C


def _det_pass2(a, movie, chunks, crop, units, RT, save_rt, say):
    """stage pass2 with a pattern-aware detection network (module doc): the sub-run <out>/pass2det (pass1 = pass 2 with the pattern of
    this run, pattern, pass1_solve), then pass2_est2_<f0>.npz = its solve with p1_row linked to this run's pass-1 candidates"""
    import argparse
    from simcode.solve.z_conditioning import link_pass1
    if not a.v1net_int: raise ValueError('--v1net_det_pass2 needs a V1Net model with v1net_int (mode jsolve)')
    C = det_pass2_config(a.v1net_det_pass2)
    sub = os.path.join(a.out, 'pass2det'); os.makedirs(sub, exist_ok=True)
    pf = f'{a.out}/pattern_est.pt'
    a2 = argparse.Namespace(**vars(a))
    a2.out, a2.stages, a2.v1net_det_pass2 = sub, 'pass1,pattern,pass1_solve', ''
    a2.crop = ','.join(str(int(v)) for v in crop)
    a2.det_pass2_run = dict(C, pattern=os.path.abspath(pf))
    RT['pass2_det'] = dict(C, sub=sub, pattern_pass1=os.path.abspath(pf))
    say(f'pass2: pattern-aware detection network, sub-run {sub}: {json.dumps(C)}')
    with open(f'{sub}/log.txt', 'a') as log2:
        _run_stages(a2, movie, log2)
    RT.setdefault('pass2_est2', {})
    U = units('pass2_est2')
    pf2 = f'{sub}/pattern_est.pt'
    for f0 in U.todo(chunks):
        with np.load(f'{sub}/pass2_est_{f0}.npz') as E, np.load(f'{sub}/pass1_{f0}.npz') as P2, np.load(f'{a.out}/pass1_{f0}.npz') as P1:
            O = {k: E[k] for k in E.files if k != 'pattern'}
            o2 = np.flatnonzero(P2['out'].astype(bool))
            assert len(o2) == len(O['x_hy0'])
            O['p1_row'] = link_pass1(P1['wstart'], P1['x_det'], P1['y_det'], P2['wstart'][o2], P2['x_det'][o2], P2['y_det'][o2], r=1.0)
            if 'p2_only' in P2.files: O['p2_only'] = P2['p2_only'][o2]
        U.save(f0, **O, pattern=pf2); U.record(f0, {}); save_rt('pass2_est2', U)
        say(f'pass2 [est2] f0={f0}: pattern-aware detection network, {len(O["x_hy0"])} localizations '
            f'({int((O["p1_row"] < 0).sum())} without a pass-1 candidate)')


if __name__ == '__main__':
    main()
