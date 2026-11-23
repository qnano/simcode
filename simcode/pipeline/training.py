"""PSF-matched widefield training, followed by pattern-solve calibration and acceptance."""
import json, os, shutil
from simcode import config
import numpy as np

T_BASE = dict(detector=['-m', 'simcode.detector.train', '--batch', '16', '--size', '64', '--lr', '1e-3', '--w_off', '1.0', '--nnw', '1',
                   '--seed', '0'],
              emitter=['-m', 'simcode.emitter.train', '--batch', '16', '--lr', '1.5e-4', '--ch', '96', '--tau', '15,80',
                  '--pair_frac', '0.25', '--dens', '0.0005,0.04', '--med', '40,2500', '--nnw', '1', '--seed', '1', '--w_mr', '2.0', '--w_slope', '50.0',
                  '--bf16', '1', '--pct', '0.1'],
              detector_pass2=['-m', 'simcode.detector.train', '--batch', '16', '--size', '64', '--lr', '3e-4', '--pct', '0.05', '--w_off', '1.0', '--seed', '11'],
              detector_pass2_mix=['-m', 'simcode.detector.train', '--batch', '16', '--size', '64', '--lr', '3e-4', '--pct', '0.05', '--w_off', '1.0', '--seed', '61'],
              detector_pass2_cont=['-m', 'simcode.detector.train', '--batch', '16', '--size', '64', '--lr', '1e-4', '--pct', '0.05', '--w_off', '1.0', '--seed', '71'],
              emitter_pass2=['-m', 'simcode.emitter.train', '--batch', '16', '--lr', '1.5e-4', '--pct', '0.1', '--w_mr', '2.0', '--w_slope', '50.0',
                      '--seed', '21', '--no_illum', '0', '--pert_model', 'v1'],
              emitter_pass2_long=['-m', 'simcode.emitter.train', '--batch', '16', '--lr', '1e-4', '--pct', '0.05', '--w_mr', '2.0', '--w_slope', '50.0',
                       '--seed', '31', '--no_illum', '0', '--hold_v1', '15'],
              emitter_pass2_final=['-m', 'simcode.emitter.train', '--batch', '16', '--lr', '1e-4', '--pct', '0.05', '--w_mr', '2.0', '--w_slope', '50.0',
                        '--seed', '41', '--no_illum', '0', '--hold_v1', '0'])
EVERY = dict(detector=None, emitter=('2000', '6000'), detector_pass2=('2500', '5000'), detector_pass2_mix=('5000', '10000'), detector_pass2_cont=('5000', '10000'),
             emitter_pass2=('4000', '8000'), emitter_pass2_long=('2000', '10000'), emitter_pass2_final=('5000', '10000'))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCEN_FIT = 'rs05qm'


def presets(ds):
    """in-memory acquisition.PRESETS overrides for a non-DMD setup (pattern k and pitch, camera maps, pixel size); none for the
    DMD-SIMFLUX defaults (the presets ARE that setup). NOTE the step direction: the acquisition simulator draws phi_s = phi0 + s * spacing with
    spacing > 0; a setup that steps the other way needs the measured (signed) spacing in the convention of acquisition.pattern
    (the nanoruler preset error, out/nanoruler/STATUS.md), which is not derived automatically here."""
    c = ds.c; P = ds.summary('psf'); pat = P['pattern']
    pitch0 = 2.07
    if abs(np.mean(pat['pitch_px']) / pitch0 - 1) < 0.05 and abs(c['optics']['pixel_um'] - 0.10833) < 1e-3:
        return {}
    cam = os.path.join(ds.out, 'psf', 'camera_maps.npz')
    return dict(presets=dict(common=dict(k=pat['k'], **(dict(cam=cam) if os.path.isfile(cam) else {}),
                                         z_med=P['fits'][list(P['fits'])[-1]].get('z_median', 0.05))),
                px_nm=c['optics']['pixel_um'] * 1e3)


def training_record(ds):
    """Resolved acquisition, movies, PSFs, camera maps and external initializers used by training."""
    from simcode.training.provenance import record, pattern_inputs
    c, t = ds.c, ds.c['train']
    if c.get('plain', {}).get('model') or (ds.setup.name == 'widefield' and t['model'] and not t['quick']):
        return None
    files = [c.get('_file'), *ds.setup.movie_files(c)]
    files += [config.resolve(p) for p in t['init'].values() if p]
    ps = ds.summary('psf')
    if ds.setup.name == 'plain':
        files.extend((ps or ds.setup.st_psf(ds))['psfs'])
    else:
        files += pattern_inputs([ps['calib_avg']]) + [t['heldout']]
        files += [config.resolve(p) for p in (config.TEMPLATE_CAL_SIM, config.TEMPLATE_CAL_SIM_PASS2)]
        if t['quick']:
            model = config.model_set(t['template_model'])
            files += [config.resolve(model[k]) for k in ('cal_sim', 'cal_sim_pass2')]
    return record(c, files, t['quick'], gpu=False)


def run(ds):
    c, Tc = ds.c, ds.c['train']
    if Tc['model'] and not Tc['quick']:
        return dict(model=Tc['model'], skipped=True, note='existing model from the config; nothing trained', checks=[])
    if Tc['photon_scale'] is None:
        raise ValueError('set train.photon_scale from photon_match before training')
    quick = Tc['quick']
    D = os.path.abspath(os.path.join(ds.dir('train'), 'quick' if quick else 'full')); os.makedirs(D, exist_ok=True)
    cal = config.resolve(ds.summary('psf')['calib_avg'])
    W = ds.wrapfile(dict(presets(ds), title='auto-train'), 'wrap_train')
    steps = {k: (Tc['quick_steps'] if quick else v) for k, v in Tc['steps'].items()}
    hold = Tc['heldout']                     # held-out set of the emitter trainer (python -m simcode.emitter.heldout --set 5), or none
    if hold and not os.path.isfile(hold): raise FileNotFoundError(f'train.heldout {hold}: no such file (python -m simcode.emitter.heldout --set 5 --out <file>)')

    trained = {}
    cmds = []                                # every command of the recipe, in order (model.json '_recipe', summary 'recipe')

    def sh(step, args, log, **kw):
        cmds.append(dict(step=step, command='python -u ' + ' '.join(str(v) for v in args), log=log, env=kw.get('env') or {}))
        return ds.sh(args, log, **kw)

    def stage(name, extra, need=10):
        d = os.path.join(D, name)
        a = T_BASE[name] + ['--out', d, '--steps', str(steps[name]), '--calib', cal] + extra
        ev = EVERY[name]
        if ev:
            a += ['--eval_every', str(max(int(ev[0]), steps[name] + 1) if quick else ev[0]), '--ckpt_every', str(max(int(ev[1]), steps[name] + 1) if quick else ev[1])]
        xt = Tc['extra'][name if name in ('detector', 'emitter') else 'pass2']
        if quick: a.append('--smoke')
        for key in ('deterministic', 'all_labels'):
            if Tc[key]: a.append('--' + key)
        if Tc['grad_steps']: a += ['--grad_steps', *map(str, Tc['grad_steps'])]
        if Tc['nnw'] is not None: a += ['--nnw', str(int(Tc['nnw']))]
        if Tc['export_scenes']: a += ['--export_scenes', os.path.join(Tc['export_scenes'], name)]
        if Tc.get('shared_frame_encoder'):
            if name.startswith('detector'):
                a += ['--shared_frame_ch', str(Tc['frame_ch'])]
            else:
                a += ['--trunk', 'shared_unet2']
        if name.startswith('emitter_pass2'):
            a += ['--ref_detector', det, '--ref_emitter', emitter]
        if name.startswith('emitter'):
            joint = Tc['joint_detector']
            if joint['on']:
                a += ['--joint_detector', '--joint_det_weight', str(joint['weight'])]
                if joint['lr'] is not None: a += ['--joint_det_lr', str(joint['lr'])]
            if Tc['derive_scaling']: a.append('--derive_scaling')
            for key in ('readout','frame_ch','unet_ch','frame_unet_ch','dxy_range'):
                value = Tc[key]
                if value is not None: a += ['--'+key, *map(str, value if isinstance(value, list) else [value])]
        if Tc['photon_scale'] != 1.: a += ['--photon_scale', str(Tc['photon_scale'])]
        if not Tc['bright_tail']: a.append('--no_bright_tail')
        if Tc['bgr'] is not None: a += ['--bgr', ','.join(f'{v:g}' for v in Tc['bgr'])]
        if xt: a += xt.split()
        if name in ('detector_pass2', 'emitter_pass2'):
            a += Tc['extra'][name].split()
        a = ['-m', 'simcode.pipeline.run_with_overrides'] + a[1:] if a[0] == '-m' else a
        sh(name, a, os.path.join(D, name + '.log'), gpu=ds.gpu(need), wrap=W)
        trained[name] = os.path.join(d, 'final.pt')
        return trained[name]

    def paired_detector(head, fallback):
        if not Tc['joint_detector']['on']:
            return fallback
        from simcode.util.checkpoint import export_joint_detector
        return export_joint_detector(head, os.path.join(os.path.dirname(head), 'detector.pt'))

    from simcode import config as SC
    det_init = Tc['init']['detector']
    det = stage('detector', ['--init', det_init] if det_init else [])
    em_init = Tc['init']['emitter']      # None: the pass-1 emitter from scratch (no --init)
    emitter = stage('emitter', ['--detector', det] + (['--init', em_init] if em_init else []) + ['--hold', hold or ''])
    det = paired_detector(emitter, det)
    if Tc['continue_stages']:
        det2 = stage('detector_pass2', ['--illum', '1', '--init', det])
        det2_mix = stage('detector_pass2_mix', ['--init', det2, '--pass1_ref', det])
        det2_cont = stage('detector_pass2_cont', ['--init', det2_mix, '--pass1_ref', det])
        det2_25k = os.path.join(D, 'detector_pass2', 'ckpt_25000.pt')
        emitter2 = stage('emitter_pass2', ['--detector', det2_25k if os.path.exists(det2_25k) else det2, '--init', emitter])
        emitter2_long = stage('emitter_pass2_long', ['--detector', paired_detector(emitter2, det2), '--init', emitter2])
        emitter2_final = stage('emitter_pass2_final', ['--detector', paired_detector(emitter2_long, det2), '--init', emitter2_long])
    else:
        det2_cont = stage('detector_pass2', ['--illum', '1', '--pass1_ref', det])
        emitter2_final = stage('emitter_pass2', ['--illum', '1', '--detector', det2_cont])
        steps = {k:steps[k] for k in trained}
    det2_cont = paired_detector(emitter2_final, det2_cont)
    name = ('q' if quick else 'a') + c['name']
    M = os.path.join(D, 'models'); os.makedirs(M, exist_ok=True)
    files = {}
    for k, f in (('detector', det), ('emitter', emitter), ('detector_pass2', det2_cont), ('emitter_pass2', emitter2_final)):
        files[k] = os.path.join(M, SC.MODEL_FILES[k]); shutil.copyfile(f, files[k])
    # ---- gate scenes, dumps, calibrations
    tag = 'g' + c['name']
    O = os.path.join(D, 'psfmatch'); G = os.path.join(O, 'gate_' + tag); FE = os.path.join(O, 'fe_' + tag)
    seeds = '202,301' if quick else '202,301,302,303'
    scen = 'iso,' + SCEN_FIT if quick else 'iso,pair1,pair2,' + SCEN_FIT
    nt = '400' if quick else '3500'
    if not os.path.exists(os.path.join(G, 'done')):
        sh('gate', ['-m', 'simcode.pipeline.run_with_overrides', 'simcode.benchmark.gate_scenes', '--scen', scen, '--fronts', 'sc', '--detector', det, '--emitter', emitter, '--cal',
               SC.TEMPLATE_CAL_SIM, '--tag', '_hd_cur', '--calib', cal, '--out', G, '--ntarget', nt, '--seeds', seeds],
              os.path.join(D, 'gate.log'), gpu=ds.gpu(8), wrap=W)
        open(os.path.join(G, 'done'), 'w').close()
    if not os.path.exists(os.path.join(FE, 'done')):
        sh('dump', ['-m', 'simcode.pipeline.run_with_overrides', 'simcode.processing.gate_dump', '--scen', scen, '--seeds', seeds, '--ntarget', nt, '--calib', cal, '--gate_dir', G, '--out', FE, '--fronts',
               f's1={files["detector"]}:{files["emitter"]},s2={files["detector_pass2"]}:{files["emitter_pass2"]}'], os.path.join(D, 'dump.log'), gpu=ds.gpu(8), wrap=W)
        open(os.path.join(FE, 'done'), 'w').close()
    os.makedirs(os.path.join(M, 'calib'), exist_ok=True)
    cals = {k: os.path.join(M, SC.MODEL_FILES[k]) for k in ('cal_sim', 'cal_sim_pass2')}
    rm = Tc['template_model']
    fallback = []
    for fr, base, ks in (('s1', SC.TEMPLATE_CAL_SIM, 'cal_sim'), ('s2', SC.TEMPLATE_CAL_SIM_PASS2, 'cal_sim_pass2')):
        sh('fitcal_' + fr, ['-m', 'simcode.pipeline.run_with_overrides', 'simcode.calibration.fit_cal_set', fr, FE, SCEN_FIT, base, cals[ks]],
              os.path.join(D, f'fitcal_{fr}.log'), gpu=ds.gpu(4), wrap=W, check=not quick)
        if quick and not os.path.exists(cals[ks]):
            # quick plumbing: networks after a few steps detect nothing -> the fit has no targets; copy the template model's calibration
            shutil.copyfile(SC.resolve(SC.model_set(rm)[ks]), cals[ks]); fallback.append(fr)
            ds.log(f'train (quick): calibration fit of {fr} failed (no matched targets), copied the {rm} calibration')
    # ---- acceptance (held-out seed 301)
    acc_js = os.path.join(D, 'accept.json')
    sh('accept', ['-m', 'simcode.pipeline.run_with_overrides', os.path.join(REPO, 'simcode', 'pipeline', 'acceptance.py'), FE, cals['cal_sim'], cals['cal_sim_pass2'],
           scen, acc_js], os.path.join(D, 'accept.log'), gpu=ds.gpu(4), wrap=W, check=not quick)
    if not os.path.exists(acc_js):
        json.dump(dict(zcal={}, rms={}, n={}, p2_over_p1=None, note='acceptance failed (quick plumbing: no matched targets)'), open(acc_js, 'w'))
    A = json.load(open(acc_js))
    lo, hi = Tc['gates']['sigma_zcal']
    chk = []
    for k_, v in A['zcal'].items():
        chk.append(dict(name=f'sigma zcal {k_} in [{lo}, {hi}]', value=v, ok=bool(lo <= v <= hi), warn_only=quick))
    if not A['zcal'] and not quick:
        chk.append(dict(name='acceptance statistics computed', value=A.get('note'), ok=False))
    if A.get('p2_over_p1') is not None:
        chk.append(dict(name=f'pass-2 / pass-1 RMS/CRLB on {SCEN_FIT} (200-2000 ph) <= 1', value=A['p2_over_p1'], ok=A['p2_over_p1'] <= 1.0, warn_only=quick))
    gates = 'NOT EVALUATED' if not chk else 'PASS' if all(k['ok'] for k in chk) else 'FAIL'
    S = {name: dict(_doc=f'simcode.pipeline model of dataset {c["name"]} ({"QUICK plumbing test, not usable" if quick else "PSF-matched recipe"}); '
                         f'PSF {cal}', _gates=gates, psf=cal, **files, **cals)}
    # ---- how the model was made: the recipe (config, commands, steps, code) and the hash of every file; the trainer arguments
    # stored in each checkpoint are part of the file records
    from simcode.util import runconfig as RC
    recs = {k: RC.model_file(v) for k, v in {**files, **cals}.items()}
    trained = {k:RC.file_record(f) for k,f in trained.items()}
    recipe = dict(what='PSF-matched recipe of simcode.pipeline stage e (docs/AUTO_PIPELINE.md section 6)', acquisition=c['name'], quick=quick,
                  written=RC.now(), config_file=RC.file_record(c['_file']) if c.get('_file') else None, config=c,
                  code=RC.code_record(), environment=RC.env_record(gpu=False), psf_calib=RC.file_record(cal),
                  steps=steps, trainer_base_args=T_BASE, eval_ckpt_every=EVERY, init=dict(Tc['init'], det_used=det_init), extra_args=Tc['extra'],
                  gate=dict(scenes=scen, seeds=seeds, ntarget=nt, fit_scene=SCEN_FIT, heldout_seed=301), template_model=rm, calib_fallback=fallback,
                  overrides=json.load(open(W)), commands=cmds, trained_files=trained, accept=A, gates=gates)
    S['_recipe'] = recipe; S['_files'] = recs
    json.dump(S, open(os.path.join(ds.dir('train'), 'model.json'), 'w'), indent=1, default=str)
    return dict(recipe=recipe, file_records=recs, model=name, quick=quick, calib_fallback=fallback, steps=steps, dir=D, files=files, calibs=cals, accept=A, gates=gates,
                model_json=os.path.join(ds.dir('train'), 'model.json'), wrap=json.load(open(W)), checks=chk)


def export_model(model_json, dest):
    """copy a model next to the data (e.g. <data>/simcode_results/model/): the network and calibration files, model.json with
    paths relative to dest, the training recipe ('_recipe': config, commands, steps, git commit) and the sha256 of every file
    ('_files'), and a README.md that points to them and to the run record of the processing. -> dest/model.json"""
    import shutil
    from simcode.util import runconfig as RC
    S = json.load(open(model_json)); os.makedirs(os.path.join(dest, 'calib'), exist_ok=True)
    (name, M), = [(k, v) for k, v in S.items() if not k.startswith('_')]
    O = {}; recs = {}
    for k, v in M.items():
        if k.startswith('_') or not isinstance(v, str) or not os.path.isfile(v): O[k] = v; continue
        rel = os.path.join('calib', os.path.basename(v)) if v.endswith('.json') and k != 'psf' else os.path.basename(v)
        shutil.copyfile(v, os.path.join(dest, rel)); O[k] = rel
        recs[k] = dict(RC.model_file(os.path.join(dest, rel)), path=rel, copied_from=os.path.abspath(v))
    out = {name: O, '_recipe': S.get('_recipe', 'not recorded (model made before 2026-11-14: the trainer arguments are in _files.<net>.checkpoint.args)'),
           '_files': recs, '_exported': dict(when=RC.now(), source=os.path.abspath(model_json), code=RC.code_record(dme=False))}
    json.dump(out, open(os.path.join(dest, 'model.json'), 'w'), indent=1, default=str)
    open(os.path.join(dest, 'README.md'), 'w').write(
        f'# SIMCODE model {name}\n\nTrained networks and solve calibrations of this acquisition.\n\n'
        '- `model.json`: the model (format of `simcode/models.json`, paths relative to this folder).\n'
        '  - `_recipe`: how it was trained: the acquisition config, every command in order, steps per trainer, gate scenes, acceptance, git commit of the code.\n'
        '  - `_files`: size and sha256 of every file; for the networks also the trainer arguments stored in the checkpoint.\n'
        '- How a set of localization tables was calculated with this model: the `run_config.json` (readable copy `run_config.yaml`) in the folder of the '
        'tables: fully resolved settings, sha256 of every network / calibration / movie file, code commit, environment. '
        'Re-run: `python -m simcode.run --config run_config.json --out <new dir>`.\n')
    return os.path.join(dest, 'model.json')
