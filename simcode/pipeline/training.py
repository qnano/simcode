"""Stage train of the widefield set-up: the model of the dataset. The pipeline trains no networks: train.model (or process.model)
names an existing model, a detection-network model folder with a model.json (simcode.run --model). A new model is trained outside
the pipeline with the detection-network trainers (simcode.v1net.train6 -> bn_recal -> sigma_scale -> train_jlearn; docs/USAGE.md).
The pipeline's own training of the first design's detector and emitter networks was removed (docs/DESIGN_HISTORY.md).
export_model: copy a model folder next to the data."""
import json, os


def run(ds):
    Tc = ds.c['train']
    model = Tc['model'] or ds.c['process']['model']
    if not model:
        raise ValueError('stage train: set train.model (or process.model) to a detection-network model folder; the pipeline does not train '
                         'networks (train them with simcode.v1net.train6 / bn_recal / sigma_scale / train_jlearn, docs/USAGE.md)')
    return dict(model=model, skipped=True, note='existing model from the config; nothing trained', checks=[])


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
