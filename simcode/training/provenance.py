"""Stage identity and checkpoint reuse. Completion is recorded after the atomic final save."""
import json
import os
import subprocess
from pathlib import Path

from simcode import config
from simcode.io.work import atomic_json
from simcode.util import runconfig as records


def revision(smoke):
    cmd = ['git', '-C', str(config.REPO)]
    commit = subprocess.check_output(cmd + ['rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(cmd + ['status', '--porcelain', '--untracked-files=normal']))
    if dirty and not smoke:
        raise ValueError('training requires a clean worktree; use smoke only for a test run')
    return dict(commit=commit, dirty=dirty)


def record(recipe, paths, smoke, *, gpu=True):
    code = revision(smoke)
    files = {p:records.sha256(p, cache=False) for p in sorted({str(Path(p).resolve()) for p in paths if p})}
    return dict(**code, config=json.loads(json.dumps(recipe)), inputs=files,
                environment=records.env_record(gpu=gpu))


def pattern_inputs(calibs):
    from simcode import psf
    from simcode.simulate.acquisition import PRESETS
    paths = [config.resolve(p) for p in calibs]
    maps = [psf.camera_maps_path(p) for p in paths]
    if None in maps: paths += [preset['cam'] for preset in PRESETS.values()]
    return paths + maps + [os.environ.get('AUTO_WRAP')]


def verified_stages(directory, stages, inputs):
    """Recheck dependencies and final weights before skipping a whole training pipeline."""
    checked = dict(inputs)
    for name, stage in stages.items():
        files = dict(stage['inputs'])
        files[str((directory/name/'final.pt').resolve())] = stage.get('checkpoint_sha256')
        for path, digest in files.items():
            if path not in checked:
                if not os.path.isfile(path): return False
                checked[path] = records.sha256(path, cache=False)
            if checked[path] != digest: return False
    return bool(stages)


def run(folder, recipe, paths, smoke, stage):
    """Only a completed stage with matching inputs, code and checkpoint is reusable."""
    path = Path(folder)
    identity = record(recipe, paths, smoke)
    path.mkdir(parents=True, exist_ok=True)
    manifest, final = path/'provenance.json', path/'final.pt'
    with records.locked(path, 'training', wait=False):
        previous = json.loads(manifest.read_text()) if manifest.exists() else {}
        saved = previous.pop('checkpoint_sha256', None)
        if final.exists():
            if previous == identity and not identity['dirty'] and saved == records.sha256(final, cache=False):
                return
            raise ValueError(f'{path}: existing final.pt belongs to an unverified or different recipe; choose a fresh output directory')
        if any(path.glob('ckpt_*.pt')) and (previous != identity or identity['dirty']):
            raise ValueError(f'{path}: incomplete stage has checkpoints from a different recipe; choose a fresh output directory')
        atomic_json(str(manifest), identity, indent=1)
        import torch
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        benchmark = torch.backends.cudnn.benchmark
        try:
            stage()
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn)
            torch.backends.cudnn.benchmark = benchmark
        if final.exists():
            atomic_json(str(manifest), dict(identity, checkpoint_sha256=records.sha256(final, cache=False)), indent=1)
