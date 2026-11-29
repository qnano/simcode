import hashlib
import json
import torch
from simcode import run
from simcode.util.runconfig import model_record


def test_record_detects_replaced_readout(tmp_path):
    base = tmp_path/'v1net.pt'
    base.touch()
    (tmp_path/'v1net.json').write_text('{}')
    c = tmp_path/'jsolve.pt'
    torch.save({}, c)
    (tmp_path/'jsolve.json').write_text(json.dumps(dict(base=str(base), calib='cal.zip')))
    cfg = tmp_path/'alt.json'
    cfg.write_text(json.dumps(dict(mode='jsolve', base=str(base), jsolve=str(c))))
    def record():
        files = run.model_files(dict(detector=str(base), detector_meta='', intensity=str(cfg)))
        return model_record('test', {}, files)['files']
    first = record()
    assert first['jsolve']['sha256'] == hashlib.sha256(c.read_bytes()).hexdigest()
    torch.save({'step': 2}, c)
    assert record()['jsolve']['sha256'] != first['jsolve']['sha256']


def test_existing_relative_weight_keeps_its_meaning(tmp_path, monkeypatch):
    from simcode.processing.front import intensity_config
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    cfg = bundle / 'alt.json'
    cfg.write_text(json.dumps(dict(mode='jsolve', jsolve='c.pt')))
    for parent in (tmp_path, bundle):
        (parent / 'c.pt').write_bytes(parent.name.encode())
    monkeypatch.chdir(tmp_path)
    assert intensity_config(cfg)['jsolve'] == str(tmp_path / 'c.pt')
    (tmp_path / 'c.pt').unlink()
    assert intensity_config(cfg)['jsolve'] == str(bundle / 'c.pt')
