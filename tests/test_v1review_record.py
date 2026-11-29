import hashlib
import json
import torch
from simcode import run
from simcode.util.runconfig import model_record


def test_record_detects_replaced_readout(tmp_path):
    base = tmp_path/'v1net.pt'
    base.touch()
    (tmp_path/'v1net.json').write_text('{}')
    c = tmp_path/'intensity_solve.pt'
    torch.save({}, c)
    (tmp_path/'intensity_solve.json').write_text(json.dumps(dict(base=str(base), calib='cal.zip')))
    cfg = tmp_path/'alt.json'
    cfg.write_text(json.dumps(dict(mode='intensity_solve', base=str(base), intensity_solve=str(c))))
    def record():
        files = run.model_files(dict(detector=str(base), detector_meta='', intensity=str(cfg)))
        return model_record('test', {}, files)['files']
    first = record()
    assert first['intensity_solve']['sha256'] == hashlib.sha256(c.read_bytes()).hexdigest()
    torch.save({'step': 2}, c)
    assert record()['intensity_solve']['sha256'] != first['intensity_solve']['sha256']


def test_existing_relative_weight_keeps_its_meaning(tmp_path, monkeypatch):
    from simcode.processing.front import intensity_config
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    cfg = bundle / 'alt.json'
    cfg.write_text(json.dumps(dict(mode='intensity_solve', intensity_solve='c.pt')))
    for parent in (tmp_path, bundle):
        (parent / 'c.pt').write_bytes(parent.name.encode())
    monkeypatch.chdir(tmp_path)
    assert intensity_config(cfg)['intensity_solve'] == str(tmp_path / 'c.pt')
    (tmp_path / 'c.pt').unlink()
    assert intensity_config(cfg)['intensity_solve'] == str(bundle / 'c.pt')
