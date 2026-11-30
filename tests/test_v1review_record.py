import hashlib
import json
from simcode import run
from simcode.util.runconfig import model_record


def test_record_detects_replaced_metadata(tmp_path):
    det = tmp_path / 'detector.pt'
    det.touch()
    meta = tmp_path / 'detector.json'
    meta.write_text('{}')
    psf = tmp_path / 'cal.zip'
    psf.write_bytes(b'psf-v1')
    cfg = tmp_path / 'int.json'
    cfg.write_text(json.dumps(dict(psf=str(psf))))
    def record():
        files = run.model_files(dict(detector=str(det), detector_meta='', intensity=str(cfg)))
        return model_record('test', {}, files)['files']
    first = record()
    assert first['template_psf']['sha256'] == hashlib.sha256(psf.read_bytes()).hexdigest()
    psf.write_bytes(b'psf-v2')
    assert record()['template_psf']['sha256'] != first['template_psf']['sha256']


def test_existing_relative_path_keeps_its_meaning(tmp_path, monkeypatch):
    from simcode.processing.front import intensity_config
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    cfg = bundle / 'int.json'
    cfg.write_text(json.dumps(dict(psf='cal.zip')))
    for parent in (tmp_path, bundle):
        (parent / 'cal.zip').write_bytes(parent.name.encode())
    monkeypatch.chdir(tmp_path)
    assert intensity_config(cfg)['psf'] == str(tmp_path / 'cal.zip')
    (tmp_path / 'cal.zip').unlink()
    assert intensity_config(cfg)['psf'] == str(bundle / 'cal.zip')
