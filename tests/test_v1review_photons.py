import json
from types import SimpleNamespace

from simcode.processing import run_uncalibrated as pipeline


def test_photon_conventions(tmp_path):
    a = SimpleNamespace(detector='', detector_meta='', intensity='', phot_scale=0.)
    assert pipeline.photon_scale(a) == 1.
    a.detector = str(tmp_path / 'detector.pt')
    for label, expected in [('model', 1.), ('detected', .70), (None, .70)]:
        (tmp_path / 'detector.json').write_text(json.dumps(dict(photon_label=label) if label else {}))
        assert pipeline.photon_scale(a) == expected
    a.phot_scale = .83
    assert pipeline.photon_scale(a) == .83


def test_named_model_conventions(tmp_path, monkeypatch):
    from simcode import config
    monkeypatch.setattr(config, 'MODELS', str(tmp_path))
    (tmp_path / 'detector.json').write_text('{"photon_label": "model"}')
    a = SimpleNamespace(detector='detector.pt', detector_meta='', intensity='', phot_scale=0.)
    assert pipeline.photon_scale(a) == 1.
    (tmp_path / 'detector.json').write_text('{"photon_label": "detected"}')
    assert pipeline.photon_scale(a) == .70
