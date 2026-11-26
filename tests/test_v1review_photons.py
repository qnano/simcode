import json
from types import SimpleNamespace

from simcode.processing import run_uncalibrated as pipeline


def test_photon_conventions(tmp_path):
    a = SimpleNamespace(v1net='', v1net_meta='', v1net_int='', phot_scale=0.)
    assert pipeline.photon_scale(a) == 1.
    a.v1net = str(tmp_path/'v1net.pt')
    for label, expected in [('model', 1.), ('detected', .70), (None, 1.)]:
        (tmp_path/'v1net.json').write_text(json.dumps(dict(photon_label=label) if label else {}))
        assert pipeline.photon_scale(a) == expected
    a.phot_scale = .83
    assert pipeline.photon_scale(a) == .83


def test_named_model_and_alt_readout_conventions(tmp_path, monkeypatch):
    from simcode import config
    monkeypatch.setattr(config, 'MODELS', str(tmp_path))
    (tmp_path/'v1net.json').write_text('{"photon_label": "model"}')
    a = SimpleNamespace(v1net='v1net.pt', v1net_meta='', v1net_int='', phot_scale=0.)
    assert pipeline.photon_scale(a) == 1
    a.v1net_int = 'alt.json'
    for mode, label, expected in [('pint', 'detected', .70), ('jsolve', 'model', 1.), ('jfit_pint', 'model', 1.)]:
        key = 'jsolve' if mode == 'jsolve' else 'pint'
        (tmp_path/'alt.json').write_text(json.dumps(dict(mode=mode, **{key: key+'.pt'})))
        (tmp_path/(key+'.json')).write_text(json.dumps(dict(photon_label=label)))
        assert pipeline.photon_scale(a) == expected
