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
