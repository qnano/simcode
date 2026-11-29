"""DetectorNet 'detected' photon labels (simcode.detector.sim photon_label): N / N_i = the photons rendered into the image.

Needs CUDA and the m1809 v4 calibration + v1net_m1809 live args (skipped without them)."""
import json
from pathlib import Path

import pytest
import torch

LIVE = Path('/mnt/data/dmdsf/simcode2_out/v1net_m1809/live_v3.args.json')
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and LIVE.exists()), reason='needs CUDA and the v1net_m1809 live args')


def live_args(tmp_path):
    a = json.loads(LIVE.read_text())
    p = tmp_path/'live.json'; p.write_text(json.dumps(a))
    return p


def test_detected_label_matches_render_sum(tmp_path):
    """Sum of (frames - bg) of a FOV holding one bright emitter = its detected window photons (within the Poisson noise), and far from
    the model photons at z = 0.7 um."""
    from simcode.detector.sim import SimWindow
    S = SimWindow(live_args(tmp_path), seed=3, batch=2, size=64, photon_label='detected')
    rs = S.live.gen.rs['0.5nM']
    assert rs.record_psf_sum
    dev = 'cuda'
    zs = torch.tensor([0.0, 0.1, 0.35, 0.5, 0.7, 0.7], device=dev)
    n = len(zs); T = rs.T
    em = dict(fov=torch.arange(n, device=dev), x=torch.full((n,), 31.7, device=dev) + 0.1*torch.arange(n, device=dev),
              y=torch.full((n,), 32.2, device=dev), z=zs, bright=torch.full((n,), 2e4, device=dev),
              t0=torch.full((n,), -1., device=dev), t1=torch.full((n,), T + 1., device=dev))
    torch.manual_seed(0)
    sc = rs.scene(n, em=em, bgmode='flat', bg=0.5, bg_sd=0., fluct=0., bg_hp=0., cam_err=False)
    g = sc['gt']
    det = (g['phot']*g['psf_sum']).sum(1)                          # all T frames
    model = g['phot'].sum(1)
    img = (sc['frames'] - sc['bg']).sum((1, 2, 3))
    sd = (sc['frames'].sum((1, 2, 3)) + T*64*64*4.).sqrt()          # Poisson + read noise (~2 e-) bound
    assert torch.all((img - det).abs() < 4*sd + 0.002*det), (img, det)
    assert torch.all(det/model < 0.97)
    assert float((det/model)[-1]) < 0.6                             # z = 0.7 um: ~0.49 of the model photons on 41 x 41
    # the labels of SimWindow apply the same factor per frame
    ps = g['psf_sum']
    assert ps.shape == g['phot'].shape and torch.all((ps > 0.3) & (ps < 1.0))


def test_default_labels_unchanged_and_detected_scaling(tmp_path):
    """Same seed: identical frames in both modes (the PSF-sum record draws no random numbers); default = 'model' labels;
    detected N_i = model N_i x psf_sum, N = sum N_i, the cut on the detected N, N_model = the model labels."""
    from simcode.detector.sim import SimWindow
    S = SimWindow(live_args(tmp_path), seed=11, batch=4, size=64)       # default
    W = S.T
    assert S.photon_label == 'model' and not any(r.record_psf_sum for r in S.live.gen.all_rs())

    def run(mode, label_min):
        S.photon_label, S.min_phot = mode, float(label_min)
        for r in S.live.gen.all_rs():
            r.record_psf_sum = mode == 'detected'
        sc, = S.scenes(1, seed=11)
        return sc, S.labels(sc)
    scd, ld = run('model', S.live.label_min)
    scx, lx = run('detected', 0)
    scm0, lm0 = run('model', 0)
    scx150, l150 = run('detected', 150)
    assert 'psf_sum' not in scd['gt'] and 'psf_sum' in scx['gt'] and 'N_model' not in ld
    for sc in (scx, scm0, scx150):
        assert torch.equal(sc['frames'], scd['frames'])
    for k in ld:                                                    # label_min 60 (the default rule) vs 0: a subset
        assert torch.equal(ld[k], lm0[k][lm0['N'] >= 60])
    assert torch.equal(lx['x'], lm0['x']) and torch.equal(lx['N_model'], lm0['N'])
    ps = scx['gt']['psf_sum'][:, W:2*W]
    assert torch.allclose(lx['N'], lx['Ni'].sum(1))
    on = lm0['Ni'] > 0
    r = lx['Ni'][on]/lm0['Ni'][on]
    assert torch.all((r > 0.3) & (r < 1.0)) and float(ps.min()) > 0.3
    assert float((lx['N']/lm0['N']).median()) < 0.8
    assert torch.equal(l150['x'], lx['x'][lx['N'] >= 150])          # the cut applies to the detected photons
    with pytest.raises(ValueError):
        SimWindow(live_args(tmp_path), seed=1, batch=1, size=16, photon_label='total')
