"""The V1NetI model type of the processing pipeline (simcode.run --model <folder with a v1net model.json>; simcode/processing/v1net_front.py).
Needs a CUDA GPU (like the other pipeline tests); a tiny synthetic SIM movie (120 x 120 px, 240 frames, 6-frame pattern).
  front   a randomly initialised V1NetI through V1Front.run_chunk: the pass-1 chunk-file columns / shapes of the other models
  e2e     simcode.run on the synthetic movie with a stand-in for the network (box sums of the movie: per-frame intensities, centroid
          position; the trained V1NetI is not needed to test the plumbing): pass 1 -> pattern estimation -> pattern solve -> 'pass 2'
          (= the pass-1 solve) -> the four tables; the pattern pitch is recovered, the tables have the columns of the other models
  base    a V1Net without the intensity branch is refused
Run: python tests/test_v1net_pipeline.py (or pytest tests)."""
from contextlib import closing
import json, os, sys, tempfile
import numpy as np
import pytest
torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
from simcode import config

CALIB = config.resolve('g13/calib_gauss1.3.psf.zip')
H = 120; NF = 240; PITCH = 2.2
SMALL = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, unet_shared_features=[8, 16], unet_combiner_features=[8, 16, 32],
             unet_combiner_output_features=32, output_head_features=4, unet_intensity_features=[8, 16, 32], ie_input_features=4,
             output_intensity_features=4)


def movie_tif(path, seed=0):
    """sparse blinking emitters in a SIM pattern (pitch PITCH px, angles 0 / 90 deg, 3 phase steps each), electrons -> ADU with the calibration's maps"""
    from simcode.processing.common import load_calib
    c = load_calib(CALIB)
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :H].astype(np.float32)
    k = 2 * np.pi / PITCH
    e = np.zeros((NF, H, H), np.float32)
    truth = []
    for _ in range(500):
        x0, y0 = r.uniform(12, H - 12, 2); f0 = int(r.integers(0, NF - 30)); dur = int(r.integers(12, 30)); ph = r.uniform(600, 1400)
        g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.3 ** 2)) / (2 * np.pi * 1.3 ** 2)
        for f in range(f0, f0 + dur):
            s = f % 6; a = s // 3; phi = 2 * np.pi * (s % 3) / 3
            kr = k * (xx if a == 0 else yy)
            e[f] += ph / 6 * 3 * g * (1 + 0.9 * np.cos(kr - phi)) / 2
        truth.append((x0, y0, f0, dur))
    e = r.poisson(e + 2.0).astype(np.float32)
    adu = e / c['gain'] + c['offset'][None]
    import tifffile
    tifffile.imwrite(path, adu.astype(np.uint16))
    return truth


class StandIn(torch.nn.Module):
    """output layout of a V1NetI [B, 1, 1 + 2 * 11, H, W] from box sums of the frames (no weights): p = 1 at the local maxima of the
    window sum, x, y = background-subtracted centroid of the 9 x 9 box, N_i = box sum of frame i, sigma 0.15 px / 20 photoelectrons"""
    window = 6

    def forward(self, x, illum=None):
        import torch.nn.functional as F
        B, T, h, w = x.shape
        self.illum_seen = None if illum is None else tuple(illum.shape)
        box = lambda v: F.avg_pool2d(v, 3, 1, 1) * 9
        s = x.sum(1, keepdim=True)
        bs = box(s)
        mx = (F.max_pool2d(bs, 5, 1, 2) == bs) & (bs > 600)
        yy, xx = torch.meshgrid(torch.arange(h, device=x.device).float(), torch.arange(w, device=x.device).float(), indexing='ij')
        b9 = lambda v: F.avg_pool2d(v, 9, 1, 4) * 81             # position: background-subtracted centroid of the 9 x 9 box (the movie's mean background is 2 e / frame)
        sb = s - 12.
        cx = b9(sb * xx) / b9(sb).clamp(min=1); cy = b9(sb * yy) / b9(sb).clamp(min=1)
        out = torch.zeros(B, 1, 23, h, w, device=x.device)
        out[:, 0, 0] = mx[:, 0].float() * 0.99
        out[:, 0, 1] = cx[:, 0]; out[:, 0, 2] = cy[:, 0]; out[:, 0, 3] = 0.1
        out[:, 0, 4] = 1.0; out[:, 0, 5] = bs[:, 0]
        for i in range(T): out[:, 0, 6 + i] = box(x[:, i:i + 1])[:, 0]
        out[:, 0, 12:15] = 0.15; out[:, 0, 15] = 0.05; out[:, 0, 16] = 20.; out[:, 0, 17:23] = 20.
        out[:, 0, 12:14] = 0.15
        return out


def model_folder(d, stage='int', model=SMALL, pass2=False):
    os.makedirs(d, exist_ok=True)
    m = {k: v for k, v in model.items() if stage == 'int' or k in ('window', 'max_intensity', 'max_bg', 'enable3D')}
    from simcode.v1net.model_i import V1NetI
    from simcode.v1net.model import V1Net
    torch.save((V1NetI if stage == 'int' else V1Net)(**m).state_dict(), f'{d}/v1net.pt')
    json.dump(dict(model=m, stage=stage), open(f'{d}/v1net.json', 'w'))
    M = dict(v1net='v1net.pt', v1net_json='v1net.json', psf=CALIB)
    if pass2:
        from simcode.v1net.model_i import V1NetP2
        torch.save(V1NetP2(**m).state_dict(), f'{d}/v1net_p2.pt'); json.dump(dict(model=m, stage='p2'), open(f'{d}/v1net_p2.json', 'w'))
        M.update(v1net_pass2='v1net_p2.pt', v1net_pass2_json='v1net_p2.json')
    json.dump(dict(tiny=M), open(f'{d}/model.json', 'w'))
    return d


def test_front_columns():
    from simcode.processing.v1net_front import V1Front
    from simcode.processing.common import load_calib
    from simcode.psf import open_movie
    with tempfile.TemporaryDirectory() as d:
        movie_tif(f'{d}/m.tif'); model_folder(f'{d}/model')
        front = V1Front(f'{d}/model/v1net.pt')
        with closing(open_movie(f'{d}/m.tif')) as movie:
            R, info = front.run_chunk(movie, load_calib(CALIB), 0, 24, crop=(5, 5, 110))
    n = len(R['x']); assert n > 0
    ref = dict(wstart=(), x=(), y=(), sx=(), sy=(), z=(), sz=(), bzx=(), bzy=(), p=(), phot=(), phot_t=(6,), I=(6,), sI=(6,), bg=(), L=(6, 6),
               C=(6, 2), out=(), tc=(), frame=(), x_det=(), y_det=())      # the columns of the pass-1 chunk files of the other models
    for k, s in ref.items():
        assert k in R and R[k].shape == (n, *s), (k, R[k].shape if k in R else None)
    assert np.allclose(R['sI'], np.sqrt((R['L'] ** 2).sum(-1)))       # per-frame marginal sds (diagonal L: its diagonal)
    assert (R['L'][:, 0, 1] == 0).all() and (R['C'] == 0).all()
    assert R['wstart'].dtype == np.int64 and R['out'].dtype == bool
    assert info['S'] == 120 and info['own'] == (0, 24)


def test_front_pass2_columns():
    from simcode.processing.v1net_front import V1Front
    from simcode.processing.common import load_calib
    from simcode.psf import open_movie
    from simcode.pipeline.acquisition_config import DEFAULTS  # noqa: F401 (import check)
    pat = dict(k=np.array([[2.85, 0], [0, 2.85]]), phi=np.zeros(6), m=np.full(6, .9), logrel=np.zeros(6), dphi=np.zeros((2, 3)), knot_frames=1000.)
    with tempfile.TemporaryDirectory() as d:
        movie_tif(f'{d}/m.tif'); model_folder(f'{d}/model', pass2=True)
        cal = load_calib(CALIB)
        f1 = V1Front(f'{d}/model/v1net.pt'); f2 = V1Front(f'{d}/model/v1net_p2.pt', pass2=True)
        with closing(open_movie(f'{d}/m.tif')) as mv:
            R1, _ = f1.run_chunk(mv, cal, 0, 24, crop=(5, 5, 110))
            R2, info = f2.run_chunk(mv, cal, 0, 24, crop=(5, 5, 110), pattern=pat)
        with pytest.raises(ValueError): V1Front(f'{d}/model/v1net_p2.pt')          # a pass-2 model is not a pass-1 model
    assert set(R1) == set(R2) and R2['I'].shape[1] == 6
    # different networks (random weights), so only the layout is compared here; pass 2 with the pass-1 base has the same detections (test_v1net_pass2)


def test_base_refused():
    from simcode.v1net import infer
    with tempfile.TemporaryDirectory() as d:
        model_folder(f'{d}/model', stage='base')
        with pytest.raises(ValueError, match='intensity'):
            infer.load_model(f'{d}/model/v1net.pt', dev='cpu')


def test_run_end_to_end(monkeypatch):
    from simcode import run as R, table as SP
    from simcode.v1net import infer
    monkeypatch.setattr(infer, 'load_model', lambda w, m=None, dev='cuda', allow_base=False: (StandIn().to(dev), dict(stage='p2' if 'p2' in os.path.basename(w) else 'int')))
    with tempfile.TemporaryDirectory() as d:
        truth = movie_tif(f'{d}/m.tif'); model_folder(f'{d}/model', pass2=True)
        R.main(['--movie', f'{d}/m.tif', '--calib', CALIB, '--model', f'{d}/model', '--out', f'{d}/out', '--chunk', '240'])
        pe = json.load(open(f'{d}/out/pattern_est.json'))
        k0 = 2 * np.pi / PITCH      # the pixel grid cannot tell k from 2 pi - k without precise sub-pixel positions (the stand-in's centroids are rough): either is accepted
        for ang in '01':
            ke = 2 * np.pi / float(pe['k'][ang]['pitch_px'])
            assert min(abs(ke - k0), abs(ke - (2 * np.pi - k0))) < 0.1, pe['k'][ang]
        assert abs(float(pe['k']['0']['pitch_px']) - PITCH) < 0.05
        for t in SP.TABLES:
            T = SP.build_table(f'{d}/out', SP.TABLES[t][0], kind=SP.TABLES[t][1])[0]
            assert len(T['x']) > 100 and T['I'].shape == (len(T['x']), 6) and 'z' in T and 'sx' in T
        T2 = SP.build_table(f'{d}/out', 'est2', kind='solve')[0]; T1 = SP.build_table(f'{d}/out', 'est', kind='solve')[0]
        # pass 2 (the stand-in network again, with the illumination input accepted and ignored): the same rows as pass 1
        assert np.allclose(T2['x'], T1['x']) and (T2['p1_index'] == np.arange(len(T2['x']))).all()
        assert 'v1net pass 2' in open(f'{d}/out/log.txt').read()
        rec = json.load(open(f'{d}/out/run_config.json'))
        assert rec['status'] == 'done' and rec['settings']['v1net'].endswith('v1net.pt')
        # the solved positions are closer to the emitters than the network prior (the pattern information is used)
        tx = np.array([t[:2] for t in truth])
        def err(T):
            m = T['p'] > 0.9; xy = np.stack([T['x'][m], T['y'][m]], 1)
            return np.sqrt(np.median(((xy[:, None] - tx[None]) ** 2).sum(-1).min(1)))
        e_prior = err(dict(x=T1['x_prior'], y=T1['y_prior'], p=T1['p'])); e_solve = err(T1)
        print('median nearest-emitter distance prior', e_prior, 'solved', e_solve)
        assert e_solve <= e_prior + 0.02


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-x', '-q', '-s']))
