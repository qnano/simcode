"""Pass 2 with a pattern-aware detection network (run_uncalibrated --v1net_det_pass2, model.json key v1net_det_pass2;
processing/v1net_alt_front.py det_prior). End to end on the first 3000 frames of a papersim movie (Dexp1, 40 x 40 px) with the m1809 chain (base_v4 +
jsolve_v4b): a V1NetD2 initialised from the base (zero illumination path = the base exactly) must reproduce pass 1 row for row, for both
position priors ('base': the base's pattern-free prior, 'net': the pass-2 network's own), so pass2det/pass1_* = pass1_*, the re-estimated
pattern = the pass-1 pattern and pass2_est2 = pass2_est (p1_row = the pass-1 out rows, no pass-2-only detections). Without the key the
pass-2 files are the pass-1 solve (unchanged). Needs CUDA and the m1809 model files."""
import json, os, sys, tempfile
import numpy as np
import pytest
torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

J = '/mnt/data/dmdsf/simcode2_out/v1net_m1809/jsolve_v4b/model'
PS = '/mnt/data/dmdsf/simcode2_out/papersim/Dexp1_v4psf_wsm3d'
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU'),
              pytest.mark.skipif(not (os.path.isdir(J) and os.path.isdir(PS)), reason='m1809 model files / papersim movie not available')]


def model_folder(d, prior=None):
    from simcode.v1net.model_d2 import V1NetD2
    os.makedirs(d)
    for f in ('v1net.pt', 'v1net.json', 'sigma_scale.json', 'calib_z0700.psf.zip', 'int.json'):
        os.symlink(os.path.realpath(f'{J}/{f}'), f'{d}/{f}')
    M = dict(v1net='v1net.pt', v1net_json='v1net.json', v1net_sigma_scale='sigma_scale.json', psf='calib_z0700.psf.zip', v1net_int='int.json')
    if prior:
        base = json.load(open(f'{J}/int.json'))['base']           # network A (the V1NetI of the folder has it as its frozen base)
        meta = json.load(open(os.path.join(os.path.dirname(base), 'v1net.json')))
        net = V1NetD2(**meta['model']); net.load_base(torch.load(base, map_location='cpu'))
        os.makedirs(f'{d}/d2'); torch.save(net.state_dict(), f'{d}/d2/v1net.pt')
        json.dump(dict(meta, stage='p2det'), open(f'{d}/d2/v1net.json', 'w'))
        # the step-0 network is the base: its sigma rescale is the base's (with prior 'net' the rows' sigmas are the network's)
        json.dump(dict(v1net='d2/v1net.pt', prior=prior, sigma_scale='sigma_scale.json'), open(f'{d}/det2.json', 'w'))
        M['v1net_det_pass2'] = 'det2.json'
    json.dump({'t': M}, open(f'{d}/model.json', 'w'))


@pytest.fixture(scope='module')
def movie():
    return f'{PS}/movie.tif'


def _run(movie, d, prior):
    from simcode import run as R
    model_folder(f'{d}/model', prior)
    R.main(['--movie', movie, '--calib', f'{PS}/calib_sim.json', '--model', f'{d}/model', '--out', f'{d}/out', '--chunk', '3000',
            '--nframes', '3000', '--crop', '0,0,40'])
    return f'{d}/out'


def _same(f1, f2, skip=()):
    with np.load(f1) as A, np.load(f2) as B:
        for k in A.files:
            if k in skip: continue
            assert k in B.files, k
            assert np.array_equal(A[k], B[k], equal_nan=True), (f1, k)


@pytest.mark.parametrize('prior', ['base', 'net'])
def test_step0_network_reproduces_pass1(movie, prior):
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    with tempfile.TemporaryDirectory() as d:
        o = _run(movie, d, prior)
        _same(f'{o}/pass1_0.npz', f'{o}/pass2det/pass1_0.npz')                 # the pass-2 rows = the pass-1 rows
        with np.load(f'{o}/pass2det/pass1_0.npz') as P2:
            assert (P2['p2_only'] == 0).all()
        P, P2 = torch.load(f'{o}/pattern_est.pt', weights_only=False), torch.load(f'{o}/pass2det/pattern_est.pt', weights_only=False)
        for k in ('k', 'phi', 'm', 'logrel', 'cmult'):
            assert np.array_equal(np.asarray(P[k]), np.asarray(P2[k])), k
        _same(f'{o}/pass2_est_0.npz', f'{o}/pass2_est2_0.npz', skip=('pattern', 'p1_row', 'p2_only'))
        with np.load(f'{o}/pass2_est2_0.npz') as E, np.load(f'{o}/pass1_0.npz') as P1:
            assert np.array_equal(E['p1_row'], np.flatnonzero(P1['out']))
        rec = json.load(open(f'{o}/run_config.json'))
        assert rec['status'] == 'done' and rec['settings']['v1net_det_pass2'].endswith('det2.json')
        assert 'pattern-aware detection network' in open(f'{o}/log.txt').read()


def test_option_off_is_the_pass1_solve(movie):
    with tempfile.TemporaryDirectory() as d:
        o = _run(movie, d, None)
        assert not os.path.exists(f'{o}/pass2det')
        assert 'v1net_det_pass2' not in json.load(open(f'{o}/run_config.json'))['settings']
        _same(f'{o}/pass2_est_0.npz', f'{o}/pass2_est2_0.npz', skip=('pattern', 'p1_row'))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-x', '-q', '-s']))
