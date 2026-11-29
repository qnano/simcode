"""Tests of unified Scheme A v4 (weight_mode='var_extra', w_frames='shared', learn_bg=False, huber_tau, w_ve)
in FourPiJointIntensitySolve (simcode/v1net/joint_fourpi.py)."""
import os
import sys
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if os.path.join(REPO, 'tests') not in sys.path:
    sys.path.insert(0, os.path.join(REPO, 'tests'))

WORK4PI = os.environ.get('WORK4PI', '/home/jc/simcode2/out/fourpi_pol_retrain')


def _get_lut():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from test_fourpi_joint import _lut
    lut = _lut(WORK4PI)
    if lut is None:
        pytest.skip(f'4Pi PSF not found under {WORK4PI}')
    return lut


def _rand_init_wout(J, scale=0.5, seed=7):
    g = torch.Generator(device=J.wout.weight.device).manual_seed(seed)
    with torch.no_grad():
        J.wout.weight.normal_(0.0, scale, generator=g)
        J.wout.bias.normal_(0.0, scale, generator=g)


@pytest.mark.parametrize('solve_mode', ['field', 'local'])
def test_fourpi_var_extra_frame_symmetry(solve_mode):
    """Permuting the T=6 frames + b0 must leave var_extra, ve_ratio, Vf, m, and W strictly invariant,
    and permute Y identically (up to float32 machine precision)."""
    lut = _get_lut()
    from test_fourpi_joint import _scene
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve
    frames, _, b0, det, _, _ = _scene(lut, nw=2, sep=1.8, noise=True, seed=31, H=40)
    J = FourPiJointIntensitySolve(solve=solve_mode, weight_mode='var_extra', w_frames='shared',
                    learn_bg=False, huber_tau=3.5, bf16=False).cuda().eval()
    J.lut = lut
    _rand_init_wout(J, scale=0.8, seed=11)

    perm = torch.tensor([4, 1, 5, 0, 3, 2], device='cuda')
    with torch.no_grad():
        o1 = J(frames, b0, det)
        o2 = J(frames[:, perm], b0[:, perm], det)

    assert o1['W'].dim() == 5, f"expected 5-D shared windows, got {o1['W'].shape}"
    for k in ('var_extra', 've_ratio', 'm', 'W'):
        rel = float((o1[k] - o2[k]).abs().max() / o1[k].abs().max().clamp(min=1e-9))
        assert rel < 2e-5, f'{solve_mode} {k} frame-permutation rel diff {rel}'
    rel_Y = float((o1['Y'][:, perm] - o2['Y']).abs().max() / o1['Y'].abs().max().clamp(min=1e-9))
    assert rel_Y < 2e-5, f'{solve_mode} Y frame-permutation rel diff {rel_Y}'
    assert (o1['eta'] == 0).all()
    assert (o1['ve_ratio'] >= 0).all() and (o1['ve_ratio'] <= 20.0 + 1e-6).all()
    assert (o1['m'] <= 1e-6).all()


def test_fourpi_var_extra_init_and_roundtrip():
    """At init, ve_ratio ~= softplus(-3)^2 ~= 0.0024 (starts near plain Poisson WLS); kwargs round-trips cleanly."""
    lut = _get_lut()
    from test_fourpi_joint import _scene
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve
    frames, _, b0, det, _, _ = _scene(lut, nw=1, sep=2.5, noise=True, seed=19, H=40)
    J = FourPiJointIntensitySolve(solve='field', weight_mode='var_extra', w_frames='shared',
                    learn_bg=False, huber_tau=3.5, bf16=False).cuda().eval()
    J.lut = lut
    with torch.no_grad():
        o = J(frames, b0, det)
    assert float(o['ve_ratio'].max()) < 0.01
    J2 = FourPiJointIntensitySolve(**J.kwargs()).cuda().eval()
    J2.load_state_dict(J.state_dict())
    J2.lut = lut
    with torch.no_grad():
        o2 = J2(frames, b0, det)
    assert torch.allclose(o['Y'], o2['Y'], atol=1e-6)


def test_fourpi_var_extra_exact_windows_wsum_and_dense_ref():
    """Noise-free close pair: identity response, Wsum=(0..0,1), and dense float64 sandwich match including var_extra."""
    lut = _get_lut()
    from test_fourpi_joint import _scene
    from test_fourpi_field import _dense_reference
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve, project
    frames, _, b0, det, own, _ = _scene(lut, nw=2, sep=1.6, noise=False, seed=23, H=40)
    torch.manual_seed(17)
    J = FourPiJointIntensitySolve(solve='field', weight_mode='var_extra', w_frames='shared',
                    learn_bg=False, huber_tau=3.5, bf16=False).cuda().eval()
    J.lut = lut
    _rand_init_wout(J, scale=0.6, seed=17)
    with torch.no_grad():
        o = J(frames, b0, det)
        Ys = project(o['W'], own)
        # Identity response on noise-free scene (exact up to patch truncation of far tails)
        err_rel = float((o['Y'][..., 0] - Ys[..., 0]).abs().max() / Ys[..., 0].abs().max())
        assert err_rel < 5e-3, f'unexpected response error {err_rel}'
        flat = o['Wsum'][..., -1]
        others = o['Wsum'][..., :-1]
        assert float((flat - 1).abs().max()) < 1e-3, f'Wsum flat err {float((flat - 1).abs().max())}'
        assert float(others.abs().max()) < 3e-2, f'Wsum others err {float(others.abs().max())}'

        # Dense float64 check of Y and sandwich covariance S (with var_extra in pixel variance!)
        g = o['geo']
        A, r = J.field_system(g, o['Vf'], o['Vf']*(frames - o['bgmap']))
        u, _ = J.field_ls(A, r, inverse=False)
        m1, _ = J.field_model(g, u, frames.shape)
        mu1_eff = o['bgmap'] + m1 + o['var_extra'].expand_as(frames)
        ud, _, Sfull = _dense_reference(J, g, o['Vf'], o['bgmap'], mu1_eff, frames)
        Yref = ud.permute(0, 3, 1, 2)[g['b'][:, None], g['Rexp']].permute(0, 2, 3, 1)
        Sref = Sfull.permute(0, 3, 4, 1, 2)[g['b'][:, None, None], g['Rexp'][:, :, None], g['Rexp'][:, None, :]].permute(0, 3, 4, 1, 2)
        eY = float((o['Y'].double() - Yref).abs().max() / Yref.abs().max())
        eS = float((o['S'].double() - Sref).abs().max() / Sref.abs().max())
        assert eY < 1e-3, f'Y dense ref err {eY}'
        assert eS < 5e-3, f'S dense ref err {eS}'


def test_fourpi_var_extra_chunks_and_gradients():
    """Chunked forward_field matches single-batch; fourpi_intensity_solve_loss with w_ve has finite non-zero gradients."""
    lut = _get_lut()
    from test_fourpi_joint import _scene
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve, fourpi_intensity_solve_loss, collapse_monitors
    frames, _, b0, det, own, _ = _scene(lut, nw=3, sep=1.8, noise=True, seed=29, H=40)
    J = FourPiJointIntensitySolve(solve='field', weight_mode='var_extra', w_frames='shared',
                    learn_bg=False, huber_tau=3.5, bf16=False).cuda()
    J.lut = lut
    _rand_init_wout(J, scale=0.4, seed=5)

    with torch.no_grad():
        J.field_mem_gb = 4.0
        o1 = J(frames, b0, det)
        J.field_mem_gb = 1e-6   # force 1 window per chunk
        o2 = J(frames, b0, det)
    for k in ('Y', 'W', 'Lb', 'var_extra', 've_ratio'):
        rel = float((o1[k] - o2[k]).abs().max() / o1[k].abs().max().clamp(min=1e-9))
        assert rel < 1e-3, f'chunk diff {k}: {rel}'

    # Gradients + collapse monitors
    J.field_mem_gb = 4.0
    o = J(frames, b0, det)
    ie = torch.arange(len(det['z']), device='cuda')
    loss, parts = fourpi_intensity_solve_loss(o, ie, own, bg_true=b0, w_bg=0.0, w_solve=0.0,
                                     w_slope=10.0, slope_bins=(0, 2000, 4000),
                                     learn_bg=False, slope_chan='linear', w_ve=0.02)
    assert 've' in parts and parts['ve'] >= 0.0
    loss.backward()
    assert J.wout.weight.grad is not None and float(J.wout.weight.grad.abs().sum()) > 0
    assert all(bool(torch.isfinite(p.grad).all()) for p in J.parameters() if p.grad is not None)
    cm = collapse_monitors(o, det, ie, b0, J.logw_clamp)
    assert all(k in cm for k in ('ve_median', 've_p95', 've_at_bound', 'logw_median'))


def test_fourpi_var_extra_border_detection():
    """Detections near the crop border (where valid==0 pixels exist in the patch) must keep V > 0 and finite a_head/Lb."""
    lut = _get_lut()
    from test_fourpi_joint import _scene
    from simcode.intensity_solve.fourpi import FourPiJointIntensitySolve
    frames, _, b0, det, _, _ = _scene(lut, nw=1, sep=2.0, noise=True, seed=41, H=40)
    # Move first detection right onto the border (ctr = 1 -> patch extends outside [0, H))
    det = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in det.items()}
    det['ctr'][0] = 1
    det['x'][0] = 1.0
    det['y'][0] = 1.0
    J = FourPiJointIntensitySolve(solve='field', weight_mode='var_extra', w_frames='shared',
                    learn_bg=False, huber_tau=3.5, bf16=False).cuda().eval()
    J.lut = lut
    with torch.no_grad():
        o = J(frames, b0, det)
    assert not bool(o['patches']['valid'][0].all()), 'expected out-of-border pixels in patch'
    for k in ('Y', 'W', 'S', 'L0', 'Lb', 'a_head', 'var_extra', 've_ratio'):
        assert bool(torch.isfinite(o[k]).all()), f'non-finite {k} on border detection'
