"""DecodeTrainer: published configuration (paper dec_m25v6 / make_param), LR warm-up, input layout (needs ~/decode2 and a GPU-free CPU run)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path.home()/'decode2'
pytestmark = pytest.mark.skipif(not (ROOT/'decode').exists(), reason='DECODE fork not installed')


def _packet(rng, b=4, size=48, halo=8, n=12):
    h = size + 2*halo
    frames = (rng.poisson(20, (b, 3, h, h))).astype(np.float32)
    bg = np.full((b, 3, h, h), 20., np.float32)
    fov = rng.integers(0, b, n)
    xy = rng.uniform(halo, h-halo-1, (n, 2))
    phot = np.stack([rng.uniform(300, 3000, n)]*2, 1)
    return dict(frames=frames, bg=bg, halo=halo, target_frames=np.array([1]), gt_x=xy[:, 0], gt_y=xy[:, 1],
                gt_z=rng.uniform(-.5, .5, n), gt_phot=phot, gt_fov=fov, gt_id=np.arange(n),
                gt_onf=np.ones((n, 2)), min_on=1, min_phot=0., gt_label=np.ones(n, bool))


def _stream(seed):
    from examples.baselines import decode_replay as R
    class Stream(R.Live):
        generator_seed = 1
        def __init__(self, seed): self.rng = np.random.default_rng(seed)
        def packets(self, n, seed=None):
            return [_packet(self.rng) for _ in range(n)]
    return Stream(seed)


def _trainer(seed=0):
    sys.path.insert(0, str(ROOT))
    from examples.baselines import decode_replay as R
    torch.manual_seed(seed)
    return R, R.DecodeTrainer(ROOT/'decode/utils/reference_files/reference.yaml', _stream(1), _stream(2), 'cpu', dict(lr=6e-4, patience=20, cooldown=10))   # as the live command: --lr 6e-4 --patience 20 --cooldown 10


def test_published_configuration():
    R, T = _trainer()
    hp = T.params.HyperParameter
    assert hp.arch_param.depth_union == 2 and hp.arch_param.init_custom is True
    ap = hp.arch_param
    assert (ap.activation, ap.depth_shared, ap.num_shared, ap.initial_features, ap.inter_features) == ('ELU', 2, 2, 48, 48)
    assert ap.norm is None and ap.pool_mode == 'StrideConv' and ap.upsample_mode == 'nearest'
    assert hp.channels_in == 3 and hp.optimizer == 'AdamW' and hp.opt_param.lr == 6e-4 and hp.opt_param.weight_decay == 0.1
    assert hp.grad_mod and hp.learning_rate_scheduler == 'ReduceLROnPlateau'
    assert (hp.learning_rate_scheduler_param.factor, hp.learning_rate_scheduler_param.patience,
            hp.learning_rate_scheduler_param.cooldown) == (0.5, 20, 10)
    assert hp.emitter_label_photon_min == 100 and hp.auto_restart_param.num_restarts == 5
    assert sum(p.numel() for p in T.net.parameters()) == 3455061       # paper make_param network (depth_union 2)


def test_warmup_schedule():
    from examples.baselines import decode_replay as R
    base = 6e-4
    assert R.WARMUP == 512
    assert R.warmup_lr(base, 0) == pytest.approx(base/100)
    assert R.warmup_lr(base, 256) == pytest.approx(base*(0.01 + 0.99*0.5))
    assert R.warmup_lr(base, 511) == pytest.approx(base*(0.01 + 0.99*511/512))
    assert R.warmup_lr(base, 512) == base
    assert R.warmup_lr(base, 513) is None


def test_warmup_applied_to_optimizer():
    R, T = _trainer()
    seen = []
    for n in range(515):
        for g in T.opt.param_groups: g['lr'] = 123.      # a scheduler change after the warm-up must survive
        T.opt.step()
        seen.append(T.opt.param_groups[0]['lr'])
    assert seen[0] == pytest.approx(6e-6) and seen[256] == pytest.approx(6e-4*(0.01 + 0.99*0.5))
    assert seen[512] == 6e-4 and seen[513] == 123.


def test_init_layout_and_finite_loss():
    R, T = _trainer()
    q = T.valid[0]
    x = T.frame_scale.forward(torch.from_numpy(q.frames).float())
    assert x.unsqueeze(2).shape[1:3] == (3, 1)          # (B, ch_in, 1, H, W)
    T.net.eval()
    with torch.no_grad():
        o = T.net(x.unsqueeze(2))
    assert o.shape[1] == 10 and o.shape[2:] == x.shape[2:]
    assert torch.isfinite(T.objective(q))
    assert T.emitter_avg > 0


def test_scaling_uses_nominal_background_range():
    """input_offset / bg_max follow DECODE's autoset_scaling on the recipe's NOMINAL bg range (mid, 1.2 x max), not on the extremes of the sampled bg maps."""
    sys.path.insert(0, str(ROOT))
    from examples.baselines import decode_replay as R
    S = _stream(1)
    S.bg_range = (6., 80.)
    T = R.DecodeTrainer(ROOT/'decode/utils/reference_files/reference.yaml', S, _stream(2), 'cpu', dict(lr=6e-4))
    assert T.params.Scaling.input_offset == pytest.approx(43.) and T.params.Scaling.bg_max == pytest.approx(96.)
    S.bg_range = None                                     # no recipe range: the sampled maps (20 everywhere here)
    T = R.DecodeTrainer(ROOT/'decode/utils/reference_files/reference.yaml', S, _stream(2), 'cpu', dict(lr=6e-4))
    assert T.params.Scaling.input_offset == pytest.approx(20.) and T.params.Scaling.bg_max == pytest.approx(24.)
    from simcode.simulate.scenes import sim_scene_source  # the live classes expose the range of their stored config / recipe
    assert hasattr(R.Live, 'packets') and 'bg_range' in R.Live.__init__.__code__.co_names and 'bg_range' in R.SimLive.__init__.__code__.co_names


def test_dead_network_restarts():
    """p logits clamped at -8 everywhere = zero gradient, absorbing: detected within DEAD_CHECK steps and re-initialised (DECODE auto-restart)."""
    R, T = _trainer()
    assert not T._dead() or T.net is not None
    head = T.net.output_layer.mt_heads[0].out_conv
    with torch.no_grad():
        head.weight.zero_(); head.bias.fill_(-50.)
    assert T._dead()
    q = T.valid[0]
    assert q.halo > 0                                    # p outside the supervised square (halo) is not part of the check
    for n in range(R.DEAD_CHECK):
        T.update(n, q)
    assert T.restarts == 1 and T._start == R.DEAD_CHECK and not T._dead()


def test_init_custom_override_and_geometry_options():
    """init_custom is overridable (the running tubulin DECODE uses False); Live / SimLive take size / halo (DECODE geometry: 40 / 0)."""
    sys.path.insert(0, str(ROOT))
    from examples.baselines import decode_replay as R
    T = R.DecodeTrainer(ROOT/'decode/utils/reference_files/reference.yaml', _stream(1), _stream(2), 'cpu', dict(lr=6e-4, init_custom=False))
    assert T.params.HyperParameter.arch_param.init_custom is False
    import inspect
    for cls in (R.Live, R.SimLive):
        assert {'size', 'halo'} <= set(inspect.signature(cls.__init__).parameters)


def test_cli_geometry_options():
    """--size / --halo / --init-custom reach the live streams and the trainer (defaults unchanged: None)."""
    import inspect
    from examples.baselines import decode_replay as R
    src = inspect.getsource(R.main)
    for flag in ('--size', '--halo', '--init-custom'):
        assert f"'{flag}'" in src
    assert 'size=args.size, halo=args.halo' in src and 'init_custom=None if args.init_custom is None' in src
