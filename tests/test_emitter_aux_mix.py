"""Whole-field supervision, including missed emitters, borders, and disabled replay."""
import pytest
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from unittest.mock import patch

import torch

from simcode.emitter import aux_mix, model
from simcode.emitter import candidate_mix


ROOT = Path(__file__).resolve().parents[1]


def test_entire_pixel_mixture():
    head = model.build_emitter(dict(trunk='unet2', T=3, unet_ch=[8, 12, 16], aux_mix=1), False)
    layer = head.aux_layer
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
        layer.bias[7:9] = 2.  # wide x/y: far pixels carry appreciable probability
    store = torch.zeros(1, 17, 29, 29)
    gt = dict(x=torch.tensor([.2]), y=torch.tensor([.1]), z=torch.zeros(1),
              phot=torch.zeros(1, 3), onf=torch.ones(1, 3), fov=torch.tensor([0]))
    _, nll, _ = aux_mix.mixture_terms(head, store, gt, gt['z'], 0)
    xy = torch.cartesian_prod(torch.arange(9), torch.arange(9))
    spatial = torch.distributions.Normal(xy.float(), math.exp(2)).log_prob(torch.tensor([.2, .1])).sum(1)
    expected = math.log(81) - spatial.logsumexp(0) + 2*math.log(2*math.pi) + 3*math.log(1000)
    torch.testing.assert_close(nll, expected)


def test_sparse_candidate_joint_density():
    # Two truths share two low-confidence candidates, one truth is missed, another lies in the halo.
    gt = dict(x=torch.tensor([3.2, 3.6, 8., .5]), y=torch.full((4,), 3.),
              fov=torch.tensor([0, 0, 1, 0]), onf=torch.ones(4, 2), phot=torch.tensor([[2., 7.]]*4))
    c = dict(x=torch.tensor([2., 5., 8.]), y=torch.full((3,), 3.), b=torch.tensor([0, 0, 0]),
             ix=torch.tensor([2, 5, 8]), iy=torch.tensor([3, 3, 3]), logit=torch.tensor([-1., -.4, -torch.inf]))
    rows, g, k, hard, missed = candidate_mix.neighborhoods(c, gt, None, (2, 12, 12), 1)
    assert (len(rows['x']), len(g), len(hard), missed) == (2, 4, 0, 1)
    z = torch.tensor([.2, 1.3, 0., 0.])
    o = dict(x=rows['x'].clone().requires_grad_(), y=rows['y'], z=torch.tensor([.1, .9]),
             lsxy=torch.tensor([[.1, -.2], [.2, .1]]), bz=torch.tensor([[.2, .3], [-.3, .2]]),
             lsz=torch.tensor([.1, -.1]), I=torch.tensor([[1., 6.], [1., 8.]]),
             C=torch.tensor([[[.4, .3], [.7, -.2]]]*2), L=torch.tensor([[[2., 0.], [.4, 1.5]]]*2))
    lp = torch.nn.functional.logsigmoid(rows['logit']).requires_grad_()
    actual = candidate_mix.nll(o, gt, z, g, k, lp)
    tri = torch.zeros(2, 5, 5)
    tri[:, :2, :2] = o['lsxy'].exp().diag_embed()
    tri[:, 2, :2] = o['bz'] * o['lsxy'].exp()
    tri[:, 2, 2] = o['lsz'].exp()
    tri[:, 3:, :2] = o['C']
    tri[:, 3:, 3:] = o['L']
    mu = torch.cat((torch.stack([o[a] for a in ('x', 'y', 'z')], 1), o['I']), 1)
    truth = torch.cat((torch.stack((gt['x'], gt['y'], z), 1), gt['phot']), 1)[:2]
    dist = torch.distributions.MultivariateNormal(mu, scale_tril=tri)
    expected = -(lp.log_softmax(0) + dist.log_prob(truth[:, None])).logsumexp(1).mean()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert o['x'].grad.isfinite().all() and o['x'].grad.abs().min() > 0 and lp.grad is None


def test_likelihood_at_border_and_in_empty_field():
    # Two 2x2 cores with zero means/log SDs and p=1/2. Only one emitter
    # is active in the centre frame; keep its fractional coordinate at the edge.
    head = model.build_emitter(dict(trunk='dense', T=3, ch=8, head_ch=4, aux_mix=1), False)
    torch.nn.init.zeros_(head.aux_layer.weight)
    torch.nn.init.zeros_(head.aux_layer.bias)
    store = torch.zeros(2, 5, 26, 26)
    gt = dict(fov=torch.tensor([0, 1, 1]), x=torch.tensor([3.8, 4., 2.]),
              y=torch.tensor([3., 2., 2.]), phot=torch.tensor([[100., 0., 200.]] * 3),
              onf=torch.tensor([[1., .01, 1.], [1., 1., 1.], [1., 0., 0.]]))
    z = torch.tensor([.5, 1., 1.])
    c, m, n = aux_mix.mixture_terms(head, store, gt, z, 2, centre_frame=True)
    assert n == 1
    expected_count = (.5 * (1 + 4) / 2) + .5 * math.log(2 * math.pi)
    torch.testing.assert_close(c, torch.tensor(expected_count))
    # Independent evaluation in native photon units, including all four valid
    # components exactly once despite the emitter rounding outside the core.
    truth = torch.tensor([3.8, 3., .5, 100., 0., 200.])
    sd = torch.tensor([1., 1., 1., 1000., 1000., 1000.])
    means = torch.tensor([[x, y, 0., 0., 0., 0.] for x in (2., 3.) for y in (2., 3.)])
    log_pdf = torch.distributions.Normal(means, sd).log_prob(truth).sum(1)
    torch.testing.assert_close(m, math.log(4) - torch.logsumexp(log_pdf, 0))
    assert aux_mix.mixture_terms(head, store, gt, z, 2)[2] == 2
    gt['onf'].zero_()
    c, m, n = aux_mix.mixture_terms(head, store, gt, z, 2)
    assert n == 0 and m.item() == 0 and torch.isfinite(c)
    (c + m).backward()
    assert head.aux_layer.bias.grad[0] > 0


def test_candidate_training_without_a_hard_match():
    from types import SimpleNamespace
    from simcode.emitter import train
    head = model.build_emitter(dict(trunk='unet2', T=3, unet_ch=[8, 12, 16], head_ch=8,
                                    frame_ch=4, bf16=0, readout='free'), False)
    monitor = train.loop.EmitterMonitor(head)
    args = SimpleNamespace(aux_mix=0., cand_mix=True, halo=2)
    sim = SimpleNamespace(focus=0., c={'pixelsize_um': 1.})
    xy = torch.tensor([16.])
    c = dict(b=torch.tensor([0]), ix=xy.long(), iy=xy.long(), x=xy, y=xy, logit=torch.tensor([-.6]))
    gt = dict(x=xy+1.5, y=xy, z=torch.ones(1), fov=c['b'], onf=torch.ones(1, 3), phot=torch.ones(1, 3))
    batch = dict(frames=torch.ones(1, 3, 32, 32), gt=gt)
    nbr = torch.zeros(1, 2, 32, 32)
    logits = torch.full((1, 32, 32), -.6)

    def objective():
        return train.loop.emitter.training_objective(args, head, None, batch, None, c, None, nbr, logits, None, lambda z:z, monitor)

    loss, rec, out, targets, _ = objective()
    assert rec['mix_covered'] == 1 and rec['mix_skipped'] == rec['n'] == 0
    assert out is None and targets is None
    loss.backward()
    assert head.out.bias.grad.abs().sum() > 0
    gt['x'] = xy+3
    loss, rec, *_ = objective()
    assert loss is None and rec['mix_covered'] == 0 and rec['mix_skipped'] == 1


def test_region_gradient_and_candidate_inference():
    for trunk in ('dense', 'unet1', 'unet2'):
        args = dict(trunk=trunk, T=3, ch=8, head_ch=8, unet_ch=[8, 12, 16], frame_ch=4, bf16=0)
        torch.manual_seed(123)
        baseline = model.build_emitter(args, True)
        torch.manual_seed(123)
        head = model.build_emitter(dict(args, aux_mix=.1), True)
        frames = torch.rand(1, 3, 64, 64)
        nbr = torch.rand(1, 2, 64, 64)
        il = torch.rand(1, 6, 64, 64)
        features = model.shared_features(head, frames, nbr, il)
        features.retain_grad()
        gt = dict(fov=torch.tensor([0, 0, 0]), x=torch.tensor([11.9, 12., 52.]), y=torch.full((3,), 30.),
                  phot=torch.ones(3, 3), onf=torch.ones(3, 3))
        count, mix, n = aux_mix.mixture_terms(head, features, gt, torch.zeros(3), 5)
        assert n == 1
        (count + mix).backward()
        grad = features.grad[0, :-1].abs().sum(0)
        assert torch.count_nonzero(grad) == 40**2 and (grad[22:62, 22:62] > 0).all()
        assert not features.grad[:, -1].any()
        projection = head.project if trunk == 'dense' else head.context.output
        assert projection.weight.grad.abs().sum() > 0
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad(), patch.object(model, 'dev', 'cpu'):
            ck = Path(tmp) / 'head.pt'
            torch.save(dict(args=dict(args, aux_mix=.1), model=head.state_dict()), ck)
            loaded = model.load(str(ck))
            baseline.eval()
            b = torch.tensor([0]); ix = torch.tensor([23]); x = ix.float()
            inputs = (None, frames, il, b, ix, ix, x, x, nbr, torch.tensor([.7]))
            assert not hasattr(loaded, 'aux_layer')
            out = model.apply_to_candidates(loaded, *inputs)
            expected = model.apply_to_candidates(baseline, *inputs)
            assert all(torch.equal(v, expected[k]) for k, v in out.items())


def legacy(module, revision):
    path = module.__name__.replace('.', '/') + '.py'
    code = subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}', '-C', str(ROOT),
                                    'show', revision + ':' + path])
    old = types.ModuleType(module.__name__)
    exec(compile(code, path, 'exec'), old.__dict__)
    return old


def replay(revision):
    from simcode.benchmark.training_halo import fixture
    from simcode.emitter import train as trainer
    torch.use_deterministic_algorithms(True, warn_only=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        ck = folder / 'det.pt'
        fixture(ck)
        argv = ['--calib', 'models/g13/calib_gauss1.3.psf.zip', '--illum', '0', '--hold', '', '--batch', '2',
                '--steps', '2', '--dens', '0.01,0.02', '--emitter_arch', 'dense', '--trunk', 'unet2',
                '--unet_ch', '8', '16', '24', '--head_ch', '8', '--halo', '4', '--size', '32',
                '--detector', str(ck), '--out', str(folder / 'training')]
        old = legacy(trainer, revision)
        # The pre-aux model used nondeterministic CUDA pooling. Isolate its trainer from
        # that kernel change, and compare both archived trainer and model for master.
        if revision == '4f3e051':
            old_model = legacy(model, revision)
            for name, value in list(vars(old).items()):
                if getattr(value, '__module__', None) == model.__name__:
                    setattr(old, name, getattr(old_model, name))
        side = ['--eval_every', '0'] if hasattr(trainer.loop, 'side_rng') else []   # TensorBoard validation (own RNG) also calls loss_terms
        results = []
        for module, flags in ((old, []), (trainer, ['--aux_mix', '0', '--smoke'] + side)):
            losses = []
            owner = module.loop.emitter if module is trainer else module
            criterion = owner.loss_terms

            def capture(*args):
                loss, rec = criterion(*args)
                losses.append(loss.detach().cpu())
                return loss, rec

            with patch.object(owner, 'loss_terms', capture):
                module.main(argv + flags)
            checkpoint = folder / 'training/final.pt'
            results.append((losses, torch.load(checkpoint, map_location='cpu', weights_only=False)))
            checkpoint.unlink()
        (a, left), (b, right) = results
        assert len(a) == len(b) == 3 and torch.equal(torch.stack(a), torch.stack(b))
        # options added after the archived trainer: absent there, and only at the defaults that reproduce its behaviour
        added = dict(hold_steps=None, photon_scale=1.0, bgr=None, no_bright_tail=False,   # 86c01ccd, 86c01ccd, 3738ec34, 86c01ccd
                     image_every=2000)                                                    # bfad7c9a (TensorBoard)
        extra = {k: v for k, v in right['args'].items() if k not in left['args']}
        assert extra == added, extra
        assert right['args'].get('eval_every') == (0 if side else left['args']['eval_every'])   # the flag set above, not an argument difference
        same = {k: v for k, v in right['args'].items() if k not in added and k != 'eval_every'}
        assert same == {k: v for k, v in left['args'].items() if k != 'eval_every'}, 'args differ'
        assert left['step'] == right['step']
        assert left['model'].keys() == right['model'].keys()
        assert all(torch.equal(v, right['model'][k]) for k, v in left['model'].items())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_disabled_training_and_checkpoints_exact():
    subprocess.run([sys.executable, __file__], check=True, cwd=ROOT,
                   env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_unmatched_pass2_updates_trunk_and_evaluates_truth():
    from simcode import config
    from simcode.benchmark.training_halo import fixture
    from simcode.emitter import train
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        detector, initial = folder / 'det.pt', folder / 'p1.pt'
        fixture(detector)
        args = dict(emitter_arch='dense', ch=16, head_ch=8)
        base = model.build_emitter(args, False)
        torch.save(dict(model=base.state_dict(), args=args), initial)
        hold = train.make_pattern_hold
        with patch.object(config, 'DETECTOR', str(detector)), patch.object(config, 'EMITTER', str(initial)), \
             patch.object(train, 'make_pattern_hold', lambda gen, **kw: hold(gen, n=1, nb=2, **kw)), \
             patch.object(train.loop.emitter, 'match_gt', return_value=None), patch.object(train.loop, 'save', torch.save):
            train.main(['--smoke', '--illum', '1', '--detector', str(detector), '--init', str(initial), '--out', tmp,
                        '--calib', 'models/g13/calib_gauss1.3.psf.zip', '--emitter_arch', 'dense', '--ch', '16',
                        '--head_ch', '8', '--steps', '1', '--batch', '2', '--size', '32', '--halo', '4',
                        '--eval_every', '1', '--dens', '0.01,0.02', '--aux_mix', '.1'])
        rows = [json.loads(line) for line in (folder / 'log.jsonl').read_text().splitlines()]
        assert len(rows) == 2 and all(r['n'] == 0 and r['aux_emitters'] > 0 and r['loss'] > 0 for r in rows)
        assert json.loads((folder / 'eval.jsonl').read_text())['step'] == 1
        state = torch.load(folder / 'final.pt', weights_only=False, map_location='cpu')['model']
        assert not torch.equal(state['project.weight'], base.project.weight)
        assert torch.equal(state['condition.weight'], base.condition.weight)


if __name__ == '__main__':
    replay('1b98fda')
    replay('4f3e051')
