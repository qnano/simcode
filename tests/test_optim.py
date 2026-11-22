"""simcode/util/optim.py (trainer CLI --opt): AdamW stays the default with the unchanged weight decay; Lion is built with its betas /
weight decay and takes a step under the trainers' one-cycle schedule; both trainers expose --opt with default adamw."""
import re, pathlib
import pytest
import torch
from simcode.util.optim import check_emitter_divergence, make_optimizer, make_scheduler, WEIGHT_DECAY, OPTIMIZERS

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _step(opt, p):
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]['lr'], total_steps=11, pct_start=0.1)
    p0 = p.detach().clone()
    for _ in range(3):
        opt.zero_grad(); (p ** 2).sum().backward(); opt.step(); sched.step()
    return p0, p.detach()


def test_adamw_default_unchanged():
    p = torch.nn.Parameter(torch.ones(5))
    o = make_optimizer([p], 'adamw', 1e-3)
    assert isinstance(o, torch.optim.AdamW) and o.param_groups[0]['weight_decay'] == 1e-4 == WEIGHT_DECAY['adamw']
    p0, p1 = _step(o, p)
    assert (p1 < p0).all()


def test_lion():
    pytest.importorskip('lion_pytorch')
    from lion_pytorch import Lion
    p = torch.nn.Parameter(torch.ones(5))
    o = make_optimizer([p], 'lion', 1e-4)
    g = o.param_groups[0]
    assert isinstance(o, Lion) and g['weight_decay'] == 1e-3 and tuple(g['betas'])[1] == 0.99
    p0, p1 = _step(o, p)
    assert (p1 < p0).all()


def test_unknown():
    with pytest.raises(ValueError):
        make_optimizer([torch.nn.Parameter(torch.ones(1))], 'sgd', 1e-3)


@pytest.mark.parametrize('hold,expected', [
    (None, [1., 1., .5, .5, .25, .25, .125]),
    (3, [1., 1., 1., .5, .5, .25, .25]),
    (0, [.5, .5, .25, .25, .125, .125, .0625]),
])
def test_step_hold(hold, expected):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.)
    cfg = dict(sched='step', step_every=2, gamma=.5)
    if hold is not None:
        cfg['hold_steps'] = hold
    scheduler = make_scheduler(opt, cfg, steps=len(expected))
    for lr in expected:
        assert opt.param_groups[0]['lr'] == lr
        opt.step()
        scheduler.step()


def test_emitter_divergence_at_log_boundary():
    check_emitter_divergence(dict(step=0, nonfinite=1.0))
    check_emitter_divergence(dict(step=200))
    check_emitter_divergence(dict(step=400, nonfinite=100 / 200))
    with pytest.raises(SystemExit, match='step 600: 50.50%.*non-finite'):
        check_emitter_divergence(dict(step=600, nonfinite=101 / 200))


@pytest.mark.parametrize('trainer', ['simcode/detector/train.py', 'simcode/emitter/train.py'])
def test_cli_flag(trainer):
    s = (ROOT / trainer).read_text()
    assert re.search(r"add_argument\('--opt', default='adamw', choices=\('adamw', 'lion'\)\)", s)
    assert 'torch.optim.AdamW(' not in s and s.count('make_optimizer(') >= 2
    assert set(OPTIMIZERS) == {'adamw', 'lion'}
