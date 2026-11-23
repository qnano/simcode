"""Optimizer of the network trainers (simcode.detector.train, simcode.emitter.train; CLI --opt).

  adamw  (default, unchanged): torch AdamW, weight decay 1e-4.
  lion   (2026-11-21, optional): Lion (lion-pytorch, `from lion_pytorch import Lion`; Chen et al. 2023), betas (0.9, 0.99), weight
         decay 1e-3 (= 10x AdamW's: Lion's update has a larger norm, so the usual rule is lr / 3-10 and weight decay x 3-10). The
         learning rate is the trainer's --lr as given: a caller switching to Lion passes a smaller --lr.
Schedules (make_scheduler; config key sched):
  onecycle (default, unchanged): torch OneCycleLR(max_lr = lr, pct_start = pct): cosine warm-up from lr / 25, cosine decay to
           ~0 over the fixed run length; also cycles betas[0].
  step     (2026-11-22): the original SIMCODE schedule (smlmtorch StepLR, step_size 30 epochs, gamma 0.5): constant lr,
           first multiplied by gamma at hold_steps (default step_every), then every step_every steps. The run can be stopped or extended
           at any halving."""
import torch

OPTIMIZERS = ('adamw', 'lion')
SCHEDULES = ('onecycle', 'step')
WEIGHT_DECAY = {'adamw': 1e-4, 'lion': 1e-3}
LION_BETAS = (0.9, 0.99)


def check_emitter_divergence(record):
    """Check the flushed log window. Step zero is a single startup observation."""
    fraction = record.get('nonfinite', 0)
    if record['step'] > 0 and fraction > 0.5:
        raise SystemExit(f"Emitter training diverged at step {record['step']}: "
                         f"{fraction:.2%} of losses in the last log window were non-finite (limit 50%).")


def make_optimizer(params, name, lr, weight_decay=None):
    """the optimizer `name` (OPTIMIZERS) over params at learning rate lr (weight_decay None: WEIGHT_DECAY[name])"""
    wd = WEIGHT_DECAY.get(name) if weight_decay is None else weight_decay
    if name == 'adamw':
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == 'lion':
        try:
            from lion_pytorch import Lion
        except ImportError as e:
            raise ImportError('--opt lion needs the lion-pytorch package (pip install lion-pytorch)') from e
        return Lion(params, lr=lr, betas=LION_BETAS, weight_decay=wd)
    raise ValueError(f'unknown optimizer {name!r}: one of {OPTIMIZERS}')


def make_scheduler(opt, cfg, steps):
    """the per-step learning-rate schedule of a trainer section cfg (keys sched, lr, pct; step: step_every, gamma)"""
    name = cfg.get('sched', 'onecycle')
    if name == 'onecycle':
        rates = cfg['lr'] if len(opt.param_groups) == 1 else [group['lr'] for group in opt.param_groups]
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rates, total_steps=steps + 1, pct_start=cfg['pct'])
    if name == 'step':
        every, gamma = int(cfg['step_every']), float(cfg.get('gamma', 0.5))
        hold = every if cfg.get('hold_steps') is None else int(cfg['hold_steps'])
        if every <= 0 or hold < 0:
            raise ValueError('step scheduling requires step_every > 0 and hold_steps >= 0')
        return torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 1.0 if s < hold else gamma ** (1 + (s - hold) // every))
    raise ValueError(f'unknown schedule {name!r}: one of {SCHEDULES}')
