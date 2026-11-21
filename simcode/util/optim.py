"""Optimizer of the network trainers (simcode.detector.train, simcode.emitter.train; CLI --opt).

  adamw  (default, unchanged): torch AdamW, weight decay 1e-4.
  lion   (2026-11-21, optional): Lion (lion-pytorch, `from lion_pytorch import Lion`; Chen et al. 2023), betas (0.9, 0.99), weight
         decay 1e-3 (= 10x AdamW's: Lion's update has a larger norm, so the usual rule is lr / 3-10 and weight decay x 3-10). The
         learning rate is the trainer's --lr as given: a caller switching to Lion passes a smaller --lr.
Both are driven by the same one-cycle schedule (torch OneCycleLR, which also cycles betas[0] for both)."""
import torch

OPTIMIZERS = ('adamw', 'lion')
WEIGHT_DECAY = {'adamw': 1e-4, 'lion': 1e-3}
LION_BETAS = (0.9, 0.99)


def make_optimizer(params, name, lr):
    """the optimizer `name` (OPTIMIZERS) over params at learning rate lr"""
    if name == 'adamw':
        return torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY['adamw'])
    if name == 'lion':
        try:
            from lion_pytorch import Lion
        except ImportError as e:
            raise ImportError('--opt lion needs the lion-pytorch package (pip install lion-pytorch)') from e
        return Lion(params, lr=lr, betas=LION_BETAS, weight_decay=WEIGHT_DECAY['lion'])
    raise ValueError(f'unknown optimizer {name!r}: one of {OPTIMIZERS}')
