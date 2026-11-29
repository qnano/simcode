from collections import Counter
from types import SimpleNamespace
import torch
from simcode.processing.front import WidefieldFront


def test_c_reports_background_used_in_low_probability_residual():
    f = WidefieldFront.__new__(WidefieldFront)
    f.stats, f.p_joint, f.solve_mode, f.cfg = Counter(), .5, 'soft', {}
    f.JFc = None
    frames = torch.ones(1, 6, 8, 8)
    class Readout:
        def __call__(self, *args, **kwargs):
            return dict(I=torch.ones(1, 6), L=torch.eye(6)[None], bg_t=torch.full((1, 6), 3.),
                        bgmap=frames, fitted_bg=frames * 3, n_unconverged=0)
        def own_readout(self, *args):
            return torch.ones(1, 6), torch.ones(1, 6)
    f.C = Readout()
    rows = {k: torch.ones(2) for k in ('x', 'y', 'z', 'sx', 'sy', 'sz', 'N')}
    rows.update(b=torch.zeros(2, dtype=torch.long), p=torch.tensor([.9, .3]))
    _, _, bg = f._solve_intensities(frames, None, None, frames.sum(1), rows, rows, frames[0, 0])
    assert (bg == 3).all()
