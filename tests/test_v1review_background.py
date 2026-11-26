from collections import Counter
from types import SimpleNamespace
import torch
from simcode.processing.v1net_alt_front import V1AltFront
from simcode.v1net import joint_intensity, patch_int


def test_low_probability_background_uses_own_fit():
    f = V1AltFront.__new__(V1AltFront)
    f.stats, f.J = Counter(), dict(p_min=.5, pos_scale=[1., 1., 1.])
    f.PI, f.JI = patch_int, joint_intensity
    def fit(frames, bg, b, *args, **kw):
        high = 'neighbour_fixed' not in kw
        x = torch.ones(len(b), 6)
        return dict(I=x, I_pc=x, kappa=x, sig=x, sig_pc=x, n_unconverged=0,
                    bg_coef=torch.full((1, 6, 1), 2. if high else -1.))
    f.JF = SimpleNamespace(fit=fit)
    frames = torch.ones(1, 6, 8, 8)
    rows = {k: torch.ones(2) for k in ('x', 'y', 'z', 'sx', 'sy', 'sz', 'N')}
    rows.update(b=torch.zeros(2, dtype=torch.long), p=torch.tensor([.9, .3]))
    _, _, bg = f._jfit(frames, frames.sum(1), rows, rows, frames[0, 0])
    assert torch.equal(bg, torch.tensor([[3.] * 6, [0.] * 6]))


def test_c_reports_background_used_in_low_probability_residual():
    f = V1AltFront.__new__(V1AltFront)
    f.stats, f.p_joint, f.jsolve_mode = Counter(), .5, 'soft'
    f.JFc = f._bg_t0 = None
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
    _, _, bg = f._jsolve(frames, None, None, frames.sum(1), rows, rows, frames[0, 0])
    assert (bg == 3).all()
