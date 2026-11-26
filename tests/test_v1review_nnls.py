import pytest
import torch
from simcode.v1net.joint_intensity import nnls


def test_cap_reports_each_system():
    # Second system needs to refit its remaining coefficient after the first is dropped.
    A = torch.tensor([[[2., 1.], [1., 2.]]]).expand(2, -1, -1)
    r = torch.tensor([[3., 3.], [-2., 1.]])
    with pytest.warns(RuntimeWarning, match='1 of 2'):
        u, free, converged = nnls(A, r, torch.ones(2, dtype=torch.bool), iters=1)
    assert converged.tolist() == [True, False]
    assert nnls(A, r, torch.ones(2, dtype=torch.bool))[2].all()


def test_cap_recognizes_feasible_solution_after_a_drop():
    # Clamping is already optimal for these independent coefficients.
    A = torch.eye(2)[None]
    u, free, converged = nnls(A, torch.tensor([[-1., -2.]]), torch.tensor([True, False]), iters=1)
    assert converged.item()
    assert not free[0, 0] and u[0, 1] < 0
