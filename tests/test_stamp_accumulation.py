"""Overlapping emitters across the accumulator chunk boundary, including angle and FOV selection."""
import pytest
import torch

from simcode.simulate.acquisition import AcquisitionSim


@pytest.mark.parametrize("per_axis", [False, True])
def test_overlapping_stamps(per_axis):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n, frames, side = 229, 6, 41   # > 2**21 contributions
    rng = torch.Generator().manual_seed(918)
    psf = torch.rand(n, side, side, generator=rng)
    psf1 = torch.rand(n, side, side, generator=rng) if per_axis else None
    phot = torch.rand(n, frames, generator=rng) * 12
    fov = torch.arange(n) % 2
    cx = torch.arange(n) % 4
    cy = torch.arange(n) % 5
    steps = torch.tensor([[0, 1, 2, 3, 4, 5], [4, 5, 0, 1, 2, 3]])
    expected = torch.zeros(2, frames, side + 4, side + 3)
    for i in range(n):
        stamps = psf[i] if not per_axis else torch.where(
            steps[fov[i], :, None, None] < 3, psf[i], psf1[i])
        expected[fov[i], :, cy[i]:cy[i]+side, cx[i]:cx[i]+side] += phot[i, :, None, None] * stamps
    args = [v.to(device) for v in (cx, cy, fov, phot, steps, psf)]
    args.append(psf1.to(device) if per_axis else None)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        out = torch.zeros_like(expected, device=device)
        AcquisitionSim._add_stamps(out, *args)
        torch.testing.assert_close(out.cpu(), expected, rtol=2e-6, atol=2e-5)
        repeat = torch.zeros_like(out)
        AcquisitionSim._add_stamps(repeat, *args)
        assert torch.equal(out, repeat)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
