import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='overlapping CUDA writes')
def test_overlaps_repeat_with_default_algorithms():
    from simcode.simulate.acquisition import AcquisitionSim
    n = 4096
    rng = torch.Generator().manual_seed(2)
    x = torch.zeros(n, device='cuda', dtype=torch.long)
    psf = torch.rand(n, 5, 5, generator=rng).cuda()
    phot = torch.rand(n, 6, generator=rng).cuda()
    def render():
        img = torch.zeros(1, 6, 5, 5, device='cuda')
        AcquisitionSim._add_stamps(img, x, x, x, phot, None, psf)
        return img
    first = render()
    for _ in range(4):
        assert torch.equal(render(), first)
