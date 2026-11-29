import torch
from simcode.intensity_solve.templates import match_rows


def test_maximum_admissible_matches():
    # Diagonal distances 0 and 1.27; crossing assignment gives two distances .9.
    zero = torch.zeros(2)
    r = dict(b=zero, x=torch.tensor([0., .9]), y=zero, z=zero)
    lab = dict(fov=zero, x=zero, y=torch.tensor([0., .9]), z=zero)
    ie, ig = match_rows(r, lab)
    assert set(zip(ie, ig)) == {(0, 1), (1, 0)}
