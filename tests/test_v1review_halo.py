import torch
from simcode.detector.sim import SimWindow


def test_targets_share_full_frame_coordinates():
    sim = SimWindow.__new__(SimWindow)
    sim.mid, sim.T, sim.halo, sim.min_on, sim.min_phot, sim.photon_label, sim.illum = 0, 6, 2, 1, 0, 'model', False
    frames = torch.zeros(1, 6, 10, 10)
    frames[:, :, 4, 3] = 1
    scene = dict(frames=frames, bg=frames, gt=dict(fov=torch.tensor([0]), x=torch.tensor([3.]),
                 y=torch.tensor([4.]), z=torch.tensor([.2]), phot=torch.ones(1, 6), onf=torch.ones(1, 6)))
    image, target = sim.make(scene)
    _, x, y, _, bg, _ = target[0, 0, 0]
    assert image[0, :, y.long(), x.long()].sum() == bg == 6
