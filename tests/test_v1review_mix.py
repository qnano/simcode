from types import SimpleNamespace
import torch
from simcode.detector.sim import SimWindow


def test_one_batch_contains_multiple_preset_draws():
    sim = SimWindow.__new__(SimWindow)
    sim.batch, sim.seed = 5, 4
    def draw(n, preset):
        return dict(frames=torch.zeros(n, 6, 4, 4), gt=dict(fov=torch.arange(n)),
                    nb=n, preset=preset, bgmode='flat')
    sim.live = SimpleNamespace(source=SimpleNamespace(batch=draw))
    scene, = sim.training_scenes(1, 0, mix=2)
    assert set(scene['preset']) == {'0.5nM', '2.5nM'}
    assert len(scene['frames']) == scene['nb'] == 5
    assert scene['gt']['fov'].tolist() == list(range(5))
