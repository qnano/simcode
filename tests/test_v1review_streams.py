from types import SimpleNamespace
import torch
from simcode.detector.sim import SimWindow


def test_resumed_training_replays_the_next_scene_and_consumer_draw():
    sim = SimWindow.__new__(SimWindow)
    sim.seed, sim.batch = 4, 2
    sim.live = SimpleNamespace(source=SimpleNamespace(batch=lambda n: torch.rand(n)))
    def run(start, n):
        return [torch.cat([scene, torch.rand(1)]) for scene in sim.training_scenes(n, start)]
    expected = run(0, 5)[3:]
    torch.rand(20)
    assert all(torch.equal(x, y) for x, y in zip(expected, run(3, 2)))


def test_validation_stream_restores_outside_rng():
    sim = SimWindow.__new__(SimWindow)
    sim.seed, sim.batch = 17, 2
    sim.live = SimpleNamespace(source=SimpleNamespace(batch=lambda n: torch.rand(n)))
    before = torch.get_rng_state().clone()
    scenes = list(sim.scenes(3, seed=24))
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(scenes[0], next(sim.scenes(1, seed=24)))
