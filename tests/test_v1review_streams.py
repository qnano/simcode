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


def test_input_statistics_use_a_separate_scene(monkeypatch):
    from simcode.intensity_solve import train as intensity_train
    sim = SimWindow.__new__(SimWindow)
    sim.seed, sim.batch, sim.mid, sim.T = 17, 1, 1, 6
    sim.live = SimpleNamespace(source=SimpleNamespace(batch=lambda n: {'frames': torch.rand(n, 18, 4, 4)}))
    monkeypatch.setattr(intensity_train.PI, 'a_maps', lambda A, frames: (None, frames, frames + 1))
    calibration = []
    readout = SimpleNamespace(set_input_stats=lambda head, feat: calibration.append(head.clone()))
    for count in (1, 3):
        val = list(sim.scenes(count, seed=24))[0]['frames'][:, 6:12]
        intensity_train.calibrate_inputs(readout, None, sim)
        assert not torch.equal(calibration[-1], val)
    assert torch.equal(*calibration)
