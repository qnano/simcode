import pytest
from test_v1fix_front import front, Movie, OneEmitter, cal


def test_unaligned_crop_has_actionable_error(monkeypatch):
    f = front(monkeypatch, OneEmitter())
    with pytest.raises(ValueError, match='divisible by 4'):
        f.run_chunk(Movie(), cal(), 0, 12, crop=(0, 0, 15), margin=0, pad=0)


def test_shallower_network_accepts_its_native_stride(monkeypatch):
    import torch
    net = OneEmitter()
    net.unet_shared = torch.nn.Module()
    net.unet_shared.encoders = torch.nn.ModuleList([torch.nn.Identity()])
    f = front(monkeypatch, net)
    rows, _ = f.run_chunk(Movie(), cal(), 0, 12, crop=(0, 0, 14), margin=0, pad=0)
    assert len(rows['x']) > 0
