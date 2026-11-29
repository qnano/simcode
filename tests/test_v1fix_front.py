"""Regression tests of the v1net pass-1 front (processing/v1net_front.py), CPU only (a stand-in network and read-out, a tiny in-memory movie):
  z      the exported z is relative to the calibration's focal plane (px of the lateral pixel), as the other models' rows (review 2026-11-26 #1)
  sI     sI has the shape [n, 6] (per-frame marginal sds = the row norms of L) (review #12)
Run: python -m pytest tests/test_v1fix_front.py"""
import numpy as np
import pytest
torch = pytest.importorskip('torch')

T = 6


class OneEmitter(torch.nn.Module):
    """detection-network output layout [B, 1, 11, H, W] with ONE detection at pixel (iy, ix) of every window: z = z_um, N = 1050 (the
    read-out of front(): N_i = 100 + 10 i, sigma N_i = 5 + i)."""
    window = T

    def __init__(self, ix=6, iy=5, z_um=0.30):
        super().__init__()
        self.ix, self.iy, self.z = ix, iy, z_um

    def forward(self, x, illum=None):
        B, _, h, w = x.shape
        out = torch.zeros(B, 1, 11, h, w)
        out[:, 0, 1] = torch.arange(w).float()[None, None]
        out[:, 0, 2] = torch.arange(h).float()[None, :, None]
        out[:, 0, 0, self.iy, self.ix] = 0.99
        out[:, 0, 3] = self.z
        out[:, 0, 4] = 6.
        out[:, 0, 5] = sum(100. + 10*i for i in range(T))
        out[:, 0, 6:9] = 0.1; out[:, 0, 9] = 0.; out[:, 0, 10] = 20.
        return out


class Movie:
    def __init__(self, n=12, H=16, W=16):
        self.n, self.shape = n, (H, W)
        self.a = np.full((n, H, W), 100., np.float32)

    def read(self, f0, f1, y0, x0, s):
        return self.a[f0:f1, y0:y0 + s, x0:x0 + s]


def front(monkeypatch, net):
    from simcode.detector import infer
    from simcode.processing.front import WidefieldFront
    monkeypatch.setattr(infer, 'load_model', lambda w, m=None, dev='cuda': (net, dict(stage='base')))

    class Front(WidefieldFront):
        def intensities(self, frames, d, d_raw, ctx):            # the read-out: N_i = 100 + 10 i, sd 5 + i
            n, i = len(d['b']), torch.arange(T).float()
            return dict(d, Ni=(100. + 10*i).expand(n, T).clone(), sNi=(5. + i).expand(n, T).clone())
    return Front('stand-in.pt', dev='cpu')


def cal(focus=0.20, px_nm=100.):
    H = W = 16
    return dict(offset=np.zeros((H, W), np.float32), gain=1.0, rn2=np.ones((H, W), np.float32), focus=focus, px_nm=px_nm)


def test_z_relative_to_focus(monkeypatch):
    f = front(monkeypatch, OneEmitter(z_um=0.30))
    R, _ = f.run_chunk(Movie(), cal(focus=0.20, px_nm=100.), 0, 12, crop=(0, 0, 16), margin=0, pad=0)
    assert len(R['z']) > 0
    # height 0.30 um, focus 0.20 um, 100 nm pixels: z = (0.30 - 0.20) / 0.1 = 1 px (the bug exported 3 px)
    assert np.allclose(R['z'], 1.0, atol=1e-5), R['z']
    assert np.allclose(R['sz'], 0.1*10, atol=1e-5)          # the sd is only scaled (0.1 um -> 1 px), no offset



def test_sI_per_frame(monkeypatch):
    f = front(monkeypatch, OneEmitter())
    R, _ = f.run_chunk(Movie(), cal(), 0, 12, crop=(0, 0, 16), margin=0, pad=0)
    n = len(R['x'])
    assert R['sI'].shape == (n, T) and R['L'].shape == (n, T, T)
    assert np.allclose(R['sI'], np.sqrt((R['L']**2).sum(-1)))
    assert np.allclose(R['sI'][0], 5. + np.arange(T))
