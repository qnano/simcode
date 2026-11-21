"""
Tests of the plain-SMLM row post-processing (simcode/plain/run.dedupe_rows, config run.dedupe_px).
Run: python tests/test_plain_dedupe.py      (CPU, no models, no data)
  default    the config default dedupe_px is 0 (off) and p_min stays 0.5 (old processing unchanged)
  off        r <= 0 keeps every row
  pairs      of two rows < r apart in one window the lower p goes; rows in different windows, or >= r apart, stay
  one pass   a chain a > b > c with a-b and b-c < r but a-c > r drops b and c (a dropped row still suppresses), as the
             gap-diagnostics probe
  brute      random rows: the mask equals a brute-force numpy reference
"""
import os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simcode.plain import config as pconf
from simcode.plain.run import dedupe_rows


def t(*v, dt=torch.float32): return torch.tensor(v, dtype=dt)


def test_default():
    c = pconf.merge(pconf.DEFAULTS, {})
    assert c['run']['dedupe_px'] == 0.0 and c['run']['p_min'] == 0.5


def test_off():
    b = t(0, 0, dt=torch.long); k = dedupe_rows(b, t(1.0, 1.1), t(1.0, 1.0), t(0.9, 0.5), 0.0)
    assert k.all()


def test_pairs():
    b = t(0, 0, 1, 0, 0, dt=torch.long)
    x = t(10.0, 10.6, 10.3, 20.0, 21.2); y = t(5.0, 5.0, 5.0, 5.0, 5.0); p = t(0.6, 0.9, 0.4, 0.5, 0.45)
    k = dedupe_rows(b, x, y, p, 1.0)
    assert k.tolist() == [False, True, True, True, True]


def test_one_pass():
    b = t(0, 0, 0, dt=torch.long); x = t(0.0, 0.8, 1.6); y = t(0.0, 0.0, 0.0); p = t(0.9, 0.8, 0.7)
    assert dedupe_rows(b, x, y, p, 1.0).tolist() == [True, False, False]


def test_brute():
    rng = np.random.default_rng(3)
    n = 400; b = rng.integers(0, 4, n); x = rng.uniform(0, 30, n); y = rng.uniform(0, 30, n); p = rng.uniform(0.4, 1, n)
    k = dedupe_rows(torch.from_numpy(b), torch.from_numpy(x).float(), torch.from_numpy(y).float(), torch.from_numpy(p).float(), 1.0).numpy()
    d = np.hypot(x[:, None] - x[None], y[:, None] - y[None]).astype(np.float32)
    ref = ~((b[:, None] == b[None]) & (d < 1.0) & (p[None, :] > p[:, None])).any(1)
    assert (k == ref).all()


if __name__ == '__main__':
    for f in [v for k, v in sorted(globals().items()) if k.startswith('test_')]:
        f(); print('ok', f.__name__)
