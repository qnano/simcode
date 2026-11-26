from test_v1fix_front import OneEmitter, front, Movie, cal


def test_blank_chunk_preserves_all_column_types_and_shapes(monkeypatch):
    net = OneEmitter()
    f = front(monkeypatch, net)
    R, _ = f.run_chunk(Movie(), cal(), 0, 12, crop=(0, 0, 16), margin=0)
    orig = net.forward
    def blank(x):
        out = orig(x)
        out[:, 0, 0] = 0
        return out
    net.forward = blank
    for n in (12, 3):
        empty, _ = f.run_chunk(Movie(n=n), cal(), 0, n, crop=(0, 0, 16), margin=0)
        assert empty.keys() == R.keys()
        for k in R:
            assert empty[k].dtype == R[k].dtype and empty[k].shape == R[k][:0].shape
