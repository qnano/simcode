"""
Reader of multi-file TIFF movies whose pages are uncompressed but not equally spaced (MicroManager OME stacks with per-frame
metadata, e.g. the SMLM challenge 2016 real data): one memmap per file plus the data offset of every page (read once with
tifffile; cached as <cache_dir>/<file name>.offsets.npy when a cache directory is given, reused from any of the
read_caches directories when present). Same read interface as simcode/io/movie.py: n, shape, parts, read(f0, f1) -> float32
[f1 - f0, H, W] ADU with the frame index running over the files in order.
"""
import os
import numpy as np


class PageStack:
    def __init__(self, f, cache_dir=None, read_caches=()):
        import tifffile
        name = os.path.basename(f) + '.offsets.npy'
        offs = None
        for d in [cache_dir, *read_caches]:
            if d and os.path.exists(os.path.join(d, name)):
                offs = np.load(os.path.join(d, name)); break
        with tifffile.TiffFile(f) as t:
            p0 = t.pages[0]
            self.H, self.W = p0.shape
            self.dtype = np.dtype(t.byteorder + p0.dtype.char)
            if offs is None:
                t.pages.cache = False
                offs = np.array([t.pages[i].dataoffsets[0] for i in range(len(t.pages))], dtype=np.int64)
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True); np.save(os.path.join(cache_dir, name), offs)
        self.offs = offs
        self.mm = np.memmap(f, dtype=np.uint8, mode='r')
        self.n = len(offs); self.npx = self.H * self.W

    def frame(self, i):
        o = int(self.offs[i])
        return np.frombuffer(self.mm[o:o + self.npx * self.dtype.itemsize], dtype=self.dtype).reshape(self.H, self.W)


class PageStackMovie:
    def __init__(self, files, cache_dir=None, read_caches=()):
        self.parts = list(files)
        self.stacks = [PageStack(f, cache_dir, read_caches) for f in self.parts]
        self.starts = np.cumsum([0] + [s.n for s in self.stacks])
        self.n = int(self.starts[-1]); self.shape = (self.stacks[0].H, self.stacks[0].W)

    def read(self, f0, f1):
        out = np.empty((f1 - f0, *self.shape), np.float32)
        for k, i in enumerate(range(f0, f1)):
            j = int(np.searchsorted(self.starts, i, side='right') - 1)
            out[k] = self.stacks[j].frame(i - int(self.starts[j]))
        return out
