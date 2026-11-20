"""Frames f0..f1 of the Tubulin-A647-3D challenge movie (4 OME TIFF files, uneven page offsets) -> one uint16 .npy
(read by simcode.io.movie.open_movie: the SIMCODE pipeline stages camera / spots / tracks run on it).
usage: python analysis/plain_smlm/export_npy.py <out.npy> f0 f1"""
import sys, glob, numpy as np
from simcode.plain.movie import PageStackMovie
D = '/mnt/data/SMLM_challenge/Tubulin-A647-3D'
files = [f'{D}/Tubulin-A647-3D-stacks_{i}.tif' for i in range(1, 5)]
mv = PageStackMovie(files, None, ['/mnt/data/SMLM_challenge/_offsets'])
out, f0, f1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
a = np.lib.format.open_memmap(out, mode='w+', dtype=np.uint16, shape=(f1 - f0, *mv.shape))
for s in range(f0, f1, 1000):
    e = min(s + 1000, f1); a[s - f0:e - f0] = mv.read(s, e).astype(np.uint16)
a.flush(); print('written', out, a.shape, 'movie frames', mv.n)
