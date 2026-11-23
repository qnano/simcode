import numpy as np, tifffile
from scipy.ndimage import median_filter
cam = np.load('/home/jc/simcode2/models/insitu/camera_maps_1809_2.npz'); print({k: (cam[k].shape if hasattr(cam[k],'shape') else cam[k]) for k in cam.files})
gain = cam['gain']; off = cam['offset_adu'].astype(np.float32)
t = tifffile.TiffFile('/home/jc/simcode2/out/paper_v4/movie_cache/1809/cover1/2/simflux_5.5ms_500mW.tif')
n = len(t.pages); print('pages', n, t.pages[0].shape)
q = [1, 5, 25, 50, 75, 95, 99]
allpx, perf, tot = [], [], []
for s in np.linspace(0, n - 6, 40).astype(int)//6*6:
    fr = np.stack([t.pages[int(s)+i].asarray() for i in range(6)]).astype(np.float32)
    ph = ((fr - off) * gain).sum(0)          # photoelectrons per 6-sum
    bgm = median_filter(ph[::2, ::2], size=15)      # robust bg: 15x15 median (on a 2x subsampled map, 30x30 px)
    allpx.append(bgm.ravel()[::7]); perf.append(float(np.median(ph))); tot.append(float(bgm.mean()))
a = np.concatenate(allpx)
print('REAL 1809_2 bg per 6-sum (photoelectrons / px), 40 sums: per-pixel median-filter bg quantiles', dict(zip(q, np.percentile(a, q).round(2))))
print('per-sum mean bg quantiles', dict(zip(q, np.percentile(tot, q).round(2))), '| per-sum raw median px', dict(zip(q, np.percentile(perf, q).round(2))))
