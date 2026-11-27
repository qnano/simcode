"""Model-free photoselection probe: per window and SIM angle the polarisation fraction of the detected photons,
f_a = (S_0 + S_2) / (S_0 + S_1 + S_2 + S_3) (channels 0, 2 = analyser pol 0 at opposite 4Pi phases, 1, 3 = pol 1, so the
pair sums are ~ the incoherent part), S_tc = patch sum - border-median background x 225, summed over the 3 frames of
angle a. Photoselection by the s-polarised excitation of angle a (e_a perpendicular to k_a) makes f_0 != f_1.
  python probe_pol.py <win.npz> [...]"""
import sys
import numpy as np


def stats(fn):
    D = np.load(fn)
    d = D['d']                                                        # [n, 6, 4, 15, 15]
    b = np.zeros(d.shape[:3], np.float32)
    border = np.ones((15, 15), bool); border[2:-2, 2:-2] = False
    b = np.median(d[..., border], -1)                                 # [n, 6, 4]
    S = d.sum((-1, -2)) - 225 * b                                     # [n, 6, 4]
    Sa = np.stack([S[:, :3].sum(1), S[:, 3:].sum(1)], 1)              # [n, 2 angles, 4]
    f = (Sa[:, :, 0] + Sa[:, :, 2]) / Sa.sum(2)                       # [n, 2]
    Ia = Sa.sum(2)                                                    # [n, 2] angle photons
    return D, f, Ia, Sa


def boot(x, n=4000, seed=0):
    r = np.random.default_rng(seed); m = len(x)
    bs = np.array([x[r.integers(0, m, m)].mean() for _ in range(n)])
    return x.mean(), np.percentile(bs, [2.5, 97.5])


if __name__ == '__main__':
    for fn in sys.argv[1:]:
        D, f, Ia, Sa = stats(fn)
        df = f[:, 0] - f[:, 1]
        ok = np.isfinite(df) & (Ia.min(1) > 300)
        m, ci = boot(df[ok])
        print(fn, 'n', ok.sum())
        print(f'  f_pol0 angle0 {f[ok,0].mean():.4f}  angle1 {f[ok,1].mean():.4f}  diff {m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  per-window SD {df[ok].std():.4f}')
        # versus the angle intensity ratio (emitter's own dipole: bright in angle a -> dipole near e_a)
        r = np.log(Ia[ok, 0] / Ia[ok, 1])
        q = np.percentile(r, [0, 20, 40, 60, 80, 100])
        for i in range(5):
            s = (r >= q[i]) & (r <= q[i + 1])
            print(f'  log(I0/I1) in [{q[i]:+.2f},{q[i+1]:+.2f}]: f0 {f[ok][s,0].mean():.4f} f1 {f[ok][s,1].mean():.4f} diff {df[ok][s].mean():+.4f} +- {df[ok][s].std()/np.sqrt(s.sum()):.4f}')
        # field position
        cx, cy = D['cx'][ok], D['cy'][ok]
        for nm, v, edges in (('x', cx, [55, 117, 180, 242, 305]), ('y', cy, [0, 50, 100, 150, 200])):
            for i in range(4):
                s = (v >= edges[i]) & (v < edges[i + 1])
                print(f'  {nm} [{edges[i]},{edges[i+1]}): n {s.sum()} diff {df[ok][s].mean():+.4f} +- {df[ok][s].std()/np.sqrt(max(s.sum(),1)):.4f}  log I0/I1 {r[s].mean():+.3f}')
