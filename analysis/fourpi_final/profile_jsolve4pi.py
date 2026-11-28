"""Profile of one training step of the 4Pi joint intensity solve trainer (train_jsolve4pi) with realistic detection counts: the
detections are the labels themselves (oracle: true x, y, z + 0.05 px / 20 nm jitter, p = 1, with the detection network run only for its
window bg map), so the field-wide systems have the size of a trained network's, which an untrained smoke network does not give.
Per-stage wall times (cuda-synchronised) of: scene simulation, the detection network, geometry / background start / matching / own
images, and inside JointFourPi: templates, field geometry, pass 0, the weight / bg network, the normal-matrix assembly, the solve,
effective windows, model / sandwich, covariance head; loss; backward + optimiser step.

python analysis/fourpi_final/profile_jsolve4pi.py --config <jsolve.json> [--steps 12 --batch 16 --warm 3]
"""
import argparse, json, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

T_ACC = defaultdict(float)


def timed(name, f):
    def w(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        r = f(*a, **k)
        torch.cuda.synchronize(); T_ACC[name] += time.perf_counter() - t
        return r
    return w


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', required=True); ap.add_argument('--steps', type=int, default=12); ap.add_argument('--warm', type=int, default=3)
    ap.add_argument('--batch', type=int, default=None); ap.add_argument('--base', default=None)
    ap.add_argument('--set', nargs='*', default=[], help='model kwargs key=json')
    a = ap.parse_args(argv)
    from simcode.v1net import train_jsolve4pi as TJ, joint_fourpi as J4, patch_int as PI
    from simcode.v1net.sim4pi import Sim4Pi6
    from simcode.v1net.train_pint import load_base
    from simcode.v1net.train import lr_at
    cfg = json.loads(Path(a.config).read_text())
    if a.batch: cfg['batch'] = a.batch
    if a.base: cfg['base'] = a.base
    for kv in a.set:
        k, v = kv.split('=', 1); cfg['model'][k] = json.loads(v)
    cfg.setdefault('bg_start', 'auto'); cfg.setdefault('p_nb', 0.3); cfg.setdefault('p_joint', 0.5)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    dev = 'cuda'
    A, _ = load_base(cfg['base'], dev)
    live = json.loads(Path(cfg['live']).read_text())
    J = J4.JointFourPi(**cfg['model']).to(dev)
    J.lut = TJ.lut_of(live['psf'], live.get('work'), dev)
    if live.get('psf_angle1'):
        J.luts_angle = [J.lut, TJ.lut_of(live['psf_angle1'], live.get('work'), dev)]
    for m in ('templates', 'field_geometry', 'field_pass0', 'field_maps', 'field_system', 'field_ls', 'field_windows', 'field_model',
              'field_gram', 'cov_head', 'chol_learned', 'design', 'pass0', 'solve_core'):
        if hasattr(J, m): setattr(J, m, timed('J.' + m, getattr(J, m)))
    J4.chol_robust = timed('J.chol_robust', J4.chol_robust)
    S = Sim4Pi6(cfg['live'], cfg.get('seed', 1) + 99, cfg['batch'], size=cfg.get('size', 64), halo=0, label_min=cfg.get('label_min', 150),
                photon_label=cfg.get('photon_label', 'detected'))
    opt = torch.optim.AdamW(J.parameters(), lr=1e-5)
    it = iter(S.training_scenes(a.steps + a.warm, 0))
    nd, ne = [], []
    tot = 0.0
    g = torch.Generator(device=dev).manual_seed(0)
    for step in range(a.steps + a.warm):
        if step == a.warm:
            T_ACC.clear(); tot = 0.0; nd.clear(); ne.clear()
        torch.cuda.synchronize(); t00 = time.perf_counter()
        t = time.perf_counter(); sc = next(it); torch.cuda.synchronize(); T_ACC['scenes'] += time.perf_counter() - t
        t = time.perf_counter()
        lab = S.labels(sc)
        with torch.no_grad():
            out = A(sc['frames'].float())
        torch.cuda.synchronize(); T_ACC['detection network'] += time.perf_counter() - t
        t = time.perf_counter()
        n = len(lab['x'])
        r = dict(b=lab['fov'], x=lab['x'] + 0.05*torch.randn(n, device=dev, generator=g), y=lab['y'] + 0.05*torch.randn(n, device=dev, generator=g),
                 z=lab['z'] + 0.02*torch.randn(n, device=dev, generator=g), p=torch.ones(n, device=dev), N=lab['N'],
                 sx=torch.full((n,), 0.05, device=dev), sy=torch.full((n,), 0.05, device=dev), sz=torch.full((n,), 0.02, device=dev))
        det = TJ.det_native(S, sc, r)
        grids = S.native_grids(sc)
        b0 = J4.bg_start(A, out, grids, sc['img'].float(), mode=cfg['bg_start'])
        ie, ig = PI.match_rows(r, lab)
        ie = torch.as_tensor(ie, device=dev, dtype=torch.long); ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
        mu_star = S.own_images(sc, lab['gi'][ig].long(), det['ctr'][ie])
        bg_true = sc['bgmap'].expand_as(sc['img']).float()
        torch.cuda.synchronize(); T_ACC['prepare (geometry, bg start, matching, own images)'] += time.perf_counter() - t
        t = time.perf_counter()
        o = J(sc['img'].float(), b0, det)
        torch.cuda.synchronize(); T_ACC['forward (total)'] += time.perf_counter() - t
        t = time.perf_counter()
        loss, parts = J4.fourpi_jsolve_loss(o, ie, mu_star, bg_true, cfg.get('w_bg', 0.1), cfg.get('w_solve', 0.0), cfg.get('w_slope', 10.0),
                                            cfg.get('slope_bins', [150, 400, 700, 1000, 1500, 2500, 4000]), J.learn_bg, cfg.get('slope_chan', 'linear'))
        torch.cuda.synchronize(); T_ACC['loss'] += time.perf_counter() - t
        t = time.perf_counter()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(J.parameters(), 1.0); opt.step()
        torch.cuda.synchronize(); T_ACC['backward + step'] += time.perf_counter() - t
        tot += time.perf_counter() - t00
        nd.append(n); ne.append(len(ie))
    k = a.steps
    print(f'batch {cfg["batch"]}, detections / step {np.mean(nd):.0f} ({np.mean(nd)/cfg["batch"]:.1f} per window), matched {np.mean(ne):.0f}; '
          f'total {tot/k:.3f} s/step; peak GPU memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
    for name, v in sorted(T_ACC.items(), key=lambda kv: -kv[1]):
        print(f'  {name:55s} {v/k:7.3f} s  ({100*v/tot:5.1f} %)')


if __name__ == '__main__':
    main()
