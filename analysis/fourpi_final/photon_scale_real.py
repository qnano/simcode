"""Photon-scale check of the 4Pi joint intensity solve on REAL data (DESIGN_4PI_v2 section 5.2): Y[..., 0] of the joint solve against v10's mf
read-out on the SAME detections.

One NPC file (default 5), the first --nframes frames, the v5 resolved config (camera, per-file registration map): v5 stage A (det4pi_pol
candidates on the registered sum, unwarped channel patches, v10pol emitter network: prior and read-outs Y[..., 0]); the same candidates
with v10's prior position (dxy, z, sigmas) are the detections of the joint solve (JointFourPi: --jsolve jsolve4pi.pt, or untrained =
the Poisson-weighted solve, --solve field / local, per-angle PSFs from --live), on the native channel frames of the window; background
start: the median of every frame / channel crop (network-free; the affine and patch terms absorb the rest).
The joint solve's response to its own templates is the identity for any weights, so with an untrained solve this already checks the
photon scale of Y[..., 0] (unit-sum incoherent template on the 15 x 15 patch) against v10's mf, whose scale the pipeline's photon cut,
pattern / phase-field seeds and kinetics starts assume. Reported: median ratio and ratio of sums of sum_tc Y0 (joint / v10), per
(frame, channel) ratio of sums, by brightness bin.

  python analysis/fourpi_final/photon_scale_real.py --out OUT [--file 5] [--nframes 1200] [--jsolve RUN/jsolve/jsolve4pi.pt]
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch

V5CFG = '/mnt/data/dmdsf/simcode2_out/fourpi_v5/work/pipeline/NPC/config_resolved.json'
RUN = Path.home()/'simcode2/out/4pi_final/runs/final'
dev = 'cuda'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--config', default=V5CFG)
    ap.add_argument('--file', type=int, default=5)
    ap.add_argument('--nframes', type=int, default=1200)
    ap.add_argument('--live', default=str(RUN/'live_4pi_wide.json'))
    ap.add_argument('--jsolve', default=None)
    ap.add_argument('--solve', default='field', choices=('field', 'local'))
    ap.add_argument('--jb', type=int, default=2, help='windows per joint solve call')
    a = ap.parse_args(argv)
    t0 = time.time(); lg = lambda s: print(f'[{time.time() - t0:6.0f}s] {s}', flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    from simcode.pipeline import acquisition_config as AC
    from simcode.processing import fourpi as PF
    from simcode.v1net import joint_fourpi as J4
    from simcode.v1net.train_jsolve4pi import lut_of, load_jsolve4pi
    c = AC.load_all(a.config, {})[0]
    S = PF.setup_of(c); f = c['fourpi']
    ctx = PF.context(c)
    net, det4, dselect = ctx['net'], ctx['det'], ctx['dselect']
    if a.jsolve:
        _, J, _ = load_jsolve4pi(a.jsolve, dev)
    else:
        live = json.loads(Path(a.live).read_text())
        J = J4.JointFourPi(solve=a.solve).to(dev).eval(); J.lut = lut_of(live['psf'], live.get('work'), dev)
        if live.get('psf_angle1'): J.luts_angle = [J.lut, lut_of(live['psf_angle1'], live.get('work'), dev)]
    rd = S.reader(c, S.movie_file(c, a.file)); fr = S.front(c, a.file, dev)
    P, H, W, C, T = fr.P, fr.H, fr.W, fr.C, f['window']; h = P//2
    raw = rd.read(0, a.nframes)
    Yj, Yv = [], []
    with torch.no_grad():
        E = fr.to_e(raw); nW = E.shape[0]//T
        En = E[:nW*T].reshape(nW, T, C, H, W)
        Rf = fr.registered_sum(E[:nW*T]).reshape(nW, T, H, W)
        for w0 in range(0, nW, a.jb):
            Eb = En[w0:w0 + a.jb]; nb = len(Eb)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                dout = det4(Rf[w0:w0 + nb])
            cc = dselect({k: v.float() for k, v in dout.items()}, k=2048, p_min=f['p_min'])
            ok = torch.isfinite(cc['logit']) & (cc['ix'] >= f['xlim'][0]) & (cc['ix'] < f['xlim'][1]) & (cc['iy'] >= h + 1) & (cc['iy'] < H - h - 1)
            b, cy, cx = cc['b'][ok].long(), cc['iy'][ok].long(), cc['ix'][ok].long()
            if not len(b): continue
            img, doff, okp = fr.patches(Eb.reshape(nb*T, C, H, W), b, cy, cx, window=T)
            k = torch.nonzero(okp)[:, 0]
            b, cy, cx, img, doff = b[k], cy[k], cx[k], img[k], doff[k]
            o = net(img, doff, learned=f['learned'])
            kp = o['Y'][..., 0].sum((1, 2)) >= f['min_photons']
            if not kp.any(): continue
            b, cy, cx, doff = b[kp], cy[kp], cx[kp], doff[kp]
            o = {kk: v[kp] for kk, v in o.items() if torch.is_tensor(v) and v.dim() and len(v) == len(kp)}
            _, ctr, doff2 = fr.native_centres(cy, cx)
            sig = torch.exp(o['ls'])
            det = dict(b=b, x=cx.float() + o['dxy'][:, 0], y=cy.float() + o['dxy'][:, 1], dxy=o['dxy'], z=o['z'], ctr=ctr.long(), doff=doff2,
                       p=torch.ones(len(b), device=dev), N=o['Y'][..., 0].sum((1, 2)), sx=sig[:, 0], sy=sig[:, 1], sz=sig[:, 2])
            b0 = Eb.flatten(-2).median(-1).values[..., None, None].expand_as(Eb).contiguous()
            oj = J(Eb.float(), b0, det)
            Yj.append(oj['Y'][..., 0].cpu()); Yv.append(o['Y'][..., 0].cpu())
            if (w0//a.jb) % 50 == 0: lg(f'{w0 + nb}/{nW} windows, {sum(len(u) for u in Yj)} detections')
    Yj, Yv = torch.cat(Yj), torch.cat(Yv)
    sj, sv = Yj.sum((1, 2)), Yv.sum((1, 2))
    res = dict(file=a.file, nframes=a.nframes, n=int(len(sj)), solve=J.solve_mode, per_angle=J.luts_angle is not None, trained=bool(a.jsolve),
               median_ratio=float((sj/sv).median()), ratio_of_sums=float(sj.sum()/sv.sum()),
               ratio_of_sums_per_frame_channel=(Yj.sum(0)/Yv.sum(0)).numpy().round(4).tolist(), by_brightness={})
    for lo, hi in ((300, 1000), (1000, 2000), (2000, 4000), (4000, 1e9)):
        k = (sv >= lo) & (sv < hi)
        if k.sum() > 20:
            res['by_brightness'][f'{lo:g}..{hi:g}'] = dict(n=int(k.sum()), median_ratio=float((sj[k]/sv[k]).median()), ratio_of_sums=float(sj[k].sum()/sv[k].sum()))
    (a.out/'photon_scale_real.json').write_text(json.dumps(res, indent=1))
    lg(json.dumps(res))


if __name__ == '__main__':
    main()
