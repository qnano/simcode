"""Unified trainer for per-emitter intensity networks on top of a frozen DetectorNet:
  - arch='resid_wls'   : ResidWLSNet (thin residual-over-WLS CNN, ~65k params; step 0 = exact 0-param WLS)
  - arch='emitter_net' : FullEmitterIntNet (full per-emitter CNN, ~1.1M params, no WLS pass)

Usage:
  python -m simcode.intensity_solve.train_emitter --config RUN/run.json [--steps N --out DIR]

Logs live to train.log and tb/:
  - full-covariance Gaussian NLL, RMSE(N_i), z-score std(N_i)
  - int_crlb/: isolated-spot and all-spot RMSE / CRLB per photon bin (NI_BINS) via tb.gt_ni_crlb
  - slope/: OLS intensity slope dI_hat / dI_true (overall + per photon bin) and modulation fraction_slope
  - atomic last.ckpt every ckpt_every steps + periodic emitter_int.pt / emitter_int.json
"""
import argparse
import functools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from simcode.detector.sim import SimWindow
from simcode.detector.train import lr_at, run_tag, torch_backend
from simcode.detector.tb import TB, NI_BINS, gt_ni_crlb
from simcode.detector.infer import load_base
from simcode.detector import prefetch
from . import templates as PI
from . import widefield as WF
from .emitter_net import build_intensity_net, save_intensity_net, NBR_PMIN


def fraction_slope(e, t):
    """OLS slope of estimated per-frame fractions I_t / sum(I) vs true fractions (target = 1.00)."""
    k = (e.sum(1) > 0.1 * t.sum(1)) & (t.sum(1) > 10.0)
    if k.sum() <= 20:
        return float('nan')
    e, t = e[k], t[k]
    fe = e / np.maximum(e.sum(1, keepdims=True), 1e-9)
    ft = t / np.maximum(t.sum(1, keepdims=True), 1e-9)
    return float(np.polyfit(ft.ravel(), fe.ravel(), 1)[0])


def intensity_slope(e, t):
    """OLS slope dI_hat / dI_true (target = 1.00)."""
    e, t = e.ravel(), t.ravel()
    if len(e) <= 20 or np.std(t) < 1e-6:
        return float('nan')
    return float(np.polyfit(t, e, 1)[0])


def isolated_mask(lab, ig, min_dist_px=4.0):
    """Boolean mask over matched indices ig: True when nearest OTHER GT emitter in same FOV is > min_dist_px."""
    gf = lab['fov'].cpu().numpy()
    gx, gy = lab['x'].cpu().numpy(), lab['y'].cpu().numpy()
    iso = np.zeros(len(ig), dtype=bool)
    for k, idx in enumerate(ig):
        f = gf[idx]
        same = np.flatnonzero(gf == f)
        if len(same) <= 1:
            iso[k] = True
            continue
        dx = gx[same] - gx[idx]
        dy = gy[same] - gy[idx]
        d2 = dx * dx + dy * dy
        d2[same == idx] = 1e9
        iso[k] = float(d2.min()) > min_dist_px * min_dist_px
    return iso


def prepare_scene(S, A, sc, p_joint, calibration=None, arch='resid_wls'):
    """Frozen DetectorNet A -> detections, candidates (p >= 0.2), bgA, p_map, and Hungarian GT matches."""
    lab = S.labels(sc)
    frames = S.window_frames(sc)
    with torch.no_grad():
        out = A(frames)
        bgA = out[:, 0, 4]
        p_map = out[:, 0, 0]
        if bgA.shape[-2:] != frames.shape[-2:]:
            s = bgA.shape[-1] // frames.shape[-1]
            bgA = torch.nn.functional.avg_pool2d(bgA[:, None], s)[:, 0]
            p_map = torch.nn.functional.max_pool2d(p_map[:, None], s)[:, 0]
        r_all = PI.calibrated_rows(out, A, NBR_PMIN, calibration)
        keep = r_all['p'] >= p_joint
        r = {k: v[keep] if v is not None else None for k, v in r_all.items()}
    det = WF.det_dict(r)
    cand = WF.det_dict(r_all)
    ie, ig = PI.match_rows(r, lab)
    dev = frames.device
    rn2 = (sc['rn'][:, 0].float() ** 2) if sc.get('rn') is not None else torch.tensor(0.0, device=dev)
    return dict(
        frames=frames, bgA=bgA, p_map=p_map, det=det, cand=cand,
        ie=torch.as_tensor(ie, device=dev, dtype=torch.long),
        ig=ig,
        Ni=lab['Ni'][torch.as_tensor(ig, device=dev, dtype=torch.long)].float(),
        lab=lab, rn2=rn2,
        n_det=len(r['p']), n_gt=len(lab['x']),
    )


def make_sim(cfg, seed, batch):
    return SimWindow(
        cfg['live'], seed, batch,
        size=cfg['size'], halo=cfg['halo'],
        label_min=cfg['label_min'], photon_label=cfg['photon_label'],
    )


def prefetch_source(cfg, seed, batch, steps):
    from simcode.detector.sigma_scale import load as load_scale
    A, _ = load_base(cfg['base'], 'cuda')
    cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    S = make_sim(cfg, seed, batch)
    for sc in prefetch.step_scenes(S, steps):
        yield prepare_scene(S, A, sc, cfg['p_joint'], cal, cfg['arch'])


def forward_batch(net, arch, v, wls=None, jf=None, tmpl=None):
    """Run ResidWLSNet or FullEmitterIntNet on a prepared batch dict v."""
    if arch == 'resid_wls':
        with torch.no_grad():
            o_wls = wls(v['frames'], v['bgA'], v['det'], jf, v['rn2'], extra=True)
            g, _, _ = WF.JI.stamps(jf.tmpl, v['det']['x'], v['det']['y'], v['det']['z'], None, v['frames'].shape[-2:])
        return net(v['frames'], v['det'], o_wls, g)
    return net(v['frames'], v['det'], v['p_map'], tmpl, cand=v['cand'])


def loss_fn(o, v, w_slope=0.0):
    """Matched-emitter full-covariance Gaussian NLL + optional fraction-slope anchor."""
    ie = v['ie']
    if len(ie) == 0:
        return o['I'].sum() * 0.0, dict(nll=0.0, slope_loss=0.0)
    I, L, Ig = o['I'][ie], o['L'][ie], v['Ni']
    nll, _ = PI.nll_full(Ig, I, L)
    loss_nll = nll.mean()
    loss_sl = I.new_zeros(())
    if w_slope > 0.0:
        good = (I.sum(1) > 0.2 * Ig.sum(1)) & (Ig.sum(1) > 50.0)
        if good.sum() > 16:
            fe = I[good] / I[good].sum(1, keepdim=True).clamp(min=1e-6)
            ft = Ig[good] / Ig[good].sum(1, keepdim=True).clamp(min=1e-6)
            ft_c = ft - ft.mean()
            fe_c = fe - fe.mean()
            sl = (ft_c * fe_c).sum() / ft_c.square().sum().clamp(min=1e-6)
            loss_sl = (sl - 1.0).square()
    return loss_nll + w_slope * loss_sl, dict(nll=float(loss_nll.detach()), slope_loss=float(loss_sl.detach()))


@torch.no_grad()
def evaluate(net, arch, val_data, val_crlb, val_iso, wls=None, jf=None, tmpl=None):
    net.eval()
    nlls, ests, tgts, sigs, crlbs, isos = [], [], [], [], [], []
    for v, cr, iso in zip(val_data, val_crlb, val_iso):
        o = forward_batch(net, arch, v, wls=wls, jf=jf, tmpl=tmpl)
        ie = v['ie']
        if len(ie) == 0:
            continue
        I, L, Ig = o['I'][ie], o['L'][ie], v['Ni']
        nll, _ = PI.nll_full(Ig, I, L)
        nlls.append(nll.cpu().numpy())
        ests.append(I.cpu().numpy())
        tgts.append(Ig.cpu().numpy())
        sigs.append((L * L).sum(-1).sqrt().cpu().numpy())
        crlbs.append(cr)
        isos.append(iso)
    net.train()
    if not ests:
        return dict(val_nll=float('nan'))
    e = np.concatenate(ests)
    t = np.concatenate(tgts)
    s = np.concatenate(sigs)
    cr = np.concatenate(crlbs)
    iso = np.concatenate(isos)
    d = e - t
    z = d / np.maximum(s, 1e-6)
    res = dict(
        val_nll=float(np.concatenate(nlls).mean()),
        rmse_all=float(np.sqrt(np.mean(d ** 2))),
        crlb_ratio_all=float(np.sqrt(np.mean(d ** 2) / np.mean(cr ** 2))),
        zscore_std_all=float(np.std(z)),
        frac_slope_all=fraction_slope(e, t),
        int_slope_all=intensity_slope(e, t),
        n_matched=int(len(e)),
        n_isolated=int(iso.sum()),
    )
    if iso.sum() > 20:
        di, zi, cri, ei, ti = d[iso], z[iso], cr[iso], e[iso], t[iso]
        res['crlb_ratio_iso'] = float(np.sqrt(np.mean(di ** 2) / np.mean(cri ** 2)))
        res['zscore_std_iso'] = float(np.std(zi))
        res['frac_slope_iso'] = fraction_slope(ei, ti)
        res['int_slope_iso'] = intensity_slope(ei, ti)
        for lo, hi in NI_BINS:
            sel = (ti >= lo) & (ti < hi)
            if sel.sum() >= 30:
                b = f'Ni{lo:g}-{hi:g}' if hi < 1e8 else f'Ni{lo:g}+'
                res[f'iso_ratio_{b}'] = float(np.sqrt(np.mean(di[sel] ** 2) / np.mean(cri[sel] ** 2)))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train ResidWLSNet or FullEmitterIntNet on frozen DetectorNet')
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--out')
    ap.add_argument('--resume', type=int)
    a = ap.parse_args(argv)

    cfg = json.loads(Path(a.config).read_text())
    if a.steps is not None:
        cfg['steps'] = a.steps
    if a.out is not None:
        cfg['out'] = a.out
    if a.resume is not None:
        cfg['resume'] = bool(a.resume)

    arch = cfg['arch']
    out = Path(cfg['out'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.resolved.json').write_text(json.dumps(cfg, indent=1))

    from simcode.util.proctitle import set_title
    title = cfg.get('title') or f'int {run_tag(cfg["out"])}'
    role, *rest = title.split(' ', 1)
    tag = rest[0] if rest else ''
    set_title(role, tag)
    os.environ['SIMCODE_PROCTITLE'] = tag

    torch_backend(cfg)
    dev = 'cuda'
    torch.manual_seed(cfg['seed'])

    from simcode.detector.sigma_scale import load as load_scale
    A, _ = load_base(cfg['base'], dev)
    cal = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    calib = cfg['calib']

    net = build_intensity_net(arch, **cfg['model']).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    print(f'[{arch}] params={n_params:,} model={cfg["model"]}', flush=True)

    wls = jf = tmpl = None
    if arch == 'resid_wls':
        wls_cfg = cfg.get('wls', {})
        wls = WF.JointIntensitySolve(
            T=cfg['model'].get('T', 6),
            bg_poly=wls_cfg.get('bg_poly', 1),
            residual_sigma=wls_cfg.get('residual_sigma', 1.5),
            lam_max=wls_cfg.get('lam_max', 20.0),
            huber_tau=wls_cfg.get('huber_tau', 3.5),
        ).to(dev).eval()
        jf = wls.make_fitter(calib, S=wls.S, bg_poly=wls.K, n_irls0=wls.n_irls0, device=dev)
    else:
        tmpl = PI.PSFTemplate(calib, P=cfg['model'].get('P', 21), device=dev)

    # Validation batches (fixed seed + 7) + exact isolated-spot CRLB
    S_val = make_sim(cfg, cfg['seed'] + 7, cfg['batch'])
    val_data, val_crlb, val_iso = [], [], []
    for sc in S_val.scenes(cfg.get('val_batches', 8), seed=cfg['seed'] + 7):
        v = prepare_scene(S_val, A, sc, cfg['p_joint'], cal, arch)
        cr = gt_ni_crlb(v['lab'], calib, device=dev)[v['ig']]
        iso = isolated_mask(v['lab'], v['ig'], min_dist_px=4.0)
        val_data.append(v)
        val_crlb.append(cr)
        val_iso.append(iso)

    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg.get('weight_decay', 1e-4))
    start_step = 0
    ckpt_path = out / 'last.ckpt'
    if cfg.get('resume', True) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start_step = int(ck['step'])
        print(f'Resumed from {ckpt_path} at step {start_step}', flush=True)

    meta = dict(
        arch=arch, model=cfg['model'], base=cfg['base'], calib=calib,
        p_joint=cfg['p_joint'], wls=cfg.get('wls', {}),
    )
    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(out / 'tb'), purge_step=start_step if start_step else None)
    log_fp = open(out / 'train.log', 'a')

    # Step-0 baseline validation (for ResidWLSNet this verifies exact 0-param WLS parity!)
    if start_step == 0:
        ev0 = evaluate(net, arch, val_data, val_crlb, val_iso, wls=wls, jf=jf, tmpl=tmpl)
        rec0 = dict(step=0, **ev0)
        log_fp.write(json.dumps(rec0) + '\n')
        log_fp.flush()
        print(f'step 0 (init): {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in ev0.items()})}', flush=True)

    steps = int(cfg['steps'])
    log_every = int(cfg.get('log_every', 500))
    save_every = int(cfg.get('save_every', 2500))
    ckpt_every = int(cfg.get('ckpt_every', log_every))
    grad_clip = float(cfg.get('grad_clip', 2.0))
    w_slope = float(cfg.get('w_slope', 0.0))

    pw = int(cfg.get('prefetch_workers', 0))
    if pw > 0:
        src = functools.partial(prefetch_source, cfg, cfg['seed'], cfg['batch'])
        stream = prefetch.Prefetch(
            src, start_step, steps,
            workers=pw, depth=int(cfg.get('prefetch_depth', 2)),
            threads=int(cfg.get('prefetch_threads', 2)), device=0,
        )
    else:
        S_tr = make_sim(cfg, cfg['seed'], cfg['batch'])
        stream = (prepare_scene(S_tr, A, sc, cfg['p_joint'], cal, arch)
                  for sc in S_tr.training_scenes(steps - start_step, start=start_step))

    net.train()
    tr_nlls = []
    t_log = time.time()
    best_val = float('inf')

    try:
        for idx, v in enumerate(stream, start=start_step + 1):
            lr = lr_at(idx - 1, cfg)
            for pg in opt.param_groups:
                pg['lr'] = lr
            opt.zero_grad(set_to_none=True)
            o = forward_batch(net, arch, v, wls=wls, jf=jf, tmpl=tmpl)
            loss, info = loss_fn(o, v, w_slope=w_slope)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            tr_nlls.append(info['nll'])

            if idx % 100 == 0:
                tb.add_scalar('train/nll', float(np.mean(tr_nlls[-100:])), idx)
                tb.add_scalar('train/lr', lr, idx)

            if idx % log_every == 0 or idx == steps:
                dt = (time.time() - t_log) / max(len(tr_nlls), 1)
                ev = evaluate(net, arch, val_data, val_crlb, val_iso, wls=wls, jf=jf, tmpl=tmpl)
                rec = dict(step=idx, train_nll=float(np.mean(tr_nlls)), lr=lr, s_per_step=dt, **ev)
                log_fp.write(json.dumps(rec) + '\n')
                log_fp.flush()
                for k, val in ev.items():
                    if isinstance(val, (int, float)) and np.isfinite(val):
                        tb.add_scalar(f'val/{k}', val, idx)
                tb.flush()
                print(
                    f'step {idx:6d} ({dt:.3f}s) tr_nll={rec["train_nll"]:.3f} val_nll={ev["val_nll"]:.3f} '
                    f'iso_crlb={ev.get("crlb_ratio_iso", float("nan")):.3f} all_crlb={ev["crlb_ratio_all"]:.3f} '
                    f'fslope={ev["frac_slope_all"]:.3f} islope={ev["int_slope_all"]:.3f} zstd={ev["zscore_std_all"]:.3f}',
                    flush=True,
                )
                if ev['val_nll'] < best_val:
                    best_val = ev['val_nll']
                    save_intensity_net(out / 'emitter_int_best.pt', net, dict(meta, step=idx, val=ev))
                tr_nlls.clear()
                t_log = time.time()

            if idx % ckpt_every == 0 or idx == steps:
                tmp = out / 'last.ckpt.tmp'
                torch.save(dict(step=idx, model=net.state_dict(), opt=opt.state_dict(), cfg=cfg), tmp)
                os.replace(tmp, ckpt_path)

            if idx % save_every == 0 or idx == steps:
                save_intensity_net(out / 'emitter_int.pt', net, dict(meta, step=idx))
    finally:
        if hasattr(stream, 'close'):
            stream.close()
        tb.close()
        log_fp.close()
    print(f'Training done -> {out / "emitter_int.pt"}', flush=True)


if __name__ == '__main__':
    main()
