"""Standalone CRLB & intensity/modulation-slope diagnostic for per-frame intensity estimators.

Evaluates one or more intensity models ('physics', 'resid_wls:<weights.pt>', 'emitter_net:<weights.pt>')
on the exact same held-out simulated scenes from a frozen DetectorNet, separating:
  - Isolated spots (nearest other GT emitter > --iso_px, default 4.0 px)
  - All / crowded spots

Reports and plots:
  1. Isolated-spot RMSE / CRLB vs per-frame photon count N_i (target = 1.0)
  2. All-spot (crowded) RMSE / CRLB vs N_i
  3. Per-bin intensity slope dI_hat/dI_true & modulation fraction slope (target = 1.0; flags regression to mean)
  4. Calibration z-score std (I_hat - I_true) / sigma_i vs N_i (target = 1.0)

Example:
  python -m simcode.intensity_solve.eval_crlb \\
    --base /path/to/detector.pt --live /path/to/live_v3.args.json --calib /path/to/calib.psf.zip \\
    --models "0-param WLS=physics" "ResidWLS=resid_wls:/path/rw.pt" "FullEmitter=emitter_net:/path/fe.pt" \\
    --out /path/to/crlb_diag
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simcode.detector.infer import load_base
from simcode.detector.sim import SimWindow
from simcode.detector.sigma_scale import load as load_scale
from simcode.detector.tb import gt_ni_crlb
from . import templates as PI
from . import widefield as WF
from .emitter_net import load_intensity_net
from .train_emitter import prepare_scene, isolated_mask, fraction_slope, intensity_slope


PLOT_BINS = [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 1e9)]


def _bin_label(lo, hi):
    return f'{lo:g}-{hi:g}' if hi < 1e8 else f'{lo:g}+'


@torch.no_grad()
def eval_one(spec, scenes, crlbs, isos, calib, dev='cuda'):
    """spec: 'physics' | 'resid_wls:/path/to/weights.pt' | 'emitter_net:/path/to/weights.pt'."""
    if spec == 'physics':
        mode, wpath = 'physics', None
    else:
        mode, wpath = spec.split(':', 1)

    wls = jf = net = tmpl = None
    if mode in ('physics', 'resid_wls'):
        wls = WF.JointIntensitySolve(T=6).to(dev).eval()
        jf = wls.make_fitter(calib, S=wls.S, bg_poly=wls.K, n_irls0=wls.n_irls0, device=dev)
    if mode in ('resid_wls', 'emitter_net'):
        net, _ = load_intensity_net(wpath, dev=dev)
        if mode == 'emitter_net':
            tmpl = PI.PSFTemplate(calib, P=net.P, device=dev)

    ests, tgts, sigs, crs, iss = [], [], [], [], []
    for v, cr, iso in zip(scenes, crlbs, isos):
        ie = v['ie']
        if len(ie) == 0:
            continue
        if mode == 'physics':
            o = wls(v['frames'], v['bgA'], v['det'], jf, v['rn2'], extra=False)
        elif mode == 'resid_wls':
            o0 = wls(v['frames'], v['bgA'], v['det'], jf, v['rn2'], extra=True)
            g, _, _ = WF.JI.stamps(jf.tmpl, v['det']['x'], v['det']['y'], v['det']['z'], None, v['frames'].shape[-2:])
            o = net(v['frames'], v['det'], o0, g)
        else:
            o = net(v['frames'], v['det'], v['p_map'], tmpl, cand=v['cand'])
        I, L, Ig = o['I'][ie], o['L'][ie], v['Ni']
        ests.append(I.cpu().numpy())
        tgts.append(Ig.cpu().numpy())
        sigs.append((L * L).sum(-1).sqrt().cpu().numpy())
        crs.append(cr)
        iss.append(iso)

    e = np.concatenate(ests)
    t = np.concatenate(tgts)
    s = np.concatenate(sigs)
    cr = np.concatenate(crs)
    iso = np.concatenate(iss)

    def summarize(mask):
        em, tm, sm, crm = e[mask], t[mask], s[mask], cr[mask]
        dm = em - tm
        zm = dm / np.maximum(sm, 1e-6)
        bins = []
        for lo, hi in PLOT_BINS:
            sel = (tm >= lo) & (tm < hi)
            n = int(sel.sum())
            if n < 30:
                bins.append(dict(label=_bin_label(lo, hi), lo=lo, hi=hi, n=n,
                                 ratio=None, rmse=None, crlb=None, bias_crlb=None, zstd=None, slope=None))
                continue
            rm = float(np.sqrt(np.mean(dm[sel] ** 2)))
            cm = float(np.sqrt(np.mean(crm[sel] ** 2)))
            sl = intensity_slope(em[sel], tm[sel])
            bins.append(dict(
                label=_bin_label(lo, hi), lo=lo, hi=hi, n=n,
                ratio=rm / cm, rmse=rm, crlb=cm,
                bias_crlb=float(np.mean(dm[sel]) / cm),
                zstd=float(np.std(zm[sel])),
                slope=sl,
            ))
        return dict(
            n_emitters=int(len(em)),
            ratio_all=float(np.sqrt(np.mean(dm ** 2) / np.mean(crm ** 2))),
            rmse_all=float(np.sqrt(np.mean(dm ** 2))),
            crlb_all=float(np.sqrt(np.mean(crm ** 2))),
            zstd_all=float(np.std(zm)),
            frac_slope=fraction_slope(em, tm),
            int_slope=intensity_slope(em, tm),
            bins=bins,
        )

    return dict(
        spec=spec,
        isolated=summarize(iso),
        all=summarize(np.ones(len(iso), dtype=bool)),
        crowded=summarize(~iso),
    )


def make_plot(results, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [_bin_label(lo, hi) for lo, hi in PLOT_BINS]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=160)
    colors = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']

    for idx, (name, res) in enumerate(results.items()):
        col = colors[idx % len(colors)]
        # Panel A: Isolated RMSE / CRLB
        y_iso = [b['ratio'] if b['ratio'] is not None else np.nan for b in res['isolated']['bins']]
        axes[0, 0].plot(x, y_iso, '-o', color=col, lw=2,
                        label=f"{name} (all={res['isolated']['ratio_all']:.2f})")
        # Panel B: All (incl. crowded) RMSE / CRLB
        y_all = [b['ratio'] if b['ratio'] is not None else np.nan for b in res['all']['bins']]
        axes[0, 1].plot(x, y_all, '-s', color=col, lw=2,
                        label=f"{name} (all={res['all']['ratio_all']:.2f}, crwd={res['crowded']['ratio_all']:.2f})")
        # Panel C: Per-bin intensity slope + overall fraction slope in legend
        y_sl = [b['slope'] if b['slope'] is not None else np.nan for b in res['all']['bins']]
        axes[1, 0].plot(x, y_sl, '-^', color=col, lw=2,
                        label=f"{name} (frac_sl={res['all']['frac_slope']:.3f}, int_sl={res['all']['int_slope']:.3f})")
        # Panel D: Z-score std (isolated solid, all dashed)
        y_zi = [b['zstd'] if b['zstd'] is not None else np.nan for b in res['isolated']['bins']]
        y_za = [b['zstd'] if b['zstd'] is not None else np.nan for b in res['all']['bins']]
        axes[1, 1].plot(x, y_zi, '-o', color=col, lw=2, label=f"{name} iso ({res['isolated']['zstd_all']:.2f})")
        axes[1, 1].plot(x, y_za, '--x', color=col, lw=1.4, alpha=0.75, label=f"{name} all ({res['all']['zstd_all']:.2f})")

    titles = [
        'Isolated spots: RMSE / CRLB (target = 1.0)',
        'All spots (incl. crowded): RMSE / CRLB',
        'Intensity slope dÎ / dI_true per bin (target = 1.0)',
        'Uncertainty calibration: z-score std (target = 1.0)',
    ]
    ylabels = ['RMSE / CRLB', 'RMSE / CRLB', 'OLS Slope', 'std((Î - I) / σ)']
    for ax, title, yl in zip(axes.ravel(), titles, ylabels):
        ax.axhline(1.0, color='k', ls=':', lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20)
        ax.set_xlabel('True per-frame photons N_i')
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylim(0.8, 3.0)
    axes[0, 1].set_ylim(0.8, 4.0)
    axes[1, 0].set_ylim(0.5, 1.3)
    axes[1, 1].set_ylim(0.4, 2.2)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description='CRLB and intensity/modulation slope evaluation')
    ap.add_argument('--base', required=True, help='Frozen DetectorNet weights (.pt)')
    ap.add_argument('--sigma_scale', default='', help='Optional DetectorNet sigma_scale.json')
    ap.add_argument('--live', required=True, help='Simulator live args.json')
    ap.add_argument('--calib', required=True, help='PSF calibration (.psf.zip)')
    ap.add_argument('--models', nargs='+', required=True, help='List of "Label=spec" items')
    ap.add_argument('--out', required=True, help='Output prefix (writes <out>.json and <out>.png)')
    ap.add_argument('--nb', type=int, default=24, help='Number of held-out batches')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--halo', type=int, default=0)
    ap.add_argument('--seed', type=int, default=99001)
    ap.add_argument('--p_joint', type=float, default=0.5)
    ap.add_argument('--label_min', type=float, default=300.0)
    ap.add_argument('--photon_label', default='detected')
    ap.add_argument('--iso_px', type=float, default=4.0)
    a = ap.parse_args(argv)

    dev = 'cuda'
    A, _ = load_base(a.base, dev)
    cal = load_scale(a.sigma_scale) if a.sigma_scale else None
    S = SimWindow(a.live, a.seed, a.batch, size=a.size, halo=a.halo,
                  label_min=a.label_min, photon_label=a.photon_label)
    scenes, crlbs, isos = [], [], []
    for sc in S.scenes(a.nb, seed=a.seed):
        v = prepare_scene(S, A, sc, a.p_joint, cal)
        cr = gt_ni_crlb(v['lab'], a.calib, device=dev)[v['ig']]
        iso = isolated_mask(v['lab'], v['ig'], min_dist_px=a.iso_px)
        scenes.append(v)
        crlbs.append(cr)
        isos.append(iso)

    results = {}
    for item in a.models:
        name, spec = item.split('=', 1)
        res = eval_one(spec, scenes, crlbs, isos, a.calib, dev=dev)
        results[name] = res
        print(
            f'{name:18s} | iso RMSE/CRLB={res["isolated"]["ratio_all"]:.3f} (zstd={res["isolated"]["zstd_all"]:.2f}, '
            f'fslope={res["isolated"]["frac_slope"]:.3f}) | '
            f'all RMSE/CRLB={res["all"]["ratio_all"]:.3f} (crwd={res["crowded"]["ratio_all"]:.3f}, '
            f'fslope={res["all"]["frac_slope"]:.3f}, islope={res["all"]["int_slope"]:.3f})',
            flush=True,
        )

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.with_suffix('.json').write_text(json.dumps(results, indent=1))
    make_plot(results, out_p.with_suffix('.png'))
    print(f'Saved -> {out_p.with_suffix(".png")}', flush=True)


if __name__ == '__main__':
    main()
