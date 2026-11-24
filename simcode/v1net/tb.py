"""TensorBoard logging of the v1net trainers (<run dir>/tb/): train loss (every 100 steps), validation loss and the xyz precision / per-frame
intensity error of the validation set (every log interval), validation crops with GT and estimates (every 5000 steps)."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment



PX_NM = 108.33          # nominal pixel size of the m1809 setup, for the nm scale of x / y


def match(out, lab, p_th=0.5, dxy=1., dz=0.5):
    """out [B, 1, C, H, W] (columns p, x, y, z, ...; N_i at 1 + n_base + i), lab: Sim6.labels dict. Matches per frame (Hungarian,
    sqrt((d_xy / 1 px)^2 + (d_z / 0.5 um)^2) <= 1). Returns dict with the estimate rows, the matches and counts."""
    est, ef = detections(out, p_th)
    gf = lab['fov'].cpu().numpy()
    gx, gy, gz = (lab[k].cpu().numpy() for k in 'xyz')
    ie, ig = [], []
    for f in np.unique(np.concatenate([ef, gf])):
        e, g = np.flatnonzero(ef == f), np.flatnonzero(gf == f)
        if len(e) == 0 or len(g) == 0: continue
        d = np.sqrt(((est[e, 1, None] - gx[g])**2 + (est[e, 2, None] - gy[g])**2)/dxy**2 + ((est[e, 3, None] - gz[g])**2)/dz**2)
        r, c = linear_sum_assignment(d)
        k = d[r, c] <= 1
        ie.append(e[r[k]]); ig.append(g[c[k]])
    ie = np.concatenate(ie) if ie else np.zeros(0, int); ig = np.concatenate(ig) if ig else np.zeros(0, int)
    return dict(est=est, ef=ef, ie=ie, ig=ig, n_est=len(ef), n_gt=len(gf))


def detections(out, p_th=0.5):
    """Detections of the pipeline's default rule (offset-aware merging, simcode.v1net.decode_rules via infer.window_rows) with merged
    p >= p_th -> est [n, C] in the network's column layout (p, mu ..., sigma ...), frame index [n]."""
    from .infer import window_rows
    from .decode_rules import grid_from_v1net
    r = window_rows(out.detach().float(), p_min=p_th)
    o = out[:, 0]
    n = (o.shape[1] - 1)//2
    cols = [r['p']] + [r[k] for k in ('x', 'y', 'z', 'bg', 'N')]
    if n > 5 and r['Ni'] is not None: cols += [r['Ni'][:, i] for i in range(r['Ni'].shape[1])]
    cols += [r[k] for k in ('sx', 'sy', 'sz')] + [torch.zeros_like(r['p']), r['sN']]
    if n > 5 and r['sNi'] is not None: cols += [r['sNi'][:, i] for i in range(r['sNi'].shape[1])]
    est = torch.stack([torch.as_tensor(c, device=r['p'].device if torch.is_tensor(r['p']) else None).float() for c in cols], 1)
    b = r['b']
    return est.cpu().numpy(), (b.cpu().numpy() if torch.is_tensor(b) else np.asarray(b))


BINS = [(0, 200), (200, 500), (500, 1000), (1000, 1e9)]       # window photons (photoelectrons) for the precision / CRLB ratio


def gt_crlb(lab, calib, z_range=(0., 0.7), device='cuda'):
    """Widefield CRLB (Poisson, torch_psf.fit.crlb, the scene's PSF) of every GT emitter: x, y px, z um, N photoelectrons, using the
    window total N and the window-sum background at its pixel (the pattern-free 6-frame sum, as DECODE sees it; modulation information
    not used, so a SIM-aware estimator may legitimately beat it). Read noise ignored. -> [n, 4] numpy."""
    from torch_psf.fit import crlb
    from simcode import psf as spsf
    psf = spsf.calib_psf(calib, 17, device=device, z_range=z_range)
    # model-total photons (photon_label 'detected': the labels' N_model; the CRLB's PSF is the model's)
    th = torch.stack([lab['x'] - lab['x'].round(), lab['y'] - lab['y'].round(), lab['z'], lab.get('N_model', lab['N']), lab['bg']], 1).float()
    return torch.cat([crlb(psf, th[i:i + 8192]) for i in range(0, len(th), 8192)]).cpu().numpy()[:, :4]


class TB:
    def __init__(self, out, start=0, n_base=5, n_int=0, calib=None, labs=None):
        from torch.utils.tensorboard import SummaryWriter
        self.w = SummaryWriter(str(out/'tb'), purge_step=start if start else None)
        self.n_base, self.n_int = n_base, n_int
        self.cr = None
        if calib and labs:
            try:
                self.cr = [gt_crlb(l, calib) for l in labs]
            except Exception as e:                       # no CRLB for this PSF: the ratio scalars are skipped
                print('CRLB unavailable, precision/CRLB scalars skipped:', repr(e), flush=True)

    def train(self, step, loss, lr=None):
        self.w.add_scalar('train/loss', loss, step)
        if lr is not None:
            self.w.add_scalar('train/lr', lr, step)

    def validation(self, step, loss, outs, labs, crlb_ratio=False):
        """outs / labs: per validation batch network output and Sim6.labels. Matched emitters: p >= 0.5, within 1 px / 500 nm z."""
        nt = self.n_base + self.n_int                      # sigma of parameter i at column 1 + nt + i
        err = {k: [] for k in 'xyz'}; zs = {k: [] for k in 'xyz'}; di = []; ratio = []; est_N = []; true_N = []; cr = []
        ne = ng = nm = 0
        for bi, (out, lab) in enumerate(zip(outs, labs)):
            m = match(out, lab)
            e, g = m['est'][m['ie']], m['ig']
            ne += m['n_est']; ng += m['n_gt']; nm += len(g)
            for i, k in enumerate('xyz'):
                d = e[:, 1 + i] - lab[k].cpu().numpy()[g]
                err[k].append(d); zs[k].append(d/e[:, 1 + nt + i])
            est_N.append(e[:, 1 + 4]); true_N.append(lab['N'].cpu().numpy()[g])
            if self.n_int:
                di.append(e[:, 1 + self.n_base:1 + nt] - lab['Ni'].cpu().numpy()[g])
            if crlb_ratio and self.cr is not None:
                cr.append(self.cr[bi][g])
        c = lambda v: np.concatenate(v) if v else np.zeros(0)
        r = lambda v: float(np.sqrt(np.mean(c(v)**2))) if nm else float('nan')
        sd = lambda v: float(np.std(c(v))) if nm else float('nan')
        w = self.w
        w.add_scalar('validation/loss', loss, step)
        for k, sc in zip('xyz', (PX_NM, PX_NM, 1000)):
            w.add_scalar(f'validation/rmse_{k}_nm', r(err[k])*sc, step)
            w.add_scalar(f'validation/zscore_{k}', sd(zs[k]), step)
        w.add_scalar('validation/recall', nm/max(ng, 1), step)
        w.add_scalar('validation/precision', nm/max(ne, 1), step)
        w.add_scalar('validation/jaccard', nm/max(ne + ng - nm, 1), step)
        en, tn = c(est_N), c(true_N)
        w.add_scalar('validation/photon_bias_median_ratio', float(np.median(en/tn)) if nm else float('nan'), step)
        w.add_scalar('validation/photon_rel_rmse', float(np.sqrt(np.mean(((en - tn)/tn)**2))) if nm else float('nan'), step)
        if self.n_int:
            w.add_scalar('validation/rmse_Ni_photons', r(di), step)
        if cr:
            crl, tn = c(cr), tn
            for lo, hi in BINS:
                sel = (tn >= lo) & (tn < hi)
                if sel.sum() < 20: continue
                for i, k in enumerate('xyz'):
                    w.add_scalar(f'crlb_ratio/{k}_N{lo:g}-{hi:g}', float(np.sqrt(np.mean(c(err[k])[sel]**2)/np.mean(crl[sel, i]**2))), step)
        w.flush()
        return dict(matched=nm, estimates=ne, gt=ng)

    def images(self, step, frames, out, lab, n=4):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        est, ef = detections(out, 0.5)
        fig, ax = plt.subplots(2, 2, figsize=(8, 8))
        for f, a in zip(range(n), ax.ravel()):
            a.imshow(frames[f, 0].cpu().numpy(), cmap='gray', vmin=0, vmax=max(float(np.percentile(frames[f, 0].cpu().numpy(), 99.5)), 1.))
            g = (lab['fov'] == f).cpu().numpy()
            a.scatter(lab['x'].cpu().numpy()[g], lab['y'].cpu().numpy()[g], s=70, facecolors='none', edgecolors='lime', linewidths=1)
            e = ef == f
            a.scatter(est[e, 1], est[e, 2], s=25, marker='x', c='red', linewidths=1)
            a.set_xticks([]); a.set_yticks([]); a.set_title(f'val frame {f}: GT (green), merged p>=0.5 (red)', fontsize=8)
        fig.tight_layout()
        self.w.add_figure('validation/crops', fig, step)
        plt.close(fig)
        self.w.flush()
