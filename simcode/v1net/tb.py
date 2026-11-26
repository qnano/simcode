"""TensorBoard logging of the v1net trainers (<run dir>/tb/): train loss (every 100 steps), validation loss and the xyz precision / per-frame
intensity error of the validation set (every log interval), per-frame intensity error / CRLB per photon bin and the
intensity z-scores (int_crlb/, every tb_crlb_every steps), validation crops with GT and estimates (every 5000 steps)."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment



PX_NM = 108.33          # nominal pixel size of the m1809 setup, for the nm scale of x / y


def match(out, lab, p_th=0.5, dxy=1., dz=0.5, model=None, rule=None):
    """out [B, 1, C, H, W] (columns p, x, y, z, ...; N_i at 1 + n_base + i), lab: Sim6.labels dict. Matches per frame (Hungarian,
    sqrt((d_xy / 1 px)^2 + (d_z / 0.5 um)^2) <= 1). Returns dict with the estimate rows, the matches and counts."""
    est, ef = detections(out, p_th, model, rule)
    ie, ig = match_positions(est[:, 1:4], ef, lab, dxy, dz)
    gf = lab['fov']
    return dict(est=est, ef=ef, ie=ie, ig=ig, n_est=len(ef), n_gt=len(gf))


def match_positions(xyz, ef, lab, dxy, dz):
    gf = lab['fov'].cpu().numpy()
    gx, gy, gz = (lab[k].cpu().numpy() for k in 'xyz')
    ie, ig = [], []
    for f in np.unique(np.concatenate([ef, gf])):
        e, g = np.flatnonzero(ef == f), np.flatnonzero(gf == f)
        if len(e) == 0 or len(g) == 0: continue
        d = np.sqrt(((xyz[e, 0, None] - gx[g])**2 + (xyz[e, 1, None] - gy[g])**2)/dxy**2 + ((xyz[e, 2, None] - gz[g])**2)/dz**2)
        r, c = linear_sum_assignment(np.where(d <= 1, d, min(d.shape) + 1.))
        k = d[r, c] <= 1
        ie.append(e[r[k]]); ig.append(g[c[k]])
    ie = np.concatenate(ie) if ie else np.zeros(0, int); ig = np.concatenate(ig) if ig else np.zeros(0, int)
    return ie, ig


def detections(out, p_th=0.5, model=None, rule=None):
    """Detections of the pipeline's default rule (offset-aware merging, simcode.v1net.decode_rules via infer.window_rows) with merged
    p >= p_th -> est [n, C] in the network's column layout (p, mu ..., sigma ...), frame index [n]."""
    from .infer import window_rows
    from .decode_rules import layout
    r = window_rows(out.detach().float(), p_min=p_th, model=model, rule=rule, raw_th=.05 if rule == 'v1' else .1)
    n = model.gmm_params if model is not None else layout(out.shape[2])[0]
    cols = [r['p']] + [r[k] for k in ('x', 'y', 'z', 'bg', 'N')]
    if n > 5 and r['Ni'] is not None: cols += [r['Ni'][:, i] for i in range(r['Ni'].shape[1])]
    cols += [r[k] for k in ('sx', 'sy', 'sz')] + [torch.zeros_like(r['p']), r['sN']]
    if n > 5 and r['sNi'] is not None: cols += [r['sNi'][:, i] for i in range(r['sNi'].shape[1])]
    est = torch.stack([torch.as_tensor(c, device=r['p'].device if torch.is_tensor(r['p']) else None).float() for c in cols], 1)
    if 'cov_xyz' in r:
        est = torch.cat((est, r['cov_xyz'].flatten(1)), 1)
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


NI_BINS = [(0, 100), (100, 300), (300, 1000), (1000, 1e9)]   # per-frame label photons N_i for the per-frame intensity / CRLB panel


def ni_crlb_from_psf(g, n_i, bg, var=0., mass=1.):
    """CRLB (standard deviation) of the photon count of ONE frame at known position and known background: the PSF image g [n, P, P]
    (model normalisation: the frame's model photons n_model put n_model * g into the pixels), the label photons n_i [n] of the frame in
    units where the label = mass x the model photons (mass [n]: the PSF mass on the render support for 'detected' labels, 1 for 'model'
    labels), per-pixel background bg [n] (uniform over the ROI) and read-noise variance var (e^2). Expected image
    mu_k = (n_i / mass) g_k + bg; Fisher information I = sum_k (g_k / mass)^2 / (mu_k + var); CRLB = 1 / sqrt(I). -> [n]."""
    n_i, bg = torch.as_tensor(n_i, dtype=g.dtype, device=g.device), torch.as_tensor(bg, dtype=g.dtype, device=g.device)
    mass = torch.as_tensor(mass, dtype=g.dtype, device=g.device).expand_as(n_i)
    var = torch.as_tensor(var, dtype=g.dtype, device=g.device).expand_as(n_i)
    q = g.flatten(1)/mass[:, None]
    mu = (n_i[:, None]*q + bg[:, None]).clamp_min(1e-9)
    return 1./torch.sqrt((q**2/(mu + var[:, None])).sum(1))


def gt_ni_crlb(lab, calib, roisize=41, z_range=(0., 0.7), device='cuda'):
    """Per-frame intensity CRLB [n, 6] of every GT emitter (ni_crlb_from_psf): the scene's PSF (calib_psf of the calibration, roisize 41 =
    the simulator's render support, mean over the pattern angles) at the emitter's sub-pixel position / height, the frame's label photons
    N_i, the frame's background at the emitter's pixel (lab['bgi']), the read-noise variance there (lab['rn2']); 'detected' labels:
    mass = lab['psf_sum'] of the frame (the label units), else 1. Isolated emitter (neighbours ignored), x, y, z, bg known, Poisson +
    Gaussian read noise (variance mu + rn^2), gain errors / ADU rounding ignored."""
    from simcode import psf as spsf
    psf = spsf.calib_psf(calib, roisize, device=device, z_range=z_range)
    pos = torch.stack([lab['x'] - lab['x'].round(), lab['y'] - lab['y'].round(), lab['z']], 1).float().to(device)
    w = lab['Ni'].shape[1]
    out = []
    for i in range(0, len(pos), 4096):
        g = psf.render(pos[i:i + 4096]).float()
        sl = slice(i, i + 4096)
        rn2 = lab['rn2'][sl].float() if 'rn2' in lab else 0.
        cols = []
        for f in range(w):
            mass = lab['psf_sum'][sl, f].float() if 'psf_sum' in lab else 1.
            cols.append(ni_crlb_from_psf(g, lab['Ni'][sl, f].float(), lab['bgi'][sl, f].float(), rn2, mass))
        out.append(torch.stack(cols, 1))
    return (torch.cat(out) if out else torch.zeros(0, w)).cpu().numpy()


class TB:
    def __init__(self, out, start=0, n_base=5, n_int=0, calib=None, labs=None, model=None, rule=None):
        from torch.utils.tensorboard import SummaryWriter
        self.w = SummaryWriter(str(out/'tb'), purge_step=start if start else None)
        self.model, self.rule = model, rule
        self.n_base, self.n_int = n_base, n_int
        self.cr = None
        self.cr_ni = None
        if calib and labs:
            try:
                self.cr = [gt_crlb(l, calib) for l in labs]
            except Exception as e:                       # no CRLB for this PSF: the ratio scalars are skipped
                print('CRLB unavailable, precision/CRLB scalars skipped:', repr(e), flush=True)
            if n_int:
                try:
                    self.cr_ni = [gt_ni_crlb(l, calib) for l in labs]
                except Exception as e:
                    print('per-frame intensity CRLB unavailable, int_crlb panel skipped:', repr(e), flush=True)

    def train(self, step, loss, lr=None):
        self.w.add_scalar('train/loss', loss, step)
        if lr is not None:
            self.w.add_scalar('train/lr', lr, step)

    def validation(self, step, loss, outs, labs, crlb_ratio=False):
        """outs / labs: per validation batch network output and Sim6.labels. Matched emitters: p >= 0.5, within 1 px / 500 nm z."""
        nt = self.n_base + self.n_int                      # sigma of parameter i at column 1 + nt + i
        err = {k: [] for k in 'xyz'}; zs = {k: [] for k in 'xyz'}; di = []; ratio = []; est_N = []; true_N = []; cr = []
        zi, ti, cri = [], [], []                           # per-frame intensity z-scores, label N_i, CRLB of N_i (matched emitters)
        whitened, correlations = [], []
        ne = ng = nm = 0
        for bi, (out, lab) in enumerate(zip(outs, labs)):
            m = match(out, lab, model=self.model, rule=self.rule)
            e, g = m['est'][m['ie']], m['ig']
            ne += m['n_est']; ng += m['n_gt']; nm += len(g)
            for i, k in enumerate('xyz'):
                d = e[:, 1 + i] - lab[k].cpu().numpy()[g]
                err[k].append(d); zs[k].append(d/e[:, 1 + nt + i])
            if len(g) and e.shape[1] == 1 + 2*nt + 9:
                cov = e[:, -9:].reshape(-1, 3, 3)
                err_xyz = np.stack([err[k][-1] for k in 'xyz'], -1)
                whitened.append(np.linalg.solve(np.linalg.cholesky(cov), err_xyz[..., None])[..., 0])
                s = np.sqrt(cov.diagonal(axis1=1, axis2=2))
                correlations.append(cov[:, [1,2,2], [0,0,1]] / (s[:, [1,2,2]] * s[:, [0,0,1]]))
            est_N.append(e[:, 1 + 4]); true_N.append(lab['N'].cpu().numpy()[g])
            if self.n_int:
                d = e[:, 1 + self.n_base:1 + nt] - lab['Ni'].cpu().numpy()[g]
                di.append(d)
                zi.append(d/e[:, 1 + nt + self.n_base:1 + 2*nt]); ti.append(lab['Ni'].cpu().numpy()[g])
                if crlb_ratio and self.cr_ni is not None:
                    cri.append(self.cr_ni[bi][g])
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
        if whitened:
            from scipy.stats import chi2, norm
            z = c(whitened)
            for i, name in enumerate(('xy', 'xz', 'yz')):
                w.add_histogram('position/rho_' + name, c(correlations)[:, i], step)
            for i, name in enumerate('xyz'):
                w.add_scalar('position/coverage_1sd_' + name, np.mean(np.abs(z[:, i]) <= 1), step)
                w.add_histogram('position/pit_' + name, norm.cdf(z[:, i]), step)
            w.add_histogram('position/pit_joint', chi2.cdf((z*z).sum(1), 3), step)
        w.add_scalar('validation/recall', nm/max(ng, 1), step)
        w.add_scalar('validation/precision', nm/max(ne, 1), step)
        w.add_scalar('validation/jaccard', nm/max(ne + ng - nm, 1), step)
        en, tn = c(est_N), c(true_N)
        w.add_scalar('validation/photon_bias_median_ratio', float(np.median(en/tn)) if nm else float('nan'), step)
        w.add_scalar('validation/photon_rel_rmse', float(np.sqrt(np.mean(((en - tn)/tn)**2))) if nm else float('nan'), step)
        res = {}
        if self.n_int:
            w.add_scalar('validation/rmse_Ni_photons', r(di), step)
            if nm:
                z_ = c(zi); w.add_scalar('validation/zscore_Ni', float(np.std(z_)), step)
            if cri:
                res = self.int_crlb(step, c(di), c(zi), c(ti), c(cri))
        if cr:
            crl, tn = c(cr), tn
            for lo, hi in BINS:
                sel = (tn >= lo) & (tn < hi)
                if sel.sum() < 20: continue
                for i, k in enumerate('xyz'):
                    w.add_scalar(f'crlb_ratio/{k}_N{lo:g}-{hi:g}', float(np.sqrt(np.mean(c(err[k])[sel]**2)/np.mean(crl[sel, i]**2))), step)
        w.flush()
        return dict(matched=nm, estimates=ne, gt=ng, **res)

    def bg_frames(self, step, outs, maps, angles=None):
        """Per-frame background panel bg_frames/ (bg_frames > 1 models; every log interval). Over all pixels of the validation windows:
        relative RMSE of each frame's map, rms((bg_t - true) / true) (rel_rmse_t{t}; all frames rel_rmse_all), relative bias
        (rel_bias_all), relative RMSE of the window sum (rel_rmse_window). Frame-to-frame ratio per window (spatial means of the maps):
        bg_t / bg_0, rms of est - true (ratio_err_t{t}); with the pattern angle of every frame (angles [B, 6] per batch), the angle ratio
        mean(angle-1 frames) / mean(angle-0 frames) per window: rms error (angle_ratio_rmse), mean error (angle_ratio_bias), the true
        spread (angle_ratio_true_sd); the same per pixel (angle_ratio_px_rmse). -> scalars."""
        T = maps[0].shape[1]
        start = 1 + 2*(self.n_base + self.n_int)
        est = torch.cat([o[:, 0, start:start+T].float() for o in outs]); tru = torch.cat([m.float() for m in maps])
        w, res = self.w, {}
        def put(k, v):
            res[k] = float(v); w.add_scalar('bg_frames/' + k, float(v), step)
        rel = (est - tru)/tru
        for t in range(T):
            put(f'rel_rmse_t{t}', rel[:, t].pow(2).mean().sqrt())
        put('rel_rmse_all', rel.pow(2).mean().sqrt()); put('rel_bias_all', rel.mean())
        put('rel_rmse_window', ((est.sum(1) - tru.sum(1))/tru.sum(1)).pow(2).mean().sqrt())
        me, mt = est.mean((2, 3)), tru.mean((2, 3))                                           # [N, T] spatial means
        for t in range(1, T):
            put(f'ratio_err_t{t}', (me[:, t]/me[:, 0].clamp(min=1e-3) - mt[:, t]/mt[:, 0]).pow(2).mean().sqrt())
        if angles is not None:
            a = torch.cat([x.to(est.device) for x in angles]).float()                         # [N, T]
            ok = (a == 0).any(1) & (a == 1).any(1)
            if ok.any():
                a, e, g, me, mt = a[ok], est[ok], tru[ok], me[ok], mt[ok]
                m = lambda v, k: (v*(a == k)).sum(1)/(a == k).sum(1)
                re, rt = m(me, 1)/m(me, 0).clamp(min=1e-3), m(mt, 1)/m(mt, 0)
                put('angle_ratio_rmse', (re - rt).pow(2).mean().sqrt()); put('angle_ratio_bias', (re - rt).mean())
                put('angle_ratio_true_sd', rt.std())
                ap = a[:, :, None, None]
                mp = lambda v, k: (v*(ap == k)).sum(1)/(ap == k).sum(1)
                put('angle_ratio_px_rmse', (mp(e, 1)/mp(e, 0).clamp(min=1e-3) - mp(g, 1)/mp(g, 0)).pow(2).mean().sqrt())
        w.flush()
        return res

    def int_crlb(self, step, d, z, t, cr):
        """Per-frame intensity panel int_crlb/ (every tb_crlb_every steps): per bin of the frame's label photons N_i (NI_BINS), RMSE of N_i,
        the RMS CRLB (gt_ni_crlb), their ratio (1 = at the bound), mean error / RMS CRLB (bias), z-score std / mean ((N_i est - true) / sigma_i);
        all-frames ratio and z-score std. d, z, t, cr: [m, 6] matched emitters x frames. Returns the scalars (dict)."""
        d, z, t, cr = (a.ravel() for a in (d, z, t, cr))
        w, res = self.w, {}
        def put(k, v):
            res[k] = float(v); w.add_scalar('int_crlb/' + k, float(v), step)
        for lo, hi in NI_BINS:
            sel = (t >= lo) & (t < hi)
            if sel.sum() < 20: continue
            b = f'Ni{lo:g}-{hi:g}' if hi < 1e8 else f'Ni{lo:g}+'
            rm, crm = np.sqrt(np.mean(d[sel]**2)), np.sqrt(np.mean(cr[sel]**2))
            put(f'ratio_{b}', rm/crm); put(f'rmse_{b}', rm); put(f'crlb_{b}', crm); put(f'bias_over_crlb_{b}', np.mean(d[sel])/crm)
            put(f'zscore_std_{b}', np.std(z[sel])); put(f'zscore_mean_{b}', np.mean(z[sel])); put(f'n_{b}', sel.sum())
        if len(d):
            put('ratio_all', np.sqrt(np.mean(d**2)/np.mean(cr**2))); put('zscore_std_all', np.std(z))
        return res

    def images(self, step, frames, out, lab, n=4):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        est, ef = detections(out, 0.5, self.model, self.rule)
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
