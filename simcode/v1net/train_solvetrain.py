"""Fine-tuning of model C (simcode.v1net.joint_learned, the learned joint intensity solve) THROUGH the explicit pattern solve
(simcode.solve.diff_solve: the pipeline's fast solve as a layer, implicit gradients), loss on the FINAL position (solve-train pilot 2026-11-26).

python -m simcode.v1net.train_solvetrain --config RUN/run.json [--steps N --out DIR]

Per step: a batch of live 6-frame SIM scenes with GENERIC random patterns (Sim6 illum=True: the pass-2 scene source, generic pattern in a share
1 - P_STD of the FOVs, the acquisition's pattern in the rest; same PSF / camera / photon scale / bg / density as C's recipe), A frozen -> its
detections (p >= p_joint, the joint set of C), C (initialised from its pass-1 checkpoint) -> per-frame intensities I_t and Cholesky L of the
matched detections (tb.match rule) -> the explicit solve with the TRUE pattern perturbed by the pattern-estimation error model
(illumination.perturb 'real', per FOV), A's prior (x, y, sx, sy; the pipeline's sigma_scale json has no lateral keys), Cj = 0 (v1 rows),
solve calibration box / mix_T / prior_off, brightness noise c and covariance scale a (config) -> posterior mean r and s_cal.
Loss: Gaussian NLL of the TRUE (x, y) under N(r, diag(s_cal^2)) averaged over the matched detections with |r - r_true| < err_cut px
(wrong-period / far solves excluded, counted), + w_int x C's own pass-1 loss (jsolve_loss: intensity NLL / 6 + bg + slope terms of the config).

Validation (fixed held-out batches): position NLL, excluded / wrong-period fractions, modes without gradient (ill / unconverged, weight),
z-scores (sd, q68) of the position, RMSE vs a SIM CRLB per true-photon bin (sim_crlb: isolated emitter, known pattern and on-fractions,
x, y, z, brightness, per-frame bg), A's prior RMSE, per-frame modulation slope vs the TRUE pattern per photon bin (fully-on emitters),
window-intensity bias, C's intensity NLL, median s_cal.
Config keys: live, base, init (C checkpoint: a train_jlearn ckpt or jsolve.pt), init_config (its config.resolved.json), seed, batch, size,
label_min, photon_label, p_joint, steps, lr, warmup, weight_decay, grad_clip, w_int, err_cut, pert_model, pert_scale, cmult, cov_scale,
exact_step (one projected exact-Hessian step after LM30, default false, value 'solve'), value ('solve' | 'refined'), max_step, solve_cal {box, mix_T, prior_off}, val_batches, log_every, save_every, out.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .sim6 import Sim6
from .train import run_tag
from .train_pint import load_base
from . import patch_int as PI
from . import joint_learned as JL
from simcode.solve import diff_solve as DS
from simcode.solve import pattern as PT
from simcode.pattern import illumination as IL

PX_NM = 108.33
NBINS = (150, 400, 700, 1000, 1500, float('inf'))


def effective_recipe(initial, fine):
    cfg = dict(initial, **fine)
    cfg.setdefault('psf_template', 'mean')
    if cfg['psf_template'] not in ('mean', 'per_angle'):
        raise ValueError(f"unknown psf_template {cfg['psf_template']!r}")
    if cfg['photon_label'] not in ('detected', 'model') or not 0 <= cfg['p_joint'] <= 1:
        raise ValueError('invalid photon_label or p_joint for C')
    return cfg


def export_metadata(cfg, model):
    keys = ('base', 'calib', 'psf_template', 'p_joint', 'photon_label', 'steps', 'init')
    photons = 'detected photoelectrons' if cfg['photon_label'] == 'detected' else 'PSF-model photons'
    return dict(model=model, units=f'I_t {photons} per frame, bg_t photoelectrons per pixel per frame',
                **{k: cfg[k] for k in keys}, **({'sigma_scale': cfg.get('sigma_scale')} if model.get('position_cov') else {}),
                note='solve-train fine-tune (train_solvetrain)')


def run_readout(C, fitter, v, cfg):
    angle = v['angle'] if cfg['psf_template'] == 'per_angle' else None
    return C(v['frames'], v['head'], v['feat'], v['bgA'], v['det'], fitter, v['rn2'], angle, bg_t0=v['bg_t0'])


def load_c(init, cfg, dev):
    A, MA = load_base(cfg['base'], dev)
    mk = dict(input_scale=MA['model'].get('input_scale', 0.01), input_offset=MA['model'].get('input_offset', 3.))
    mk.update(cfg['model'])
    C = JL.JointLearnedNet(**mk).to(dev)
    s = torch.load(init, map_location=dev)
    C.load_state_dict(s.get('net', s) if isinstance(s, dict) and 'net' in s else s)
    jf = C.make_fitter(cfg['calib'], S=C.S, bg_poly=C.K, n_irls0=C.n_irls0, psf_template=cfg.get('psf_template', 'mean'), device=dev)
    return A, C, jf, mk


def prepare(S, A, sc, p_joint, pert_model, pert_scale, gen=None, calibration=None):
    lab = S.labels(sc)
    sl = slice(S.mid*6, (S.mid + 1)*6)
    frames = sc['frames'][:, sl].float()
    out, head, feat = PI.a_maps(A, frames)
    r = PI.calibrated_rows(out, A, p_joint, calibration)
    h, w = frames.shape[-2:]
    det = JL.det_dict(r)
    ie, ig = PI.match_rows(r, lab)
    dev = frames.device
    patt = sc['patt'][:, sl].float()
    pest = IL.perturb(patt, h, w, pert_scale, pert_model)
    ie = torch.as_tensor(ie, device=dev, dtype=torch.long); ig = torch.as_tensor(ig, device=dev, dtype=torch.long)
    return dict(frames=frames, head=head, feat=feat, bgA=out[:, 0, 4], det=det, ie=ie, ig=ig, lab=lab,
                Ni=lab['Ni'][ig].float(), rn2=(sc['rn'][:, 0].float()**2) if sc.get('rn') is not None else torch.tensor(0., device=dev),
                angle=S.angles(sc)[det['b'].long()], bg_true=sc['bg'][:, sl].float(), bg_t0=JL.a_bg_frames(A, out), patt=patt, pest=pest, n_det=len(r['p']), n_gt=len(lab['x']))


def solve_inputs(v, o):
    """the solve inputs of the matched detections: I, L (C), r0, sp (A), Cj = 0, pt (perturbed pattern of the FOV), r_true"""
    ie, ig, d = v['ie'], v['ig'], v['det']
    b = d['b'][ie].long()
    I, L = o['I'][ie].float(), o['L'][ie].float()
    r0 = torch.stack([d['x'][ie], d['y'][ie]], 1).float()
    sp = torch.stack([d['sx'][ie], d['sy'][ie]], 1).float().clamp(min=1e-3)
    Cj = torch.zeros(len(ie), I.shape[1], 2, device=I.device)
    if 'cov_xyz' in d:
        sp = torch.linalg.cholesky(d['cov_xyz'][ie, :2, :2])
    if 'C' in o:
        Cj, L = o['C'][ie], o['L_cond'][ie]
    rt = torch.stack([v['lab']['x'][ig], v['lab']['y'][ig]], 1).float()
    return I, L, r0, sp, Cj, v['pest'][b], rt, b


def run_solve(I, L, r0, sp, Cj, pt, sc):
    Ii, Sig, r0i, spi, Cji = DS.make_inputs(I.detach(), L.detach(), r0, sp, Cj, sc['cov_scale'])
    md = DS.find_modes(Ii, Sig, r0i, spi, pt, Cji, box=sc['box'], cmult=sc['cmult'], temp=sc['mix_T'])
    o = DS.solve_layer(I, L, r0, sp, pt, Cj, md, c=sc['cmult'], a=sc['cov_scale'], value=sc['value'], max_step=sc['max_step'],
                       newton=sc.get('newton', 0), exact_step=sc.get('exact_step', False))
    return o, md


def pos_loss(o, rt, err_cut):
    err = (o['r'] - rt).detach().norm(dim=1)
    s = o['s_cal']
    fin = torch.isfinite(o['r']).all(1) & torch.isfinite(rt).all(1) & torch.isfinite(s).all(1) & (s > 0).all(1)
    keep = fin & o.get('valid', True) & (err < err_cut)
    nll, z = DS.position_nll(o['r'][keep], s[keep], rt[keep])
    loss = nll.sum() / max(len(nll), 1)
    panel_z = torch.full_like(rt, float('nan'))
    panel_nll = torch.full_like(err, float('nan'))
    panel_z[keep], panel_nll[keep] = z.detach(), nll.detach()
    return loss, dict(keep=keep, err=err, z=panel_z, nll=panel_nll, fin=fin)


def finite_matches(v, o):
    """Discard invalid matched inputs before the batched linear algebra and auxiliary NLL."""
    I, L, r, sp, _, pt, rt, _ = solve_inputs(v, o)
    valid = torch.ones_like(v['ie'], dtype=torch.bool)
    for t in (I, L, r, sp, pt, rt, v['Ni']):
        valid &= torch.isfinite(t.flatten(1)).all(1)
    return dict(v, **{key: v[key][valid] for key in ('ie', 'ig', 'Ni', 'crlb') if key in v})


# ------------------------------------------------------------------------------------------------ SIM CRLB
@torch.no_grad()
def sim_crlb(psf, lab, ig, patt_rows, chunk=1024, h=(2e-3, 2e-3, 2e-3)):
    """CRLB (px) of x, y of the matched labels ig: isolated emitter, 6 frames mu_t = N_t g(q; r, z) / mass_t + bg_t with
    N_t = B N_t^true P_t(r) / P_t(r_true) (known pattern patt_rows [n,6,5] = TRUE pattern, known on-fractions), parameters x, y, z, B,
    bg_0..bg_5; Poisson + read noise (variance mu + rn^2); PSF derivatives by central differences."""
    dev = patt_rows.device
    x, y, z = lab['x'][ig].float(), lab['y'][ig].float(), lab['z'][ig].float()
    Ni = lab['Ni'][ig].float(); bgi = lab['bgi'][ig].float()
    mass = lab['psf_sum'][ig].float() if 'psf_sum' in lab else torch.ones_like(Ni)
    rn2 = lab['rn2'][ig].float() if 'rn2' in lab else torch.zeros_like(x)
    out = []
    for c0 in range(0, len(x), chunk):
        s = slice(c0, c0 + chunk)
        pos = torch.stack([x[s] - x[s].round(), y[s] - y[s].round(), z[s]], 1)
        g = psf.render(pos).float()
        dg = []
        for j in range(3):
            e = torch.zeros_like(pos); e[:, j] = h[j]
            dg.append((psf.render(pos + e).float() - psf.render(pos - e).float())/(2*h[j]))
        il, dx, dy = PT.illum_at(patt_rows[s], x[s], y[s])
        n = len(pos); F = torch.zeros(n, 10, 10, device=dev)
        for t in range(6):
            q = (g/mass[s, t, None, None]).flatten(1)
            Nt = Ni[s, t, None]
            mu = (Nt*q + bgi[s, t, None]).clamp(min=1e-9)
            wv = 1.0/(mu + rn2[s, None])
            D = torch.zeros(n, q.shape[1], 10, device=dev)
            D[..., 0] = Nt*((dg[0]/mass[s, t, None, None]).flatten(1) + q*(dx[:, t]/il[:, t].clamp(min=1e-6))[:, None])
            D[..., 1] = Nt*((dg[1]/mass[s, t, None, None]).flatten(1) + q*(dy[:, t]/il[:, t].clamp(min=1e-6))[:, None])
            D[..., 2] = Nt*(dg[2]/mass[s, t, None, None]).flatten(1)
            D[..., 3] = Nt*q
            D[..., 4 + t] = 1.
            F += torch.einsum('npi,np,npj->nij', D, wv, D)
        Ci = torch.linalg.pinv(F.double()).float()
        out.append(Ci.diagonal(dim1=1, dim2=2)[:, :2].clamp(min=0).sqrt())
    return torch.cat(out) if out else torch.zeros(0, 2, device=dev)


def slope(fe, ft):
    ftc = ft - ft.mean()
    return float(((fe - fe.mean())*ftc).sum()/(ftc*ftc).sum().clamp(min=1e-12))


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--out', type=Path)
    ap.add_argument('--val_only', action='store_true')
    a = ap.parse_args(argv)
    cfg = dict(seed=20261126, batch=32, size=64, halo=0, label_min=150, photon_label='detected', p_joint=0.5, steps=3000, lr=5e-5,
               warmup=200, weight_decay=1e-4, grad_clip=1.0, w_int=0.0, err_cut=0.75, pert_model='real', pert_scale=1.0, cmult=0.0,
               cov_scale=1.0, value='solve', max_step=0.5, newton=0, exact_step=False, solve_cal=dict(box=1.5, mix_T=1.0, prior_off=[0., 0.]),
               val_batches=8, log_every=250, save_every=1000, w_bg=0.1, w_slope=10.0, slope_bins=[150, 400, 700, 1000, 1500],
               psf_crlb=None)
    cfg.update(json.loads(a.config.read_text()))
    if a.steps: cfg['steps'] = a.steps
    if a.out: cfg['out'] = str(a.out)
    from simcode.util.proctitle import set_title
    set_title('v1-solvetrain', 'm1809')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    cfg = effective_recipe(json.loads(Path(cfg['init_config']).read_text()), cfg)
    if cfg.get('sigma_scale'):
        from .sigma_scale import load
        cfg['sigma_scale'] = load(cfg['sigma_scale'])
    A, C, jf, mk = load_c(cfg['init'], cfg, dev)
    sc = dict(cfg['solve_cal']); sc.update(cmult=cfg['cmult'], cov_scale=cfg['cov_scale'], value=cfg['value'], max_step=cfg['max_step'], newton=cfg['newton'], exact_step=cfg['exact_step'])
    if any(sc['prior_off']): raise ValueError('prior_off != 0 not supported in the pilot')
    kw = dict(size=cfg['size'], halo=cfg['halo'], label_min=cfg['label_min'], photon_label=cfg['photon_label'], illum=True, pert_model=cfg['pert_model'])
    S = Sim6(cfg['live'], cfg['seed'], cfg['batch'], **kw)
    Sv = Sim6(cfg['live'], cfg['seed'] + 7, cfg['batch'], **kw)
    torch.manual_seed(cfg['seed'] + 99)
    V = [prepare(Sv, A, s_, cfg['p_joint'], cfg['pert_model'], cfg['pert_scale'], calibration=cfg.get('sigma_scale')) for s_ in Sv.scenes(cfg['val_batches'], seed=Sv.seed)]
    from simcode import psf as spsf
    psf = spsf.calib_psf(cfg.get('psf_crlb') or cfg['calib'], 41, device=dev, z_range=(0., 0.7))
    for v in V:
        v['crlb'] = sim_crlb(psf, v['lab'], v['ig'], v['patt'][v['det']['b'][v['ie']].long()])
    opt = torch.optim.AdamW([p for p in C.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    (out/'config.resolved.json').write_text(json.dumps(cfg, indent=1))
    log = open(out/'train.log', 'a')

    def emit(d):
        s = json.dumps(d); print(s, flush=True); log.write(s + '\n'); log.flush()

    def runC(v):
        return run_readout(C, jf, v, cfg)

    def validate(step):
        C.eval()
        acc = {k: [] for k in ('err', 'z', 'keep', 'nll', 's', 'N', 'crlb', 'err0', 'fe', 'fp', 'full', 'Ie', 'It', 'inll', 'ill', 'unc')}
        for v in V:
            with torch.no_grad():
                o = runC(v)
            v = finite_matches(v, o)
            if not len(v['ie']):
                continue
            I, L, r0, sp, Cj, pt, rt, b = solve_inputs(v, o)
            so, md = run_solve(I, L, r0, sp, Cj, pt, sc)
            _, pp = pos_loss(so, rt, cfg['err_cut'])
            inll, _ = PI.nll_full(v['Ni'], I, o['L'][v['ie']])
            il, _, _ = PT.illum_at(v['patt'][b], rt[:, 0], rt[:, 1])
            acc['err'].append(so['r'].detach() - rt); acc['z'].append(pp['z']); acc['keep'].append(pp['keep']); acc['nll'].append(pp['nll'])
            acc['s'].append(so['s_cal'].detach()); acc['N'].append(v['Ni'].sum(1)); acc['crlb'].append(v['crlb']); acc['err0'].append(r0 - rt)
            acc['fe'].append(I/I.sum(1, keepdim=True).clamp(min=1e-3)); acc['fp'].append(il/il.sum(1, keepdim=True))
            acc['full'].append((v['lab']['onf'][v['ig']] >= 5.9) & (I.sum(1) > 0.1*v['Ni'].sum(1))); acc['Ie'].append(I); acc['It'].append(v['Ni']); acc['inll'].append(inll)
            nd = ~md['dup']
            acc['ill'].append((so['ill'].float()*so['w'].detach()).sum(1)); acc['unc'].append((so['unconv'].float()*so['w'].detach()).sum(1))
        C.train()
        if not acc['err']:
            return dict(n=0, val_pos_nll=None, bins={})
        c = {k: torch.cat(v_).float().cpu() for k, v_ in acc.items()}
        keep = c['keep'].bool(); en = c['err'].norm(dim=1)
        res = dict(val_pos_nll=float(c['nll'][keep].mean()), excl_frac=float(1 - keep.float().mean()), wrong_period_frac=float((en > 1.0).float().mean()),
                   ill_w=float(c['ill'].mean()), unconv_w=float(c['unc'].mean()), n=int(len(keep)),
                   z_sd=[float(c['z'][keep, j].std()) for j in range(2)], z_q68=float(torch.quantile(c['z'][keep].abs().flatten(), 0.6827)) if keep.any() else None,
                   s_med_nm=float(c['s'][keep].mean(1).median()*PX_NM), int_nll=float(c['inll'].mean()))
        bins = {}
        N = c['N']; e = list(NBINS)
        for lo, hi in zip(e[:-1], e[1:]):
            k = (N >= lo) & (N < hi); kk = k & keep
            if kk.sum() < 30: continue
            rm = float(c['err'][kk].pow(2).mean().sqrt()*PX_NM/math.sqrt(1)); cr = float(c['crlb'][kk].pow(2).mean().sqrt()*PX_NM)
            rm0 = float(c['err0'][kk].pow(2).mean().sqrt()*PX_NM)
            fk = k & c['full'].bool()
            sl = slope(c['fe'][fk].flatten(), c['fp'][fk].flatten()) if fk.sum() > 30 else float('nan')
            bins[f'{lo:g}-{hi:g}'] = dict(n=int(k.sum()), excl=float(1 - (kk.sum()/k.sum())), rmse_nm=rm, crlb_nm=cr, rmse_over_crlb=rm/cr,
                                          prior_rmse_nm=rm0, z_sd=float(c['z'][kk].std()), mod_slope_true=sl,
                                          int_bias=float(c['Ie'][k].sum(1).mean()/c['It'][k].sum(1).mean() - 1))
        res['bins'] = bins
        fk = c['full'].bool()
        res['mod_slope_true_all'] = slope(c['fe'][fk].flatten(), c['fp'][fk].flatten())
        res['rmse_nm'] = float(c['err'][keep].pow(2).mean().sqrt()*PX_NM); res['crlb_nm'] = float(c['crlb'][keep].pow(2).mean().sqrt()*PX_NM)
        return res

    C.train()
    emit(dict(step=0, config=cfg, **validate(0)))
    if a.val_only: return
    hist = []
    skipped = dict(empty=0, loss=0, gradient=0)

    def update(v):
        if not len(v['ie']):
            return 'empty'
        o = runC(v)
        v = finite_matches(v, o)
        if not len(v['ie']):
            return 'empty'
        I, L, r0, sp, Cj, pt, rt, b = solve_inputs(v, o)
        so, md = run_solve(I, L, r0, sp, Cj, pt, sc)
        lp, pp = pos_loss(so, rt, cfg['err_cut'])
        if not pp['keep'].any() and not cfg['w_int']:
            return 'empty'
        loss = lp
        li = torch.zeros((), device=dev)
        if cfg['w_int'] > 0:
            oo = dict(I=o['I'][v['ie']], L=o['L'][v['ie']], bgmap=o['bgmap'])
            li, _ = JL.jsolve_loss(oo, v['Ni'], v['bg_true'], cfg['w_bg'], 0., cfg['w_slope'], cfg['slope_bins'])
            loss = loss + cfg['w_int']*li
        if not torch.isfinite(loss):
            return 'loss'
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(C.parameters(), cfg['grad_clip'])
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            return 'gradient'
        opt.step()
        hist.append([float(lp.detach()), float(li.detach()), float(gn), float(1 - pp['keep'].float().mean()),
                     float((so['ill'].float()*so['w'].detach()).sum(1).mean()), float((so['unconv'].float()*so['w'].detach()).sum(1).mean()),
                     float(pp['z'][pp['keep']].std()), len(v['ie'])])
        return None

    t0 = time.time()
    interval_start = 0
    for step, s_ in enumerate(S.scenes(cfg['steps'], seed=cfg['seed']), 0):
        lr = cfg['lr']*min(1., (step + 1)/max(cfg['warmup'], 1))
        for gr in opt.param_groups: gr['lr'] = lr
        v = prepare(S, A, s_, cfg['p_joint'], cfg['pert_model'], cfg['pert_scale'], calibration=cfg.get('sigma_scale'))
        reason = update(v)
        if reason:
            skipped[reason] += 1
        if (step + 1) % cfg['log_every'] == 0 or step + 1 == cfg['steps']:
            hm = np.mean(hist, 0) if hist else [None] * 8
            gmax = max((row[2] for row in hist), default=None)
            emit(dict(step=step + 1, train_pos_nll=hm[0], train_int_loss=hm[1], grad_norm=hm[2], grad_norm_max=gmax, train_excl_frac=hm[3], train_ill_w=hm[4],
                      train_unconv_w=hm[5], train_z_sd=hm[6], matched_per_step=hm[7], skipped=sum(skipped.values()), skipped_loss=skipped['loss'],
                      empty_batches=skipped['empty'], lr=lr, s_per_step=(time.time() - t0)/(step + 1 - interval_start),
                      mem_gb=torch.cuda.max_memory_allocated()/1e9, **validate(step + 1)))
            hist, t0, interval_start = [], time.time(), step + 1
        if (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(dict(net=C.state_dict(), opt=opt.state_dict(), step=step + 1), out/'last.ckpt')
    torch.save(C.state_dict(), out/'jsolve.pt')
    meta = export_metadata(cfg, mk)
    (out/'jsolve.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
