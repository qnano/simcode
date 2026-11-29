"""Trainer of JointLearnedNet ('jsolve', model C, simcode.v1net.joint_learned) on the frozen V1Net base A, live 6-frame SIM scenes.

python -m simcode.v1net.train_jlearn --config RUN/run.json [--steps N --out DIR]

Per step: a batch of live scenes (the base recipe: live args.json, size, label_min, photon_label), A (eval mode, no gradients; a bg_frames = 6 base also gives
the per-frame background start, joint_learned.a_bg_frames) -> its
detections (pipeline default rule 'merge'); the joint set = merged p >= p_joint; ALL of them enter the joint solve of their window.
Loss targets: the joint-set detections matched to labels (tb.match's Hungarian rule, 1 px / 0.5 um) get the NLL of their true per-frame
N_i ('detected' photons); unmatched detections (false positives, split duplicates, emitters below the label cut) are emitters of the
solve (they take flux) without a target. Background term: the learned per-frame bg map vs the scene's true per-frame bg map (all pixels).
Validation: val_batches fixed held-out batches (seed + 7), joint set and matched set as in training (p_joint); int_crlb/ panel by TRUE
N_i (tb.int_crlb), bias / RMSE vs CRLB by ESTIMATED N_i (jsolve/), z-scores, fraction slope, NLL; the step-0 validation is the
zero-initialised model = the Poisson-weighted soft-NN joint solve with the Fisher covariance (+ 3 % common-mode term).

Config keys: live, seed, batch, size, halo, label_min, photon_label, calib, base, model {JointLearnedNet kwargs}, steps, lr, weight_decay,
warmup, decay_every, decay_gamma, grad_clip, w_bg, w_frac, w_slope, slope_bins, w_solve (default 0: the NLL anchor of I_solve, jsolve_loss), p_joint, val_batches, log_every, save_every, out, resume, psf_template
('mean' | 'per_angle').
Outputs: out/jsolve.pt (state dict), out/jsolve.json (model kwargs, base, calib, psf_template, p_joint), last.ckpt, train.log, tb/.
Data-parallel training (optional, off by default): torchrun --standalone --nproc_per_node 2 -m simcode.v1net.train_jlearn --config RUN/run.json
(simcode.v1net.ddp: per-rank scenes, ddp_batch, the jsolve_loss of the global batch (means over the matched emitters
and the bg pixels of all ranks), gradients summed over the ranks, rank 0 calibration (broadcast) / validation / I/O).
Scene prefetch (optional, off by default): prefetch_workers N (simcode.v1net.prefetch: scene simulation + prepare, i.e. labels, the
frozen A's maps / detections / background start, matching, in N worker processes ahead of the trainer, each with its own copy of A;
the same per-step stream bit for bit; under torchrun per rank), prefetch_threads (per worker, default 2), prefetch_depth (default 2).
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .sim6 import Sim6
from .train import lr_at, run_tag, torch_backend
from .tb import TB
from .infer import load_base
from . import patch_int as PI
from . import joint_learned as JL
from . import ddp
from . import prefetch

EST_BINS = ((30, 100), (100, 300), (300, 1000))


def calibrate_inputs(C, A, S):
    """input standardisation of the joint intensity solve C (head / feature statistics of the frozen A) on a calibration batch disjoint
    from training and validation (seed + 19)"""
    scene, = S.scenes(1, seed=S.seed + 19)
    frames = scene['frames'][:, S.mid*6:(S.mid + 1)*6].float()
    out, head, feat = PI.a_maps(A, frames)
    C.set_input_stats(head, feat)


def fraction_slope(e, t):
    """OLS slope of the estimated per-frame fractions N_i / sum_i N_i on the true ones (v1net_m*/scripts/compare_bias.py); emitters whose
    estimated window sum is <= 0.1 x the true one are left out (the read-out can be ~0 / negative there: the fractions are undefined)."""
    k = e.sum(1) > 0.1*t.sum(1); e, t = e[k], t[k]
    fe = e/np.maximum(e.sum(1, keepdims=True), 1e-9); ft = t/np.maximum(t.sum(1, keepdims=True), 1e-9)
    return float(np.polyfit(ft.ravel(), fe.ravel(), 1)[0]) if len(e) > 10 else float('nan')


def prepare(S, A, sc, p_joint, calibration=None):
    """scene -> dict: frames, A's head / feat / bg map, det (joint set), ie (matched index into det), tgt Ni, ig, labels, rn2, bg_true, angle."""
    lab = S.labels(sc)
    sl = slice(S.mid*6, (S.mid + 1)*6)
    frames = sc['frames'][:, sl].float()
    out, head, feat = PI.a_maps(A, frames)
    r = PI.calibrated_rows(out, A, p_joint, calibration)
    det = JL.det_dict(r)
    ie, ig = PI.match_rows(r, lab)
    dev = frames.device
    ang = (sc['steps'][:, sl].long()//3)[det['b'].long()]
    bg_t0 = JL.a_bg_frames(A, out)                    # A's per-frame bg maps (bg_frames 6 base) or None
    return dict(frames=frames, head=head, feat=feat, bgA=out[:, 0, 4], det=det, ie=torch.as_tensor(ie, device=dev, dtype=torch.long),
                ig=ig, Ni=lab['Ni'][torch.as_tensor(ig, device=dev, dtype=torch.long)].float(), lab=lab,
                rn2=(sc['rn'][:, 0].float()**2) if sc.get('rn') is not None else torch.tensor(0., device=dev),
                bg_true=sc['bg'][:, sl].float(), angle=ang, bg_t0=bg_t0, n_det=len(r['p']), n_gt=len(lab['x']))


def make_sim(cfg, seed, batch):
    """the scene source of the config (training: the rank's seed and batch; validation: seed + 7, the config batch)"""
    return Sim6(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'], label_min=cfg['label_min'], photon_label=cfg['photon_label'])


def prefetch_source(cfg, seed, batch, steps):
    """(prefetch worker) the prepared training batches of the absolute steps, as the in-process loop (own frozen A)"""
    from .sigma_scale import load as load_scale
    A, _ = load_base(cfg['base'], 'cuda')
    calibration = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    S = make_sim(cfg, seed, batch)
    for sc in prefetch.step_scenes(S, steps):
        yield prepare(S, A, sc, cfg['p_joint'], calibration)


def compute_train_loss(o, v, cfg, C, red=None):
    """Assemble matched-emitter + per-pixel outputs for JL.jsolve_loss, forwarding ve_ratio and w_ve."""
    ie = v['ie']
    oo = dict(I=o['I'][ie], L=o['L'][ie], bgmap=o['bgmap'], I_solve=o['I_solve'][ie], var_solve=o['var_solve'][ie])
    if 've_ratio' in o:
        oo['ve_ratio'] = o['ve_ratio']
    return JL.jsolve_loss(oo, v['Ni'], v['bg_true'], cfg['w_bg'] if C.learn_bg else 0., cfg['w_frac'], cfg['w_slope'],
                          cfg['slope_bins'], w_solve=cfg['w_solve'], w_ve=cfg.get('w_ve', 0.),
                          **({'red': red} if red else {}))


def est_binned(d, e, cr):
    """bias / CRLB and RMSE / CRLB per bin of the ESTIMATED N_i (EST_BINS)."""
    res = {}
    for lo, hi in EST_BINS:
        k = (e >= lo) & (e < hi)
        if k.sum() < 20: continue
        crm = np.sqrt(np.mean(cr[k]**2))
        res[f'est{lo}-{hi}_bias_over_crlb'] = float(np.mean(d[k])/crm); res[f'est{lo}-{hi}_ratio'] = float(np.sqrt(np.mean(d[k]**2))/crm)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    cfg = dict(seed=20261127, batch=32, size=64, halo=0, label_min=None, photon_label='detected', model={}, steps=30000, lr=5e-4,
               weight_decay=1e-4, warmup=500, decay_every=8000, decay_gamma=0.5, grad_clip=1.0, w_bg=0.1, w_frac=0., w_slope=0., slope_bins=None, w_solve=0., w_ve=0., p_joint=0.5,
               val_batches=16, log_every=500, save_every=5000, resume=True, psf_template='mean', prefetch_workers=0)
    cfg.update(json.loads(a.config.read_text()))
    if a.steps: cfg['steps'] = a.steps
    if a.out: cfg['out'] = str(a.out)
    ctx = ddp.Context().init()
    from simcode.util.proctitle import set_title
    if ctx.main:
        set_title('v1-jsolve', run_tag(cfg['out']))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    A, MA = load_base(cfg['base'], dev)
    mk = dict(input_scale=MA['model'].get('input_scale', 0.01), input_offset=MA['model'].get('input_offset', 3.), n_feat=A.unet_combiner.outc.out_channels, **cfg['model'])
    with torch.random.fork_rng():
        torch.manual_seed(cfg['seed'] + 1)
        C = JL.JointLearnedNet(**mk).to(dev)
    if C.position_cov and A.cov != 'full_xyz':
        raise ValueError('position_cov requires a frozen A trained with full_xyz')
    jf = C.make_fitter(cfg['calib'], S=C.S, bg_poly=C.K, n_irls0=C.n_irls0, psf_template=cfg['psf_template'], device=dev)
    per_angle = cfg['psf_template'] == 'per_angle'
    S = make_sim(cfg, ctx.seed(cfg['seed']), ctx.batch(cfg))
    from .sigma_scale import load as load_scale
    calibration = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    if ctx.main:
        Sv = make_sim(cfg, cfg['seed'] + 7, cfg['batch'])
        V = [prepare(Sv, A, sc, cfg['p_joint'], calibration) for sc in Sv.scenes(cfg['val_batches'], seed=Sv.seed)]
        tb = TB(out, 0, n_base=5, n_int=6, calib=cfg['calib'], labs=[v['lab'] for v in V])
    opt = torch.optim.AdamW([p for p in C.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    start, ck = 0, out/'last.ckpt'
    if cfg['resume'] and ck.exists():
        s = torch.load(ck, map_location=dev)
        C.load_state_dict(s['net']); opt.load_state_dict(s['opt']); start = s['step']
        if ctx.main: print('resumed at step', start, flush=True)
    if not bool(C.stats_set):
        calibrate_inputs(C, A, S)     # (DDP: rank 0's statistics are broadcast below)
    if ctx.on:
        ddp.broadcast_module(C)
    red = ddp.Reducer() if ctx.on else None
    if ctx.main:
        (out/'config.resolved.json').write_text(json.dumps(dict(cfg, torch_backend=torch_backend(), **({'ddp': ctx.info(cfg)} if ctx.on else {})), indent=1))
    meta = dict(model=mk, base=cfg['base'], calib=cfg['calib'], psf_template=cfg['psf_template'], p_joint=cfg['p_joint'],
                photon_label=cfg['photon_label'], units='I_t photoelectrons per frame (detected photons), bg_t per frame per pixel')
    if C.position_cov:
        meta['sigma_scale'] = calibration
    log = open(out/'train.log', 'a') if ctx.main else None

    def emit(d):
        s = json.dumps(d); print(s, flush=True); log.write(s + '\n'); log.flush()

    def run(v):
        return C(v['frames'], v['head'], v['feat'], v['bgA'], v['det'], jf, v['rn2'], v['angle'] if per_angle else None, bg_t0=v['bg_t0'])

    def validate(step):
        C.eval()
        D, Z, Tt, E, CR, NL, SCL, D0, RSOL, VE = [], [], [], [], [], [], [], [], [], []
        mahalanobis = []
        nm = ng = 0
        with torch.no_grad():
            for bi, v in enumerate(V):
                o = run(v)
                ie = v['ie']
                nll, white = PI.nll_full(v['Ni'], o['I'][ie], o['L'][ie])
                if C.position_cov:
                    mahalanobis.append(white.square().sum(1).cpu().numpy())
                e, t = o['I'][ie].cpu().numpy(), v['Ni'].cpu().numpy()
                D.append(e - t); Z.append((e - t)/o['sig'][ie].cpu().numpy()); Tt.append(t); E.append(e); NL.append(nll.cpu().numpy())
                D0.append(o['I0'][ie].cpu().numpy() - t); SCL.append(o['scale'][ie].cpu().numpy())
                RSOL.append(o['I_solve'][ie].sum(1).cpu().numpy()/np.maximum(t.sum(1), 1e-9))
                if 've_ratio' in o:
                    VE.append(o['ve_ratio'].detach().float().cpu().numpy().ravel())
                CR.append(tb.cr_ni[bi][v['ig']])
                nm += len(t); ng += v['n_gt']
        C.train()
        c = np.concatenate
        d, z, t, e, cr = c(D), c(Z), c(Tt), c(E), c(CR)
        res = tb.int_crlb(step, d, z, t, cr)
        if C.position_cov and len(z):
            from scipy.special import chdtr, ndtr
            tb.w.add_histogram('jsolve/intensity_pit', ndtr(z).ravel(), step)
            tb.w.add_histogram('jsolve/intensity_joint_pit', chdtr(C.T, c(mahalanobis)), step)
        res.update(est_binned(d.ravel(), e.ravel(), cr.ravel()))
        d0 = c(D0)
        for lo, hi in ((100, 300), (300, 1000)):
            k = (t >= lo) & (t < hi)
            if k.sum() > 20:
                crm = np.sqrt(np.mean(cr[k]**2))
                res[f'pass0_true{lo}-{hi}_bias_over_crlb'] = float(np.mean(d0[k])/crm); res[f'pass0_true{lo}-{hi}_ratio'] = float(np.sqrt(np.mean(d0[k]**2))/crm)
        for k_, v_ in res.items():
            if k_.startswith(('est', 'pass0')): tb.w.add_scalar('jsolve/' + k_, v_, step)
        fs = fraction_slope(e, t)
        big = t.sum(1) >= 1000
        fs1k = fraction_slope(e[big], t[big]) if big.sum() > 20 else float('nan')
        sc_ = c(SCL)
        for k_, v_ in (('nll', float(np.mean(c(NL)))), ('fraction_slope', fs), ('fraction_slope_N1000', fs1k),
                       ('rmse_Ni_photons', float(np.sqrt(np.mean(d**2)))), ('zscore_Ni', float(np.std(z))), ('scale_mean', float(sc_.mean())),
                       ('neg_frac', float((e < 0).mean()))):
            tb.w.add_scalar('validation/' + k_, v_, step)
        tb.w.flush()
        ve_info = {}
        if VE:
            ve_ = c(VE)
            ve_info = dict(ve_mean=float(ve_.mean()), ve_p95=float(np.quantile(ve_, 0.95)), ve_at_bound=float((ve_ > 19.0).mean()))
        return dict(val_nll=float(np.mean(c(NL))), fraction_slope=fs, fraction_slope_N1000=fs1k, matched=nm, recall=nm/max(ng, 1),
                    zstd=float(np.std(z)), scale_mean=float(sc_.mean()), scale_q=np.quantile(sc_, [.05, .5, .95]).tolist(),
                    neg_frac=float((e < 0).mean()), low_scale_share=float((sc_ < 0.6).mean()),
                    solve_collapse_share=float((c(RSOL) < 0.3).mean()), **ve_info, int_crlb=res)

    C.train()
    nparam = sum(p.numel() for p in C.parameters())
    # training batches: in process (default) or from the prefetch workers (started here: they simulate while rank 0 validates)
    stream = prefetch.Stream(cfg, functools.partial(prefetch_source, cfg, ctx.seed(cfg['seed']), ctx.batch(cfg)), start, cfg['steps'],
                             ((step, prepare(S, A, sc, cfg['p_joint'], calibration)) for step, sc in
                              enumerate(S.training_scenes(cfg['steps'] - start, start), start)))
    if ctx.main:
        emit(dict(step=start, params=nparam, config=cfg, **validate(start)))
    t0, runl, run_ve, nem, nall = time.time(), [], [], [], []
    for step, v in stream:
        for gr in opt.param_groups: gr['lr'] = lr_at(step, cfg)
        n_em, n_min = ctx.counts(len(v['ie']))          # DDP: the global matched count (and the smallest rank's)
        if n_em < 2 or n_min < 1:
            continue
        o = run(v)
        # no background loss without a learned background (model.learn_bg false): the map has no free parameters
        loss, parts = compute_train_loss(o, v, cfg, C, red=red)
        if not torch.isfinite(loss):
            raise ValueError(f'non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ctx.on:
            ddp.allreduce_grads(C.parameters())       # the global-batch gradient (sum of the ranks' shares)
        gn = torch.nn.utils.clip_grad_norm_(C.parameters(), cfg['grad_clip'])
        opt.step()
        runl.append(float(loss.detach())); nem.append(n_em); nall.append(ctx.counts(v['n_det'])[0] if ctx.on else v['n_det'])
        if 've' in parts:
            run_ve.append(parts['ve'])
        if not ctx.main:
            continue
        if (step + 1) % 100 == 0:
            tb.train(step + 1, float(np.mean(runl[-100:])), opt.param_groups[0]['lr'])
        if (step + 1) % cfg['log_every'] == 0:
            ve_tr = dict(ve=float(np.mean(run_ve))) if run_ve else {}
            emit(dict(step=step + 1, train_loss=float(np.mean(runl)), **ve_tr, lr=opt.param_groups[0]['lr'], matched_per_step=float(np.mean(nem)),
                      det_per_step=float(np.mean(nall)), grad_norm=float(gn), s_per_step=(time.time() - t0)/len(runl),
                      mem_gb=torch.cuda.max_memory_allocated()/1e9, **stream.log(len(runl)), **validate(step + 1)))
            runl, run_ve, nem, nall, t0 = [], [], [], [], time.time()
        if (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(dict(net=C.state_dict(), opt=opt.state_dict(), step=step + 1), ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
    stream.close()
    if ctx.main:
        torch.save(C.state_dict(), out/'jsolve.pt')
        (out/'jsolve.json').write_text(json.dumps(dict(meta, steps=cfg['steps']), indent=1))
    ctx.close()


def load_jsolve(weights, dev='cuda', bf16=None):
    """jsolve.pt (+ jsolve.json next to it) -> (A in eval mode, C in eval mode, pass-0 fitter jf, meta)."""
    M = json.loads((Path(weights).parent/'jsolve.json').read_text())
    A, _ = load_base(M['base'], dev)
    mk = dict(M['model'])
    if bf16 is not None: mk['bf16'] = bf16
    C = JL.JointLearnedNet(**mk).to(dev)
    C.load_state_dict(torch.load(weights, map_location=dev)); C.eval()
    jf = C.make_fitter(M['calib'], S=C.S, bg_poly=C.K, n_irls0=C.n_irls0, psf_template=M.get('psf_template', 'mean'), device=dev)
    return A, C, jf, M


if __name__ == '__main__':
    main()
