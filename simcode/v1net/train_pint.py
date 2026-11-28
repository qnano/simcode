"""Trainer of PatchIntNet ('pint', network B, simcode.v1net.patch_int) on the frozen V1Net base A, live 6-frame SIM scenes (simcode.v1net.sim6).

python -m simcode.v1net.train_pint --config RUN/run.json [--steps N --out DIR]

Per step: a batch of live scenes (the base recipe: live args.json, size, label_min, photon_label), A (eval mode, no gradients) -> its
detections (pipeline default rule 'merge', merged p >= p_min_train) -> Hungarian match to the labels (tb.match's rule); B is trained on
the MATCHED detections only (unmatched detections, i.e. false positives, are skipped: no per-frame target), targets N_i (label photons,
'detected' units) and the per-frame bg at the emitter pixel. Validation: val_batches fixed held-out batches (seed + 7), matched at p >= 0.5
(as tb.TB / the bias check); the int_crlb/ panel of stage 2 (RMSE / CRLB, bias / CRLB, z-scores per N_i bin) + fraction slope, NLL.

Config keys: live, seed, batch, size, halo, label_min, photon_label, calib (PSF for the template and the CRLB), base (A's v1net.pt; its
v1net.json next to it gives the model kwargs), model {PatchIntNet kwargs}, steps, lr, weight_decay, warmup, decay_every, decay_gamma,
grad_clip, w_bg, p_min_train, val_batches, log_every, save_every, out, resume,
psf_template ('mean' default: one template, the mean over the pattern angles | 'per_angle': one per frame, the PSF of the frame's
pattern angle = scene['steps'] // 3; patch_int.PSFTemplate).
B v2 (2026-11-26, off by default): model {"joint": true[, "pos_refine": true]} trains with the joint (x, y, I_1..I_6) NLL around A's
position (patch_int module doc; targets: the matched labels' x, y); validation adds the marginal NLL (comparable with a plain B), the
joint NLL and the prior z-scores. Pass 2: model {"illum": true} trains on the illumination scenes of the v1 pass-2 path (Sim6 illum=True:
generic patterns, the true pattern perturbed with pert_model, default 'real') with the illumination as B's extra input; init = the
pass-1 pint.pt (PatchIntNet.load_pass1: cin_il zero, so step 0 = the pass-1 net).
Per-frame background (2026-11-26): model bg_frames defaults to A's bg_frames, so a B on a bg_frames = 6 base (base_v5 family) reads A's
six per-frame bg maps (patch channels + the background start, patch_int module doc); a window-bg base gives the unchanged path.
Validation logs the per-frame bg error of B (bg_t) and of its start (bg0_t) against the true per-frame bg at the emitter pixel.
Modulation-slope term (2026-11-26, off by default): w_slope, slope_bins, slope_min as the joint intensity solve (joint_learned.slope_term).
Neighbour locations (model {"nb_map": true}, off by default): the neighbour list = A's rows at p >= nb_pmin (default 0.2 = the pipeline's
V1_CAND_PMIN, its candidate list), splatted into 3 channels, each detection's own entry excluded (patch_int.nb_inputs).
Shared per-frame features (model {"shared_proj": k}, off by default; with n_proj, the combiner projection width): patch_int module doc.
Fixed per-frame background (model {"learn_bg": false}, default true): bg_t = B's background start, no learned correction; the bg
loss term is left out (w_bg -> 0; the bg errors are still logged).
Full-covariance base (A cov='full_xyz', 2026-11-26): a joint B defaults to model prior_cov = true, the joint NLL around A's correlated
xy prior (the Cholesky of the xy block of A's raw position covariance; patch_int module doc); prior_cov false keeps the per-axis prior.
Outputs: out/pint.pt (state dict), out/pint.json (model kwargs, base, calib), last.ckpt, train.log, tb/.
Data-parallel training (optional, off by default): torchrun --standalone --nproc_per_node 2 -m simcode.v1net.train_pint --config RUN/run.json
(simcode.v1net.ddp: per-rank scenes seed + rank x 1000003, ddp_batch 'split' (batch / world size, default) | 'per_rank', every rank
its own frozen A; the loss = pint_loss of the global batch (means over the matched emitters of all ranks, ddp.Reducer), gradients
summed over the ranks; rank 0 calibrates the input statistics (broadcast), validates, logs and saves).
Scene prefetch (optional, off by default): prefetch_workers N (simcode.v1net.prefetch: scene simulation + prepare, i.e. labels, the
frozen A's maps and detections, matching, in N worker processes ahead of the trainer, each with its own copy of A; the same per-step
stream bit for bit; under torchrun per rank), prefetch_threads (per worker, default 2), prefetch_depth (default 2).
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import V1Net
from .sim6 import Sim6
from .train import lr_at, run_tag, torch_backend
from .tb import TB
from . import patch_int as PI
from . import ddp
from . import prefetch


def load_base(path, dev='cuda'):
    M = json.loads((Path(path).parent/'v1net.json').read_text())
    A = V1Net(**M['model']).to(dev)
    A.load_state_dict(torch.load(path, map_location=dev)); A.eval()
    for p in A.parameters():
        p.requires_grad_(False)
    return A, M


def model_kwargs(model, A, MA):
    """PatchIntNet kwargs of a config's model dict on the base A (MA = its v1net.json): A's input normalisation, bg_frames = A's,
    prior_cov for a joint B on a full-covariance A, n_shared = A's shared per-frame channels (explicit keys win)."""
    mk = dict(input_scale=MA['model'].get('input_scale', 0.01), input_offset=MA['model'].get('input_offset', 3.), **model)
    mk.setdefault('bg_frames', A.bg_frames)            # a bg_frames = 6 base: B reads A's per-frame bg maps (module doc)
    if mk.get('joint') and getattr(A, 'cov', None) == 'full_xyz':
        mk.setdefault('prior_cov', True)               # a full-covariance base: A's correlated xy prior (module doc)
    if mk.get('shared_proj'):
        mk.setdefault('n_shared', list(MA['model'].get('unet_shared_features', [48]))[0])      # A's shared per-frame channels
    return mk


def calibrate_inputs(readout, base, sim):
    """Standardize frozen features on a calibration batch disjoint from training and validation."""
    scene, = sim.scenes(1, seed=sim.seed + 19)
    frames = scene['frames'][:, sim.mid*6:(sim.mid + 1)*6].float()
    out, head, feat, sh = PI.a_maps(base, frames, shared=True)
    if not hasattr(readout, 'nbg'):         # the joint intensity solve (JointLearnedNet): head / feature statistics only
        readout.set_input_stats(head, feat)
        return
    readout.set_input_stats(head, feat, PI.a_bg_frames(base, out) if readout.nbg else None, sh if readout.nsh else None)


def prepare(S, A, sc, p_min, illum=False, nb_pmin=None, shared=False):
    """scene -> (frames, A's head / feature maps, matched rows of A's detections, matched labels Ni [n, 6], bgi [n, 6], z, ...)."""
    lab = S.labels(sc)
    frames = sc['frames'][:, S.mid*6:(S.mid + 1)*6].float()
    if shared:      # A's shared per-frame features (shared_proj nets) in sel['sh']
        out, head, feat, sh = PI.a_maps(A, frames, shared=True)
    else:
        (out, head, feat), sh = PI.a_maps(A, frames), None
    r = PI.a_rows(out, p_min, model=A)
    ie, ig = PI.match_rows(r, lab)
    ie = torch.as_tensor(ie, device=frames.device, dtype=torch.long); ig = torch.as_tensor(ig, device=frames.device, dtype=torch.long)
    sel = {k: r[k][ie] for k in ('b', 'x', 'y', 'z', 'bg', 'N', 'p', 'sx', 'sy')}
    if r.get('cov_xyz') is not None:        # a full-covariance base: A's raw 3 x 3 position covariance (prior_cov nets)
        sel['cov_xyz'] = r['cov_xyz'][ie]
    sel['illum'] = S.illumination(sc) if illum else None
    sel['sh'] = sh
    sel['bgt'] = PI.a_bg_frames(A, out)                                              # A's per-frame bg maps (bg_frames 6 base) or None
    if nb_pmin is not None:      # neighbour list (nb_map nets): A's rows at the pipeline's candidate p, each selected row's own entry
        rn = PI.a_rows(out, nb_pmin, model=A)
        sel['nb'] = {k: rn[k] for k in ('b', 'x', 'y', 'z', 'p', 'N')}
        sel['nb_self'] = PI.match_self(sel, sel['nb'])
    sel['angle'] = (sc['steps'][:, S.mid*6:(S.mid + 1)*6].long()//3)[sel['b']]       # pattern angle of every frame ('per_angle' templates)
    tgt = dict(Ni=lab['Ni'][ig].float(), bgi=lab['bgi'][ig].float(), ig=ig.cpu().numpy(), n_det=len(r['p']), n_gt=len(lab['x']),
               txy=torch.stack([lab['x'][ig], lab['y'][ig]], 1).float())
    return frames, head, feat, sel, tgt, lab


def run_B(B, frames, head, feat, sel, tmpl):
    """B on the selected detections (joint nets: A's raw sx, sy and p as inputs; pass-2 nets: the illumination; bg_frames > 1 nets:
    A's per-frame bg maps). The output also carries bg0 = B's per-frame background start (bg_start, not part of forward)."""
    jk = dict(sxy=torch.stack([sel['sx'], sel['sy']], 1), p=sel['p']) if B.joint else {}
    if B.prior_cov:
        jk['lxy'] = PI.raw_lxy(sel)
    if B.nnb:
        if 'nb' not in sel:
            raise ValueError('run_B: a nb_map net needs prepare(..., nb_pmin=...)')
        nbm, own = PI.nb_inputs(sel['nb'], sel, frames.shape[0], *frames.shape[-2:], self_idx=sel['nb_self'])
        jk['nb_own'] = own
    else:
        nbm = None
    if B.nsh and sel.get('sh') is None:
        raise ValueError('run_B: a shared_proj net needs prepare(..., shared=True)')
    d = B.gather(B.maps(frames, head, feat, sel.get('bgt') if B.nbg else None, nbm, sel.get('sh') if B.nsh else None), sel['b'], sel['x'], sel['y'], sel['z'], sel['bg'], tmpl,
                 illum=sel.get('illum'), angle=sel['angle'], **jk)
    o = B(d)
    o['bg0'] = B.bg_start(d)
    return o


def pos_of(sel, tgt):
    return tgt['txy'], torch.stack([sel['x'], sel['y']], 1).float()


def fraction_slope(e, t):
    """OLS slope of the estimated per-frame fractions N_i / sum_i N_i on the true ones (v1net_m*/scripts/compare_bias.py); emitters whose
    estimated window sum is <= 0.1 x the true one are left out (B's read-out can be ~0 / negative there: the fractions are undefined)."""
    k = e.sum(1) > 0.1*t.sum(1); e, t = e[k], t[k]
    fe = e/np.maximum(e.sum(1, keepdims=True), 1e-9); ft = t/np.maximum(t.sum(1, keepdims=True), 1e-9)
    return float(np.polyfit(ft.ravel(), fe.ravel(), 1)[0]) if len(e) > 10 else float('nan')


def make_sim(cfg, seed, batch):
    """the scene source of the config (training: the rank's seed and batch; validation: seed + 7, the config batch)"""
    sk = dict(illum=True, pert_model=cfg['pert_model']) if cfg['model'].get('illum', False) else {}
    return Sim6(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'], label_min=cfg['label_min'], photon_label=cfg['photon_label'], **sk)


def prefetch_source(cfg, seed, batch, nbp, shared, steps):
    """(prefetch worker) the prepared training batches of the absolute steps, as the in-process loop (own frozen A)"""
    A, _ = load_base(cfg['base'], 'cuda')
    S = make_sim(cfg, seed, batch)
    for sc in prefetch.step_scenes(S, steps):
        yield prepare(S, A, sc, cfg['p_min_train'], bool(cfg['model'].get('illum', False)), nbp, shared)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    cfg = dict(seed=20261125, batch=32, size=64, halo=0, label_min=None, photon_label='detected', model={}, steps=30000, lr=5e-4,
               weight_decay=1e-4, warmup=500, decay_every=8000, decay_gamma=0.5, grad_clip=1.0, w_bg=0.1, p_min_train=0.3, val_batches=16,
               log_every=500, save_every=5000, resume=True, tb_crlb_every=500,
               psf_template='mean', init=None, pert_model='real', w_slope=0., slope_bins=None, slope_min=20, nb_pmin=0.2, prefetch_workers=0)
    cfg.update(json.loads(a.config.read_text()))
    if a.steps: cfg['steps'] = a.steps
    if a.out: cfg['out'] = str(a.out)
    ctx = ddp.Context().init()
    from simcode.util.proctitle import set_title
    p2 = bool(cfg['model'].get('illum', False))
    if ctx.main:
        set_title('v1-pint2' if cfg['model'].get('joint') else 'v1-pint', run_tag(cfg['out']))
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    A, MA = load_base(cfg['base'], dev)
    mk = model_kwargs(cfg['model'], A, MA)
    with torch.random.fork_rng():
        torch.manual_seed(cfg['seed'] + 1)
        B = PI.PatchIntNet(**mk).to(dev)
    if cfg['init'] and not (cfg['resume'] and (out/'last.ckpt').exists()):
        sd = torch.load(cfg['init'], map_location=dev)
        print('init', cfg['init'], B.load_pass1(sd) if p2 else B.load_state_dict(sd), flush=True)
    tmpl = PI.PSFTemplate(cfg['calib'], B.P, mode=cfg['psf_template'])
    w_bg = cfg['w_bg'] if B.learn_bg else 0.          # learn_bg false: no bg loss term (bg_t = the start, nothing to learn)
    S = make_sim(cfg, ctx.seed(cfg['seed']), ctx.batch(cfg))
    nbp = cfg['nb_pmin'] if B.nnb else None
    if ctx.main:
        Sv = make_sim(cfg, cfg['seed'] + 7, cfg['batch'])
        # validation: fixed batches, A's maps / matched detections at p >= 0.5 precomputed (A frozen)
        V = [prepare(Sv, A, sc, 0.5, p2, nbp, bool(B.nsh)) for sc in Sv.scenes(cfg['val_batches'], seed=Sv.seed)]
        tb = TB(out, 0, n_base=5, n_int=6, calib=cfg['calib'], labs=[v[5] for v in V])
    opt = torch.optim.AdamW([p for p in B.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    start, ck = 0, out/'last.ckpt'
    if cfg['resume'] and ck.exists():
        s = torch.load(ck, map_location=dev)
        B.load_state_dict(s['net']); opt.load_state_dict(s['opt']); start = s['step']
        if ctx.main: print('resumed at step', start, flush=True)
    if not bool(B.stats_set):         # (an init state dict carries its stats)
        calibrate_inputs(B, A, S)     # (DDP: rank 0's statistics are broadcast below)
    if ctx.on:
        ddp.broadcast_module(B)
    red = ddp.Reducer() if ctx.on else None
    if ctx.main:
        (out/'config.resolved.json').write_text(json.dumps(dict(cfg, torch_backend=torch_backend(), **({'ddp': ctx.info(cfg)} if ctx.on else {})), indent=1))
    meta = dict(model=mk, nb_pmin=cfg['nb_pmin'] if B.nnb else None, base=cfg['base'], calib=cfg['calib'], init=cfg['init'], pert_model=cfg['pert_model'] if p2 else None, psf_template=cfg['psf_template'], patch=B.P, render=PI.RENDER, photon_label=cfg['photon_label'],
                units='I_t photoelectrons per frame (detected photons), bg_t per frame per pixel')
    log = open(out/'train.log', 'a') if ctx.main else None

    def emit(d):
        s = json.dumps(d); print(s, flush=True); log.write(s + '\n'); log.flush()

    def validate(step):
        B.eval()
        D, Z, Tt, CR, E, NL, NJ, ZP, nm, ne, ng = [], [], [], [], [], [], [], [], 0, 0, 0
        BG, BG0, BGT = [], [], []
        with torch.no_grad():
            for bi, (frames, head, feat, sel, tgt, lab) in enumerate(V):
                o = run_B(B, frames, head, feat, sel, tmpl)
                nll, _ = PI.nll_full(tgt['Ni'], o['I'], PI.marginal_chol(o))      # marginal intensity NLL (comparable with a plain B)
                if B.joint:
                    zp = PI.prior_z(o, *pos_of(sel, tgt))
                    NJ.append((PI.nll_joint(tgt['Ni'], o['I'], o['L'], o['C'], zp)[0] + PI.nll_prior(o, zp)).cpu().numpy())
                    ZP.append(zp.cpu().numpy())
                e, t = o['I'].cpu().numpy(), tgt['Ni'].cpu().numpy()
                BG.append(o['bg'].cpu().numpy()); BG0.append(o['bg0'].cpu().numpy()); BGT.append(tgt['bgi'].cpu().numpy())
                D.append(e - t); Z.append((e - t)/o['sig'].cpu().numpy()); Tt.append(t); E.append(e); NL.append(nll.cpu().numpy())
                if tb.cr_ni is not None:
                    CR.append(tb.cr_ni[bi][tgt['ig']])
                nm += len(t); ne += tgt['n_det']; ng += tgt['n_gt']
        B.train()
        c = np.concatenate
        res = {}
        if CR:
            res = tb.int_crlb(step, c(D), c(Z), c(Tt), c(CR))
        fs = fraction_slope(c(E), c(Tt))
        tb.w.add_scalar('validation/nll', float(np.mean(c(NL))), step); tb.w.add_scalar('validation/fraction_slope', fs, step)
        tb.w.add_scalar('validation/rmse_Ni_photons', float(np.sqrt(np.mean(c(D)**2))), step)
        tb.w.add_scalar('validation/zscore_Ni', float(np.std(c(Z))), step)
        bt, mb = c(BGT), c(BGT).mean()
        extra = dict(bg_rel_bias=float((c(BG) - bt).mean()/mb), bg_rel_rmse=float(np.sqrt(((c(BG) - bt)**2).mean())/mb),
                     bg0_rel_bias=float((c(BG0) - bt).mean()/mb), bg0_rel_rmse=float(np.sqrt(((c(BG0) - bt)**2).mean())/mb))
        if NJ:
            zp = c(ZP)
            extra.update(val_nll_joint=float(np.mean(c(NJ))), zp_std_x=float(np.std(zp[:, 0])), zp_std_y=float(np.std(zp[:, 1])))
        for k, v in extra.items():
            tb.w.add_scalar(f'validation/{k}', v, step)
        tb.w.flush()
        return dict(val_nll=float(np.mean(c(NL))), fraction_slope=fs, matched=nm, recall=nm/max(ng, 1), **extra, int_crlb=res)

    B.train()
    nparam = sum(p.numel() for p in B.parameters())
    # training batches: in process (default) or from the prefetch workers (started here: they simulate while rank 0 validates)
    stream = prefetch.Stream(cfg, functools.partial(prefetch_source, cfg, ctx.seed(cfg['seed']), ctx.batch(cfg), nbp, bool(B.nsh)), start, cfg['steps'],
                             ((step, prepare(S, A, sc, cfg['p_min_train'], p2, nbp, bool(B.nsh))) for step, sc in
                              enumerate(S.training_scenes(cfg['steps'] - start, start), start)))
    if ctx.main:
        emit(dict(step=start, params=nparam, config=cfg, **validate(start)))
    t0, run, nem = time.time(), [], []
    for step, (frames, head, feat, sel, tgt, _) in stream:
        for gr in opt.param_groups: gr['lr'] = lr_at(step, cfg)
        n_em, n_min = ctx.counts(len(tgt['Ni']))          # DDP: the global matched count (and the smallest rank's)
        if n_em < 2 or n_min < 1:
            continue
        o = run_B(B, frames, head, feat, sel, tmpl)
        loss, parts = PI.pint_loss(o, tgt['Ni'], tgt['bgi'], w_bg, pos_of(sel, tgt) if B.joint else None,
                                   cfg['w_slope'], cfg['slope_bins'], cfg['slope_min'], **({'red': red} if red else {}))
        if not torch.isfinite(loss):
            raise ValueError(f'non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ctx.on:
            ddp.allreduce_grads(B.parameters())       # the global-batch gradient (sum of the ranks' shares)
        gn = torch.nn.utils.clip_grad_norm_(B.parameters(), cfg['grad_clip'])
        opt.step()
        run.append(float(loss.detach())); nem.append(n_em)
        if not ctx.main:
            continue
        if (step + 1) % 100 == 0:
            tb.train(step + 1, float(np.mean(run[-100:])), opt.param_groups[0]['lr'])
        if (step + 1) % cfg['log_every'] == 0:
            emit(dict(step=step + 1, train_loss=float(np.mean(run)), lr=opt.param_groups[0]['lr'], emitters_per_step=float(np.mean(nem)),
                      grad_norm=float(gn), s_per_step=(time.time() - t0)/len(run), **stream.log(len(run)), **validate(step + 1)))
            run, nem, t0 = [], [], time.time()
        if (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(dict(net=B.state_dict(), opt=opt.state_dict(), step=step + 1), ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
    stream.close()
    if ctx.main:
        torch.save(B.state_dict(), out/'pint.pt')
        (out/'pint.json').write_text(json.dumps(dict(meta, steps=cfg['steps']), indent=1))
    ctx.close()


def load_pint(weights, dev='cuda'):
    """pint.pt (+ pint.json next to it) -> (A in eval mode, B in eval mode, PSFTemplate, meta)."""
    M = json.loads((Path(weights).parent/'pint.json').read_text())
    A, _ = load_base(M['base'], dev)
    B = PI.PatchIntNet(**M['model']).to(dev)
    if B.nbg and A.bg_frames != B.bg_frames:
        raise ValueError(f'load_pint: B reads {B.bg_frames} per-frame bg maps, its base has bg_frames {A.bg_frames}')
    B.load_state_dict(torch.load(weights, map_location=dev)); B.eval()
    return A, B, PI.PSFTemplate(M['calib'], B.P, mode=M.get('psf_template', 'mean')), M


if __name__ == '__main__':
    main()
