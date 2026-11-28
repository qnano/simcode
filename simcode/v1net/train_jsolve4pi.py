"""Trainer of the 4Pi joint intensity solve (JointFourPi, simcode.v1net.joint_fourpi) on the frozen 4Pi detection network, live 4Pi scenes.

python -m simcode.v1net.train_jsolve4pi --config RUN/run.json [--steps N --out DIR]

Per step: a batch of 4Pi scenes (simcode.v1net.sim4pi.Sim4Pi6: the detection network's live args, size, label_min, photon_label),
the detection network (eval mode, no gradients) -> its detections (rule 'merge', infer.DEFAULT_RULE_KW; p >= p_nb; z-only sigma
calibration 'sigma_scale'); native geometry per detection (Sim4Pi6.native_centres: the channel-crop patch centre and sub-pixel rest of
the candidate pixel, as ChannelFront.patches); background start (bg_start, joint_fourpi.bg_start): 'auto' (default) = for the final
setup's bg_frames 1 detection network its window bg map warped into each channel x the (frame, channel) share f_tc of the crop medians
(the widefield jsolve_v4b start; native_bg_start_window), for a bg_frames 6 network its per-frame registered maps warped into each
channel x the channel share (native_bg_start); 'window' / 'frames' force one of them. ALL detections are targets and neighbours of the local solves; the loss uses the
detections with p >= p_joint matched to labels (tb.match's Hungarian rule, 1 px / 0.5 um): Y* = W_eff . (the emitter's noiseless own
image in its patches, Sim4Pi6.own_images). Loss: joint_fourpi.fourpi_jsolve_loss (NLL / (T C K) + w_solve anchor + w_bg background
term over the native pixels + w_slope binned slope terms on the SIM-frame and the interference-channel fractions).
Validation: val_batches fixed held-out batches (seed + 7): NLL, per-read-out z-score sd under Lb and under the sandwich (L0), relative
bias of Y[..., 0], slope parts, low-signal share (sum Y0 / sum Y0* < 0.3), the learned log-scales a (median), recall, and the collapse
monitors (joint_fourpi.collapse_monitors: bg-correction bump core / ring at the matched detections, log-weight median and share at the
bound).

Config keys: live, base (detection network v1net.pt), seed, batch, size, label_min, photon_label, psf (4Pi PSF of the templates;
default the live args' psf), psf_angle1 (optional per-angle PSF), model {JointFourPi kwargs}, steps, lr, weight_decay, warmup,
decay_every, decay_gamma, grad_clip, w_bg, w_solve (default 0 since 2026-11-28 = jsolve_v4b: no solve anchor; 1.0 before), w_slope, slope_bins, slope_chan ('linear' default | 'fraction' (the form
before 2026-11-27), see joint_fourpi.slope_terms), p_joint, p_nb, sigma_scale, bg_start ('auto' | 'window' | 'frames'), prefetch (default 2: scene simulation and prepare in that many
worker processes ahead of the trainer, the same per-step scene stream; 0 = in process), profile (per-stage timings in the log), val_batches, log_every, save_every, out, resume. model.solve: 'field' (default, user decision
2026-11-27: one joint system per window, frame and channel, as the widefield joint intensity solve; JointFourPi.forward_field) | 'local'
(per-detection local systems, the comparison variant).
Data-parallel (2026-11-28, simcode.v1net.ddp, as train_jlearn): torchrun --standalone --nproc_per_node 2 -m simcode.v1net.train_jsolve4pi
--config run.json: per-rank scenes (seed + rank x RANK_SEED_STRIDE), ddp_batch 'split' (the config batch is global), every
emitter / pixel mean and the slope terms of the loss from global sums (fourpi_jsolve_loss red), gradients summed over the ranks
(allreduce_grads), a step skipped on all ranks when the global matched count < 2 or a rank has none; validation, logs, checkpoints rank 0
(bare state dict: resumes at any world size).
Outputs: out/jsolve4pi.pt (state dict), out/jsolve4pi.json (model kwargs, base, live, psf, p_nb, p_joint, sigma_scale), last.ckpt,
train.log, config.resolved.json, tb/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .train import lr_at, run_tag, torch_backend
from .sim4pi import Sim4Pi6
from . import patch_int as PI
from . import joint_learned as JL
from . import joint_fourpi as J4
from . import ddp


def lut_of(psf, work=None, dev='cuda'):
    from simcode.psf import fourpi_spline, fourpi_state
    return fourpi_spline(fourpi_state(psf, work), 15, z_range=(-0.6, 0.6), device=dev)


def psf_use(psf):
    """the processing settings a PSF json prescribes (its notes.use, e.g. the per-angle PSFs: delta_deg / coh), or None"""
    try:
        return json.loads(Path(psf).read_text()).get('notes', {}).get('use')
    except (OSError, ValueError, TypeError):
        return None


def detections(A, frames, p_nb, calibration):
    """frozen detection network -> (rows: b, x, y, z, p, N, sx, sy, sz (tensors)), its output out (the background start:
    joint_fourpi.bg_start(A, out, ...))"""
    with torch.no_grad():
        out = A(frames)
    r = PI.calibrated_rows(out, A, p_nb, calibration)
    return r, out


def det_native(S, sc, r):
    """rows -> the det dict of JointFourPi (ch0 anchors, offsets, native centres / rests)"""
    b = r['b'].long(); x, y = r['x'].float(), r['y'].float()
    cx, cy = torch.round(x).long(), torch.round(y).long()
    _, ctr, doff = S.native_centres(sc, b, cx, cy)
    return dict(b=b, x=x, y=y, dxy=torch.stack([x - cx.float(), y - cy.float()], 1), z=r['z'].float(), ctr=ctr, doff=doff,
                p=r['p'].float(), N=r['N'].float(), sx=r['sx'].float(), sy=r['sy'].float(), sz=r['sz'].float())


def prepare(S, A, sc, cfg, calibration):
    lab = S.labels(sc)
    r, out = detections(A, sc['frames'].float(), cfg['p_nb'], calibration)
    det = det_native(S, sc, r)
    grids = S.native_grids(sc)
    b0 = J4.bg_start(A, out, grids, sc['img'].float(), stacked=S.input == 'stacked', mode=cfg.get('bg_start', 'auto'))
    ie, ig = PI.match_rows(r, lab)
    ie = torch.as_tensor(ie, device=det['z'].device, dtype=torch.long); ig = torch.as_tensor(ig, device=det['z'].device, dtype=torch.long)
    k = det['p'][ie] >= cfg['p_joint']
    ie, ig = ie[k], ig[k]
    gi = lab['gi'][ig].long()
    mu_star = S.own_images(sc, gi, det['ctr'][ie])
    return dict(img=sc['img'].float(), b0=b0, det=det, ie=ie, mu_star=mu_star, bg_true=sc['bgmap'].expand_as(sc['img']).float(),
                n_det=len(det['z']), n_gt=len(lab['x']))


def _prefetch_worker(cfg, seed, batch, device, start, steps, w, nw, q):
    """scene simulation + prepare (labels, frozen detection network, native geometry, background start, matching, own images) of the
    steps start + w, start + w + nw, ... in a separate process (CUDA tensors to the trainer through q); the per-step scene seeds make the
    stream identical to the in-process one"""
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    from .train_pint import load_base
    from .sigma_scale import load as load_scale
    A, _ = load_base(cfg['base'], 'cuda')
    calibration = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    S = Sim4Pi6(cfg['live'], seed, batch, size=cfg['size'], halo=cfg['halo'], label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    for step in range(start + w, steps, nw):
        sc = next(iter(S.training_scenes(1, step)))
        q.put((step, prepare(S, A, sc, cfg, calibration)))
    q.put(None)
    import time as _t
    while True:          # stay alive: the trainer may still hold the shared CUDA tensors of the last steps (terminated by Prefetch.close)
        _t.sleep(60)


class Prefetch:
    """nw worker processes (_prefetch_worker) that simulate and prepare the training steps ahead of the trainer; get(step) -> the
    prepared batch of that step (in order). Bounded queues (depth per worker)."""
    def __init__(self, cfg, seed, batch, start, steps, nw=1, depth=2):
        import torch.multiprocessing as mp
        mc = mp.get_context('spawn')
        dev = torch.cuda.current_device()
        self.q = [mc.Queue(depth) for _ in range(nw)]
        self.p = [mc.Process(target=_prefetch_worker, args=(cfg, seed, batch, dev, start, steps, w, nw, self.q[w]), daemon=True)
                  for w in range(nw)]
        for p in self.p: p.start()
        self.start, self.nw = start, nw

    def get(self, step):
        import queue
        q, p = self.q[(step - self.start) % self.nw], self.p[(step - self.start) % self.nw]
        while True:
            try:
                item = q.get(timeout=60)
                break
            except queue.Empty:
                if not p.is_alive():
                    raise RuntimeError(f'scene prefetch worker died (exit code {p.exitcode})')
        if item is None or item[0] != step:
            raise RuntimeError(f'scene prefetch: expected step {step}, got {None if item is None else item[0]}')
        return item[1]

    def close(self):
        for p in self.p:
            p.terminate(); p.join(10)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    cfg = dict(seed=20261127, batch=16, size=64, halo=0, label_min=150., photon_label='detected', model={}, steps=40000, lr=2e-4,
               weight_decay=1e-4, warmup=500, decay_every=10000, decay_gamma=0.5, grad_clip=1.0, w_bg=0.1, w_solve=0.0, w_slope=10.0,
               slope_bins=[150, 400, 700, 1000, 1500, 2500, 4000], slope_chan='linear', p_joint=0.5, p_nb=0.3, sigma_scale=None, psf=None, psf_angle1=None,
               bg_start='auto', val_batches=8, log_every=500, save_every=5000, resume=True, prefetch=2)
    cfg.update(json.loads(a.config.read_text()))
    if a.steps: cfg['steps'] = a.steps
    if a.out: cfg['out'] = str(a.out)
    ctx = ddp.Context().init()
    from simcode.util.proctitle import set_title
    if ctx.main:
        set_title('v1-jsolve4pi', run_tag(cfg['out']))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    from .train_pint import load_base
    A, MA = load_base(cfg['base'], dev)
    live = json.loads(Path(cfg['live']).read_text())
    psf = cfg['psf'] or live['psf']
    with torch.random.fork_rng():
        torch.manual_seed(cfg['seed'] + 1)
        J = J4.JointFourPi(**cfg['model']).to(dev)
    J.lut = lut_of(psf, live.get('work'), dev)
    pa1 = cfg['psf_angle1'] or live.get('psf_angle1')
    if pa1:
        J.luts_angle = [J.lut, lut_of(pa1, live.get('work'), dev)]
    kw = dict(size=cfg['size'], halo=cfg['halo'], label_min=cfg['label_min'], photon_label=cfg['photon_label'])
    S = Sim4Pi6(cfg['live'], ctx.seed(cfg['seed']), ctx.batch(cfg), **kw)
    from .sigma_scale import load as load_scale
    calibration = load_scale(cfg['sigma_scale']) if cfg.get('sigma_scale') else None
    V = []
    if ctx.main:        # validation: rank 0 only, the config batch
        Sv = Sim4Pi6(cfg['live'], cfg['seed'] + 7, cfg['batch'], **kw)
        V = [prepare(Sv, A, sc, cfg, calibration) for sc in Sv.scenes(cfg['val_batches'], seed=Sv.seed)]
    opt = torch.optim.AdamW([p for p in J.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    start, ck = 0, out/'last.ckpt'
    if cfg['resume'] and ck.exists():
        s = torch.load(ck, map_location=dev)
        J.load_state_dict(s['net']); opt.load_state_dict(s['opt']); start = s['step']
        if ctx.main: print('resumed at step', start, flush=True)
    if ctx.on:
        ddp.broadcast_module(J)
    red = ddp.Reducer() if ctx.on else None
    if ctx.main:
        (out/'config.resolved.json').write_text(json.dumps(dict(cfg, torch_backend=torch_backend(), **({'ddp': ctx.info(cfg)} if ctx.on else {})), indent=1))
    use = psf_use(psf)
    meta = dict(model=J.kwargs(), base=cfg['base'], live=cfg['live'], psf=psf, psf_angle1=pa1, psf_use=use, p_nb=cfg['p_nb'], p_joint=cfg['p_joint'],
                bg_start=cfg['bg_start'],
                sigma_scale=cfg.get('sigma_scale'), photon_label=cfg['photon_label'],
                units='Y: basis coefficients per frame and channel (Y[..., 0] incoherent photons of the 15 x 15 patch); W effective windows')
    if ctx.main:
        from torch.utils.tensorboard import SummaryWriter
        tbw = SummaryWriter(str(out/'tb'), purge_step=start)
        log = open(out/'train.log', 'a')

    def emit(d):
        s = json.dumps(d); print(s, flush=True); log.write(s + '\n'); log.flush()

    def run(v):
        return J(v['img'], v['b0'], v['det'])

    def validate(step):
        J.eval()
        agg = {k: [] for k in ('nll', 'zl', 'z0', 'rb', 'low', 'a', 'Y0', 'Y0s')}
        parts_all = []
        nm = ng = 0
        with torch.no_grad():
            for v in V:
                if len(v['ie']) < 2: continue
                o = run(v)
                loss, parts = J4.fourpi_jsolve_loss(o, v['ie'], v['mu_star'], v['bg_true'], cfg['w_bg'], cfg['w_solve'], cfg['w_slope'],
                                                    cfg['slope_bins'], J.learn_bg, cfg['slope_chan'])
                ie = v['ie']
                Ys = J4.project(o['W'][ie], v['mu_star']); r = o['Y'][ie] - Ys
                _, zl = J4.block_nll(r, o['Lb'][ie]); _, z0 = J4.block_nll(r, o['L0'][ie])
                agg['nll'].append(parts['nll']); agg['zl'].append(zl.reshape(-1, J.K).cpu()); agg['z0'].append(z0.reshape(-1, J.K).cpu())
                agg['Y0'].append(o['Y'][ie][..., 0].sum((1, 2)).cpu()); agg['Y0s'].append(Ys[..., 0].sum((1, 2)).cpu())
                agg['a'].append(o['a_head'][ie].cpu())
                parts_all.append(dict(parts, **J4.collapse_monitors(o, v['det'], ie, v['b0'], J.logw_clamp)))
                nm += len(ie); ng += v['n_gt']
        J.train()
        c = torch.cat
        zl, z0, Y0, Y0s = c(agg['zl']), c(agg['z0']), c(agg['Y0']), c(agg['Y0s'])
        res = dict(val_nll=float(np.mean(agg['nll'])), zsd_Lb=zl.std(0).numpy().round(3).tolist(), zsd_sandwich=z0.std(0).numpy().round(3).tolist(),
                   Y0_rel_bias=float(((Y0 - Y0s).sum()/Y0s.sum())), low_signal_share=float((Y0 < 0.3*Y0s).float().mean()),
                   a_median=float(c(agg['a']).median()), matched=nm, recall=nm/max(ng, 1))
        for k in sorted({k for p in parts_all for k in p if k.startswith(('slope', 'q_', 'logw_'))}):
            res[k] = float(np.mean([p[k] for p in parts_all if k in p]))
        for k, v_ in res.items():
            if isinstance(v_, float): tbw.add_scalar('validation/' + k, v_, step)
        for i, v_ in enumerate(res['zsd_Lb']): tbw.add_scalar(f'validation/zsd_Lb_k{i}', v_, step)
        tbw.flush()
        return res

    if ctx.main:
        emit(dict(step=start, params=sum(p.numel() for p in J.parameters()), config=cfg, **validate(start)))
    J.train()
    t0, runl, nem = time.time(), [], []
    prof = Profile(bool(cfg.get('profile')))      # optional per-stage timing (cuda-synchronised), logged with every log line
    npf = int(cfg.get('prefetch') or 0)
    if npf > 0:      # scene simulation + prepare in worker processes, ahead of the trainer (identical stream)
        pf = Prefetch(cfg, ctx.seed(cfg['seed']), ctx.batch(cfg), start, cfg['steps'], npf)
    else:
        it = iter(S.training_scenes(cfg['steps'] - start, start))
    for step in range(start, cfg['steps']):
        prof.tic()
        if npf > 0:
            v = pf.get(step); prof.lap('prefetch_wait')
        else:
            sc = next(it); prof.lap('scenes')
            v = prepare(S, A, sc, cfg, calibration); prof.lap('prepare')
        for gr in opt.param_groups: gr['lr'] = lr_at(step, cfg)
        n_em, n_min = ctx.counts(len(v['ie']))          # DDP: the global matched count (and the smallest rank's)
        if n_em < 2 or n_min < 1:
            continue
        o = run(v); prof.lap('forward')
        loss, parts = J4.fourpi_jsolve_loss(o, v['ie'], v['mu_star'], v['bg_true'], cfg['w_bg'], cfg['w_solve'], cfg['w_slope'],
                                            cfg['slope_bins'], J.learn_bg, cfg['slope_chan'], **({'red': red} if red else {}))
        prof.lap('loss')
        if not torch.isfinite(loss):
            raise ValueError(f'non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ctx.on:
            ddp.allreduce_grads(J.parameters())       # the global-batch gradient (sum of the ranks' shares)
        gn = torch.nn.utils.clip_grad_norm_(J.parameters(), cfg['grad_clip'])
        opt.step(); prof.lap('backward')
        runl.append(float(loss.detach())); nem.append(n_em)
        if not ctx.main:
            continue
        if (step + 1) % 100 == 0:
            tbw.add_scalar('train/loss', float(np.mean(runl[-100:])), step + 1); tbw.add_scalar('train/lr', opt.param_groups[0]['lr'], step + 1)
        if (step + 1) % cfg['log_every'] == 0:
            emit(dict(step=step + 1, train_loss=float(np.mean(runl)), lr=opt.param_groups[0]['lr'], matched_per_step=float(np.mean(nem)),
                      grad_norm=float(gn), s_per_step=(time.time() - t0)/len(runl), mem_gb=torch.cuda.max_memory_allocated()/1e9,
                      **prof.report(), **validate(step + 1)))
            runl, nem, t0 = [], [], time.time()
        if (step + 1) % cfg['save_every'] == 0 or step + 1 == cfg['steps']:
            torch.save(dict(net=J.state_dict(), opt=opt.state_dict(), step=step + 1), ck.with_suffix('.tmp'))
            ck.with_suffix('.tmp').replace(ck)
    if npf > 0:
        pf.close()
    if ctx.main:
        torch.save(J.state_dict(), out/'jsolve4pi.pt')
        (out/'jsolve4pi.json').write_text(json.dumps(dict(meta, steps=cfg['steps']), indent=1))
    ctx.close()


class Profile:
    """per-stage wall time of the training step (torch.cuda.synchronize at each lap); off: no synchronisation, empty report"""
    def __init__(self, on):
        self.on, self.acc, self.n = on, {}, 0

    def tic(self):
        if self.on:
            torch.cuda.synchronize(); self.t = time.perf_counter(); self.n += 1

    def lap(self, name):
        if self.on:
            torch.cuda.synchronize(); t = time.perf_counter()
            self.acc[name] = self.acc.get(name, 0.0) + t - self.t; self.t = t

    def report(self):
        if not self.on or not self.n:
            return {}
        r = {f'prof_{k}_s': v/self.n for k, v in self.acc.items()}
        self.acc, self.n = {}, 0
        return r


def load_jsolve4pi(weights, dev='cuda'):
    """jsolve4pi.pt (+ jsolve4pi.json next to it) -> (detection network A in eval mode, JointFourPi in eval mode with its LUT(s), meta)"""
    from .train_pint import load_base
    M = json.loads((Path(weights).parent/'jsolve4pi.json').read_text())
    A, _ = load_base(M['base'], dev)
    J = J4.JointFourPi(**dict(dict(solve='local'), **M['model'])).to(dev)     # files written before the 'solve' key: the local solve
    J.load_state_dict(torch.load(weights, map_location=dev)); J.eval()
    live = json.loads(Path(M['live']).read_text()) if M.get('live') and Path(M['live']).exists() else {}
    J.lut = lut_of(M['psf'], live.get('work'), dev)
    if M.get('psf_angle1'):
        J.luts_angle = [J.lut, lut_of(M['psf_angle1'], live.get('work'), dev)]
    return A, J, M


if __name__ == '__main__':
    main()
