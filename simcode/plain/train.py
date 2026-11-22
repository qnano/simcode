"""
Trainers of the plain-SMLM networks (no illumination pattern): the SIMCODE detector (detector/model.Detector) and emitter
network (emitter/model.EmitterNet) with windows of T = 3 frames (frame t and its two neighbours), trained on
simcode/plain/simulate.PlainSim; ONE localization set per frame t (the centre frame).

  detector   input [B, T, H, W] photoelectrons; targets = the emitters ON in the centre frame (simulate/targets.assign on
             the centre-frame slice of the ground truth: on-fraction >= min_on and >= min_phot photons in that frame;
             0 < on-fraction < min_on = don't care); the context frames are input only. Loss = the SIMCODE detector loss
             (focal BCE + offset NLL with the nn-bin weights; detector/train.loss_of), or detector.loss 'bce_count'
             (bce_count_loss: unweighted BCE / n_pos + w_count x DECODE's count term + the same offset NLL), whose p is
             meant to be a calibrated probability (the focal loss gives under-confident p: gap diagnostics 2026-11-21).
  emitter    candidates of the trained detector (p >= 0.5, matched one-to-one < 1 px to the centre-frame GT); 21 x 21 x T
             patches with the neighbour channels and, for readout psf, the PSF template (the first PSF of the config at z = 0); targets:
             the matched emitter's photons in the T frames (0 where it is off), its x, y and z (px of the lateral pixel),
             the bg at its pixel. Loss = the 2D recipe's (emitter/train.loss_terms) with T frames: nll_joint / T + x, y
             prior NLL + z | x, y NLL + 0.1 bg. Only the PSF readout adds the configured modulation penalties.
  held-out   fixed seeded simulated batches: detector recall at p >= 0.5 (1 px, one-to-one; centre-frame targets >= 200
             photons, interior) per nn / photon bin and FP per window; emitter: x, y, z RMSE (nm) and z-scores vs the
             predicted sigma per photon bin.
Checkpoints {'model', 'args' (arch tag, T, ch, plain=1, config), 'step'} -> <out>/ckpt_<step>.pt, <out>/final.pt.
usage: python -m simcode.plain.train detector --config <plain.yaml> --out <dir>
       python -m simcode.plain.train emitter --config <plain.yaml> --detector <dir>/final.pt --out <dir>
"""
import argparse, json, os, time
import numpy as np, torch
import torch.nn.functional as F
from simcode.util.checkpoint import save as ckpt_save
from simcode.util.optim import check_emitter_divergence, make_optimizer, make_scheduler, OPTIMIZERS, SCHEDULES
from simcode.emitter.monitor import EmitterMonitor, modulation_metrics
from simcode.detector import model as dmodel
from simcode.detector.train import loss_of, weights
from simcode.detector.select import select_subpixel, select_points
from simcode.emitter.model import (ARCH as EM_ARCH, UNET_CH, FRAME_CH, PP, NBR_PMIN, EmitterNetDenseDet, apply_to_candidates,
                                  build_emitter, detector_maps, mod_slope, nbr_map, nll_joint, nll_z)
from simcode.simulate.targets import assign, candidate_count, gt_nn, interior, nn_weights, match_gt
from simcode.plain import config as pconf
from simcode.plain.simulate import PlainSim, centre_gt

dev = 'cuda'


def make_sim(c, size, halo=0):
    if size < 1 or halo < 0:
        raise ValueError("size must be positive and halo nonnegative")
    size += 2 * halo
    if c.get('decode_challenge'):
        from simcode.plain.challenge import DecodeSim
        return DecodeSim(c['decode_challenge'], size)
    return PlainSim(c['psf'], c['psf_weights'], size, size, c['window'], **pconf.sim_kw(c))


class Template:
    """PSF template column of the emitter network: the config's first PSF at the centre of the training z range (sim.zr)
    on the PP x PP patch"""
    def __init__(self, psf, z):
        self.psf, self.z = psf.resized(PP), float(z)

    @classmethod
    def of_config(cls, c):
        from simcode import psf as spsf
        from simcode.plain.simulate import RANGES
        zr = tuple(c['sim'].get('zr', RANGES['zr']))
        return cls(spsf.calib_psf(c['psf'][0], PP, device=dev, z_range=zr), 0.5 * (zr[0] + zr[1]))

    def __call__(self, off):
        with torch.no_grad():
            return self.psf.render(torch.cat([off, torch.full_like(off[:, :1], self.z)], 1))


def det_targets(o, c, T):
    tc = T // 2
    g = centre_gt(o['gt'], tc)
    H, W = o['frames'].shape[-2:]
    label, ign, tid, off = assign(g, o['nb'], H, W, min_on=c['detector']['min_on'], min_phot=c['detector']['min_phot'])
    if c.get('decode_challenge'):
        from simcode.plain.challenge import complete_positives
        complete_positives(g, label, ign, tid, off)
    halo = c['detector'].get('halo', 0)
    if halo:
        label, ign, tid, off = (v[..., halo:-halo, halo:-halo] for v in (label, ign, tid, off))
    pm, w, wmap = weights(dict(gt=g), label, tid, nnw=c['detector'].get('nnw', True), halo=halo)
    return label, ign, off, pm, w, wmap


def bce_count_loss(pr, label, ign, off, pm, w, w_off, w_count):
    """unweighted BCE (sum over the non-ignored pixels / n positives) + w_count x the count term of DECODE's GMM loss (per
    window -log N(n_pos; sum p, sum p (1 - p)), mean over the windows) + w_off x the offset NLL of detector/train.loss_of
    (nn weights w) -> loss, l_det, l_off, e, logits (loss_of's outputs)"""
    lg = pr['logit'].float(); dxy = pr['dxy'].float(); ls = pr['log_sig'].float()
    keep = (~ign).float()
    bce = (F.binary_cross_entropy_with_logits(lg, label, reduction='none') * keep).sum() / label.sum().clamp(min=1)
    p = torch.sigmoid(lg) * keep
    mu = p.sum((1, 2)); var = (p * (1 - p)).sum((1, 2)).clamp(min=1e-3); n = (label * keep).sum((1, 2))
    cnt = (0.5 * (n - mu) ** 2 / var + 0.5 * torch.log(2 * torch.pi * var)).mean()
    l_det = bce + w_count * cnt
    e = None
    if pm.any():
        e = (dxy - off).permute(0, 2, 3, 1)[pm]
        s_ = ls[pm][:, None]
        l_off = ((0.5 * (e / s_.exp()) ** 2 + s_).sum(1) * w).sum() / w.sum().clamp(min=1e-6)
    else:
        l_off = torch.zeros((), device=dev)
    return l_det + w_off * l_off, l_det, l_off, e, lg


def hold_batches(sim, n, nb, seed):
    H = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        for _ in range(n): H.append(sim.scene(nb))
    return H


@torch.no_grad()
def eval_detector(net, H, T, thr=0.5, halo=0):
    from simcode.benchmark.gate_scenes_report import match
    was = net.training; net.eval(); rec = {}; nfp = 0; nw = 0
    for o in H:
        fr = o['frames']; S = fr.shape[-1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = net(fr)
        cc = select_points(out, k=candidate_count(S, halo, 1024), p_min=thr)
        kp = torch.isfinite(cc['logit'])
        if halo:
            kp &= interior(cc['x'], cc['y'], S, halo)
        b, x, y = cc['b'][kp].cpu().numpy(), cc['x'][kp].cpu().numpy(), cc['y'][kp].cpu().numpy()
        G = centre_gt(o['gt'], T // 2); act = G['onf'][:, 0] > 0
        gx, gy, gf = G['x'][act].cpu().numpy(), G['y'][act].cpu().numpy(), G['fov'][act].cpu().numpy()
        ph = G['phot'][act, 0].cpu().numpy(); onf = G['onf'][act, 0].cpu().numpy()
        nnd = gt_nn({k: v[act] for k, v in G.items()}, per_fov=bool(halo)).cpu().numpy()
        og = match(gf, gx, gy, b, x, y, 1.0)
        hit = np.zeros(len(gx), bool); hit[og[og >= 0]] = True
        inter = interior(gx, gy, S, halo or 4)
        tgt = inter & (ph >= 200) & (onf >= 0.5)
        oin = interior(x, y, S, halo or 4)
        nfp += int(((og < 0) & oin).sum()); nw += o['nb']
        for nm, (a, bb) in (('nn<1.5', (0, 1.5)), ('nn1.5-3', (1.5, 3)), ('nn>3', (3, 1e9))):
            for pl, phh in ((200, 700), (700, 2000), (2000, 1e9)):
                m = tgt & (nnd >= a) & (nnd < bb) & (ph >= pl) & (ph < phh)
                r = rec.setdefault(f'{nm}|{pl}-{phh:.0f}', [0, 0]); r[0] += int(hit[m].sum()); r[1] += int(m.sum())
        r = rec.setdefault('all', [0, 0]); r[0] += int(hit[tgt].sum()); r[1] += int(tgt.sum())
    if was: net.train()
    return dict(recall={k: (round(v[0] / max(v[1], 1), 4), v[1]) for k, v in rec.items()}, fp_per_win=nfp / max(nw, 1))


def train_detector(c, out, init=''):
    from simcode.util.proctitle import set_title; set_title('plain-detector')
    d = c['detector']; T = c['window']
    halo = d.get('halo', 0)
    os.makedirs(out, exist_ok=True)
    args = dict(arch=dmodel.ARCH, up=1, inp='stem', T=T, ch=[48, 96, 160], stem_ch=16,
                norm=d.get('norm', 'group'), halo=halo, plain=1, config=c, init=init)
    json.dump(args, open(out + '/args.json', 'w'), indent=1)
    torch.manual_seed(d['seed'])
    sim = make_sim(c, d['size'], halo)
    net = dmodel.build(args).to(dev)
    if init:
        sd = torch.load(init, map_location=dev, weights_only=False)['model']
        if sd['cin.weight'].shape == net.cin.weight.shape: net.load_state_dict(sd)
        else: dmodel.init_T(net, sd)
    Hd = hold_batches(sim, 16, 16, 777)
    opt = make_optimizer(net.parameters(), d.get('opt', 'adamw'), d['lr'], d.get('wd'))
    sched = make_scheduler(opt, d, d['steps'])
    log = open(out + '/log.jsonl', 'a'); elog = open(out + '/eval.jsonl', 'a'); t0 = time.time()
    for step in range(int(bool(c.get('decode_challenge'))), d['steps'] + 1):
        with torch.no_grad():
            o = sim.scene(d['batch'])
            label, ign, off, pm, w, wmap = det_targets(o, c, T)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pr = net(o['frames'])
        if halo:
            pr = {k: v[..., halo:-halo, halo:-halo] for k, v in pr.items()}
        if d.get('loss', 'focal') == 'bce_count':
            loss, l_det, l_off, e, lg = bce_count_loss(pr, label, ign, off, pm, w, d['w_off'], d['w_count'])
        else:
            loss, l_det, l_off, e, lg = loss_of(pr, label, ign, off, pm, w, wmap, d['w_off'])
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sched.step()
        if step % 250 == 0 or (c.get('decode_challenge') and step in (1, d['steps'])):
            with torch.no_grad():
                rm = float(e.pow(2).mean().sqrt()) if pm.any() else float('nan')
                rc = float((torch.sigmoid(lg)[pm] > 0.5).float().mean()) if pm.any() else float('nan')
            r = dict(step=step, t=round(time.time() - t0), loss=loss.item(), det=l_det.item(), off=l_off.item(), cell_recall=rc,
                     n_pos=int(pm.sum()), off_rmse_px=rm, lr=sched.get_last_lr()[0])
            log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps(r), flush=True)
        if step % d['eval_every'] == 0 and step > 0:
            ev = eval_detector(net, Hd, T, halo=halo)
            elog.write(json.dumps(dict(step=step, **ev)) + '\n'); elog.flush(); print('EVAL', step, json.dumps(ev), flush=True)
        if step > 0 and (step % d['ckpt_every'] == 0 or step in d.get('checkpoint_steps', ())):
            ckpt_save(dict(model=net.state_dict(), args=args, step=step), out + f'/ckpt_{step}.pt')
    ckpt_save(dict(model=net.state_dict(), args=args, step=d['steps']), out + '/final.pt')
    if c.get('decode_challenge'):
        sim.close()


# ------------------------------------------------------------------------------------------------ emitter network
def loss_terms(out, Ig, tx, ty, tz, bgt, nnd, wt, w_mr, w_slope):
    """emitter/train.loss_terms with T frames (the normalisations / T instead of / 6)"""
    T = Ig.shape[1]
    iso_w = (nnd >= 2.0).float()
    ex = tx - out['x']; ey = ty - out['y']; ls = out['lsxy']
    zp = torch.stack([ex / ls[:, 0].exp(), ey / ls[:, 1].exp()], 1)
    nll_i, z = nll_joint(Ig, out['I'], out['L'], out['C'], zp)
    nll_I = (wt * nll_i).mean()
    nll_p = (wt * (0.5 * (ex / ls[:, 0].exp()) ** 2 + ls[:, 0] + 0.5 * (ey / ls[:, 1].exp()) ** 2 + ls[:, 1])).mean()
    l_z = (wt * nll_z(out, tx, ty, tz)).mean()
    cn = (Ig.clamp(min=0).sum(1, keepdim=True) / T + 30).sqrt()
    I_mr = out['I'] if w_mr else out['I'].detach()
    mr = ((I_mr - I_mr.mean(1, keepdim=True)) - (Ig - Ig.mean(1, keepdim=True))) / cn
    l_mr = (wt[:, None] * F.huber_loss(mr, torch.zeros_like(mr), delta=3.0, reduction='none')).mean()
    I_slope = out['I'] if w_slope else out['I'].detach()
    am = I_slope - I_slope.mean(1, keepdim=True); gm = Ig - Ig.mean(1, keepdim=True)
    slope_b = (am * gm * iso_w[:, None]).sum() / (gm * gm * iso_w[:, None]).sum().clamp(min=1e-6)
    l_sl = (1 - slope_b) ** 2
    l_bg = (wt[:, None] * ((out['bg'] - bgt) ** 2) / (bgt + 1.0)).mean()
    loss = nll_I / T + nll_p + l_z + 0.1 * l_bg
    if w_mr: loss = loss + w_mr * l_mr
    if w_slope: loss = loss + w_slope * l_sl
    rec = dict(nll_I=nll_I.item(), nll_p=nll_p.item(), l_z=l_z.item(), bg=l_bg.item(), mr=l_mr.item(), slope_iso=slope_b.item(), n=len(Ig),
               zI=float((z ** 2).mean().sqrt()), pos_rmse=float(torch.sqrt((ex ** 2 + ey ** 2).mean() / 2)),
               zp_rms=float((zp ** 2).mean().sqrt()), z_rmse=float((out['z'] - tz).pow(2).mean().sqrt()))
    return loss, rec


@torch.no_grad()
def candidates(det, fr):
    return plain_candidates(detector_maps(det, fr))


def plain_candidates(dd, k=1024):
    lgm = dd['logit'].float()
    cc = select_subpixel(lgm, dd['dxy'].float(), k, p_min=NBR_PMIN, radius=0.7)
    kp = torch.isfinite(cc['logit'])
    nbr = nbr_map(lgm, *(cc[k][kp] for k in ('b', 'iy', 'ix', 'x', 'y', 'logit')))
    return cc, nbr, lgm


@torch.no_grad()
def emitter_inputs(o, sim, det, col, T, head=None, halo=0, all_labels=False, nnw=True):
    """matched candidates of a batch and the network inputs / targets (None if no match)"""
    fr = o['frames']; tc = T // 2
    dd = detector_maps(det, fr, return_features=isinstance(head, EmitterNetDenseDet))
    G = o['gt']
    cc, nbr, lgm = plain_candidates(dd, candidate_count(fr.shape[-1], halo, 1024))
    if all_labels:
        from simcode.plain.challenge import training_matches
        low = select_subpixel(lgm, dd['dxy'].float(), candidate_count(fr.shape[-1], halo, 1024), p_min=.02, radius=.7)
        m = training_matches(o, low, halo, getattr(head, 'dxy_range', 0.5))
    else:
        c5 = dict(cc, logit=torch.where(cc['logit'] >= 0, cc['logit'], torch.full_like(cc['logit'], -float('inf'))))
        m = match_gt(dict(o, gt=centre_gt(G, tc)), c5, halo=halo)
    if m is None: return None
    g = m['g']
    p_own = torch.sigmoid(lgm[m['b'], m['iy'], m['ix']])
    H, W = fr.shape[-2:]
    tx, ty = G['x'][g], G['y'][g]
    bgt = o['bg'][G['fov'][g], :, torch.round(ty).long().clamp(0, H - 1), torch.round(tx).long().clamp(0, W - 1)]
    return dict(m=m, frames=fr, nbr=nbr, p=p_own, col=col, det_features=dd.get('features'),
                Ig=G['phot'][g], tx=tx, ty=ty, tz=sim.z_px(G['z'][g]), bgt=bgt,
                wt=nn_weights(G['fov'][g], m['nn']) if nnw else torch.ones_like(m['nn']))


def run_head(head, q):
    m = q['m']
    return apply_to_candidates(head, q['col'], q['frames'], None, m['b'], m['iy'], m['ix'], m['x'], m['y'],
                               q['nbr'], q['p'], det_features=q['det_features'])


@torch.no_grad()
def eval_emitter(head, det, sim, col, H, T, px_nm, halo=0):
    was = head.training; head.eval(); acc = {}
    for o in H:
        q = emitter_inputs(o, sim, det, col, T, head, halo)
        if q is None: continue
        out = run_head(head, q)
        ph = q['Ig'][:, T // 2]
        ex, ey = out['x'] - q['tx'], out['y'] - q['ty']
        sx, sy = out['lsxy'][:, 0].exp(), out['lsxy'][:, 1].exp()
        zc = out['z']
        var_z = out['lsz'].exp() ** 2 + (out['bz'][:, 0] * sx) ** 2 + (out['bz'][:, 1] * sy) ** 2
        ez = zc - q['tz']
        for nm, (a, b) in (('<700', (0, 700)), ('700-2000', (700, 2000)), ('2000-5000', (2000, 5000)), ('>5000', (5000, 1e9))):
            mm = (ph >= a) & (ph < b) & (q['m']['nn'] >= 2.0)
            if not mm.any(): continue
            r = acc.setdefault(nm, dict(n=0, e2=0.0, z2=0.0, ez2=0.0, zz2=0.0, eI=[]))
            r['n'] += int(mm.sum()); r['e2'] += float((ex[mm] ** 2 + ey[mm] ** 2).sum() / 2)
            r['z2'] += float(((ex[mm] / sx[mm]) ** 2 + (ey[mm] / sy[mm]) ** 2).sum() / 2)
            r['ez2'] += float((ez[mm] ** 2).sum()); r['zz2'] += float((ez[mm] ** 2 / var_z[mm]).sum())
            if getattr(head, 'readout_mode', 'psf') == 'free':
                r.setdefault('pred', []).append(out['I'][mm].cpu())
                r.setdefault('truth', []).append(q['Ig'][mm].cpu())
            r['eI'].append(((out['I'][mm, T // 2] - ph[mm]) / ph[mm]).cpu())
    if was: head.train()
    res = {}
    for k, r in acc.items():
        n = r['n']; eI = torch.cat(r['eI'])
        res[k] = dict(n=n, xy_rmse_nm=round(float(np.sqrt(r['e2'] / n)) * px_nm, 2), xy_zrms=round(float(np.sqrt(r['z2'] / n)), 3),
                      z_rmse_nm=round(float(np.sqrt(r['ez2'] / n)) * px_nm, 2), z_zrms=round(float(np.sqrt(r['zz2'] / n)), 3),
                      I_bias=round(float(eI.median()), 4))
        if 'pred' in r:
            res[k].update(modulation_metrics(torch.cat(r['pred']), torch.cat(r['truth']), torch.ones(n, dtype=torch.bool)))
    return res


def train_emitter(c, out, detector, init=''):
    from simcode.util.proctitle import set_title; set_title('plain-emitter')
    e = c['emitter']; T = c['window']
    os.makedirs(out, exist_ok=True)
    if e.get('readout') == 'free':
        e = dict(e, w_mr=0., w_slope=0.)
        if e.get('arch', 'patch') == 'patch':
            e['arch'] = 'dense'
        e.setdefault('trunk', 'unet2')
        c = dict(c, emitter=e)
    halo = e.get('halo', 0)
    args = dict(arch=EM_ARCH, emitter_arch=e.get('arch', 'patch'), halo=halo, T=T, ch=e['ch'], bf16=1,
                readout=e.get('readout', 'psf'), trunk=e.get('trunk', 'dense'), unet_ch=e.get('unet_ch', UNET_CH), frame_ch=e.get('frame_ch', FRAME_CH),
                unet_norm=e.get('unet_norm', 'pixel'),
                head_ch=e.get('head_ch', 16), head_blocks=e.get('head_blocks', 0), dxy_range=e.get('dxy_range', 0.5),
                z3d=1, plain=1, config=c, detector=os.path.abspath(detector), init=init)
    torch.manual_seed(e['seed'])
    sim = make_sim(c, e['size'], halo)
    det, _ = dmodel.load(detector)
    for p_ in det.parameters(): p_.requires_grad_(False)
    if det.T != T:
        raise ValueError(f'detector window {det.T} does not match config window {T}')
    if args['emitter_arch'] == 'dense_det':
        args['det_ch'] = det.head[-1].in_channels
    if args['readout'] == 'free':
        args.update(w_mr=0., w_slope=0.)
        args.update({k: e[k] for k in ('free_photon_limit', 'free_photon_start') if k in e})
    args.update({k: e[k] for k in ('z_sigma_max', 'z_sigma_start') if k in e})
    head = build_emitter(args, illum=False).to(dev)
    json.dump(args, open(out + '/args.json', 'w'), indent=1)
    if init:
        state = torch.load(init, map_location=dev, weights_only=False)['model']
        if args['readout'] == 'free' and 'free_photon_limit' in state and state['free_photon_limit'].item() != head.free_photon_limit.item():
            raise ValueError('Free intensity range must match the initial checkpoint')
        head.load_state_dict(state)
    col = Template(sim.psf, 0.5 * (sim.p['zr'][0] + sim.p['zr'][1])) if args['readout'] == 'psf' else None
    Hd = hold_batches(sim, 16, 16, 909)
    opt = make_optimizer(head.parameters(), e.get('opt', 'adamw'), e['lr'], e.get('wd'))
    sched = make_scheduler(opt, e, e['steps'])
    log = open(out + '/log.jsonl', 'a'); elog = open(out + '/eval.jsonl', 'a'); t0 = time.time()
    acc = {}; IS, GS = [], []
    monitor = EmitterMonitor(head)
    profile_steps = e.get('profile_steps', 0)
    durations = np.zeros(3)
    bins = [100, 250, 500, 1000, 1500, 2000, np.inf]
    coverage = np.zeros((3,len(bins)-1),dtype=np.int64)
    for step in range(int(bool(c.get('decode_challenge'))), e['steps'] + 1):
        profile = 0 < step <= profile_steps
        if profile:
            torch.cuda.synchronize()
            begin = time.perf_counter()
        batch = sim.scene(e['batch'])
        if profile:
            torch.cuda.synchronize()
            sampled = time.perf_counter()
        if c.get('decode_challenge'):
            q = emitter_inputs(batch, sim, det, col, T, head, halo, all_labels=True, nnw=e.get('nnw', True))
        else:
            q = emitter_inputs(batch, sim, det, col, T, head, halo, nnw=e.get('nnw', True))
        if q is None:
            sched.step(); continue
        if profile:
            torch.cuda.synchronize()
            matched = time.perf_counter()
        o = run_head(head, q)
        loss, rec = loss_terms(o, q['Ig'], q['tx'], q['ty'], q['tz'], q['bgt'], q['m']['nn'], q['wt'], e['w_mr'], e['w_slope'])
        monitor.outputs(o)
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            monitor.grad_norm(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
            opt.step()
        else:
            acc['nonfinite'] = acc.get('nonfinite', 0) + 1
        sched.step()
        if profile:
            torch.cuda.synchronize()
            updated = time.perf_counter()
            durations += [sampled-begin,matched-sampled,updated-matched]
            photons = q['Ig'][:, T//2].detach().cpu().numpy()
            coverage[0] += np.histogram(photons,bins)[0]
            coverage[1] += np.histogram(photons[q['m']['seeded'].cpu().numpy()],bins)[0]
            coverage[2] += np.histogram(photons[q['m']['second_pass'].cpu().numpy()],bins)[0]
        IS.append(o['I'].detach()); GS.append(q['Ig'])
        for k, v in rec.items(): acc[k] = acc.get(k, 0) + v
        acc['_n'] = acc.get('_n', 0) + 1
        if step % 200 == 0 or (c.get('decode_challenge') and step in (1, e['steps'])):
            n_ = acc.pop('_n', 1)
            r = dict(step=step, t=round(time.time() - t0), lr=sched.get_last_lr()[0], slope=mod_slope(torch.cat(IS), torch.cat(GS)),
                     **{k: v / n_ for k, v in acc.items()})
            acc.clear(); IS.clear(); GS.clear()
            r.update(monitor.flush())
            if profile:
                r.update(profile_seconds=durations.tolist(),label_counts=coverage[0].tolist(),seeded_counts=coverage[1].tolist(),second_pass_counts=coverage[2].tolist(),
                         elapsed_seconds=time.time()-t0)
            log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps(r), flush=True)
            check_emitter_divergence(r)
        if step % e['eval_every'] == 0 and step > 0:
            ev = eval_emitter(head, det, sim, col, Hd, T, c['pixel_nm'], halo)
            elog.write(json.dumps(dict(step=step, **ev)) + '\n'); elog.flush(); print('EVAL', step, json.dumps(ev), flush=True)
        if step > 0 and (step % e['ckpt_every'] == 0 or step in e.get('checkpoint_steps', ())):
            ckpt_save(dict(model=head.state_dict(), args=args, step=step), out + f'/ckpt_{step}.pt')
    ckpt_save(dict(model=head.state_dict(), args=args, step=e['steps']), out + '/final.pt')
    if c.get('decode_challenge'):
        sim.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description='trainers of the plain-SMLM networks')
    ap.add_argument('net', choices=('detector', 'emitter'))
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--detector', default='', help='emitter: the trained plain detector')
    ap.add_argument('--init', default='')
    ap.add_argument('--opt', default=None, choices=OPTIMIZERS, help='override of the config optimizer (detector / emitter opt: adamw | lion; '
                    'simcode/util/optim.py; Lion: pass lr / 3 in the config)')
    ap.add_argument('--emitter_arch', choices=('patch', 'dense', 'dense_det'))
    ap.add_argument('--readout', choices=('psf', 'free'))
    ap.add_argument('--trunk', choices=('dense', 'unet1', 'unet2'))
    ap.add_argument('--unet_ch', type=int, nargs=3)
    ap.add_argument('--unet_norm', choices=('pixel', 'batch'))
    ap.add_argument('--frame_ch', type=int)
    ap.add_argument('--norm', choices=('group', 'pixel'), help='detector normalization')
    ap.add_argument('--halo', type=int, help='simulated context on each side of the supervised square')
    ap.add_argument('--size', type=int, help='side of the supervised square')
    ap.add_argument('--ch', type=int, help='emitter trunk width')
    ap.add_argument('--head_ch', type=int, help='dense projection and candidate width')
    ap.add_argument('--head_blocks', type=int, help='candidate residual blocks after the dense conditioning conv')
    ap.add_argument('--steps', type=int, default=None, help='override of the config steps (smoke runs)')
    ap.add_argument('--lr', type=float, help='override of the config lr (peak lr of onecycle, start lr of step)')
    ap.add_argument('--wd', type=float, help='override of the optimizer weight decay (default: simcode/util/optim.WEIGHT_DECAY)')
    ap.add_argument('--sched', choices=SCHEDULES, help='learning-rate schedule (simcode/util/optim.make_scheduler)')
    ap.add_argument('--step_every', type=int, help='step schedule: steps between lr multiplications by gamma')
    ap.add_argument('--batch', type=int, help='training windows per update')
    ap.add_argument('--ckpt_every', type=int, help='updates between checkpoints')
    ap.add_argument('--eval_every', type=int, help='updates between evaluations')
    ap.add_argument('--hold_steps', type=int, help='first step using the reduced learning rate')
    ap.add_argument('--gamma', type=float, help='step schedule: lr factor (default 0.5)')
    a = ap.parse_args(argv)
    c = pconf.load(a.config)
    if a.net == 'detector' and any(v is not None for v in (a.emitter_arch, a.ch, a.head_ch, a.head_blocks, a.trunk, a.unet_ch, a.unet_norm, a.frame_ch, a.readout)):
        ap.error('emitter architecture and width options apply to the emitter')
    if a.net == 'emitter' and a.norm is not None:
        ap.error('--norm applies to the detector')
    if a.net == 'emitter' and a.emitter_arch is None and a.trunk is not None:
        a.emitter_arch = 'dense'
    for key, val in dict(arch=a.emitter_arch, readout=a.readout, trunk=a.trunk, unet_ch=a.unet_ch, unet_norm=a.unet_norm, frame_ch=a.frame_ch, norm=a.norm, halo=a.halo, size=a.size, opt=a.opt,
                         ch=a.ch, head_ch=a.head_ch, head_blocks=a.head_blocks, lr=a.lr, wd=a.wd, sched=a.sched,
                         step_every=a.step_every, hold_steps=a.hold_steps, gamma=a.gamma, batch=a.batch,
                         ckpt_every=a.ckpt_every, eval_every=a.eval_every).items():
        if val is not None:
            c[a.net][key] = val
    if a.steps is not None:
        c[a.net]['steps'] = a.steps
        for key in ('eval_every', 'ckpt_every'):
            c[a.net][key] = min(c[a.net][key], max(1, a.steps))
    if a.net == 'detector':
        train_detector(c, a.out, a.init)
    else:
        if not a.detector: raise SystemExit('--detector is required')
        train_emitter(c, a.out, a.detector, a.init)


if __name__ == '__main__':
    main()
