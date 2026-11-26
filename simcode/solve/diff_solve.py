"""
Differentiable explicit pattern solve (2026-11-26, solve-train pilot): the pipeline's solve (solve_fast.solve_emitters_fast: fringe starts,
non-kinetic + kinetic model, posterior average over the modes, Fisher sigma) as a layer with gradients w.r.t. its inputs (network
intensities I_t, their Cholesky factor L, the prior position r0 / sd sp / coupling Cj, the pattern pt, the brightness noise c and the
covariance scale a).

Method: implicit differentiation at the optimum.
  1. find_modes (no gradients): the existing fast solve (same starts, LM schedule, clamps, kinetic starts, cmult) gives every mode's
     parameters p* (x, y, B, t_on, t_off); the discrete choices (best kinetic start per fringe start, sort order, dedup of the modes,
     which parameters are at a bound) are taken from it and FIXED.
  2. refine (no gradients): a few damped Newton steps on the exact cost of the solve (the cost the solve's LM accepts on: whitened
     intensity residual + prior + log det Sigma(p) - log det Sigma_0, Sigma(p) = a^2 Sigma_net + diag((c [mu(p)]_+)^2) + 1e-6) from p*,
     to the stationary point of that cost (the LM uses the GLS Jacobian that ignores d Sigma / d p, so its end point is close to but
     not exactly a stationary point when c > 0).
  3. implicit step (with gradients): p_out = p_ref - H^-1 g(p_ref; theta) with H = the exact Hessian (autograd, detached) and g the
     gradient of the cost with its graph to theta: value = p_ref (+ one Newton step, ~0), d p_out / d theta = -H^-1 d g / d theta (the
     implicit-function derivative of the argmin). Parameters at a bound (position box, B >= 1, t_on / t_off clamps) or without effect
     (t_on < 0, t_off > T: the on-fraction does not depend on them) are fixed; a mode whose free Hessian block is not positive definite
     keeps p_ref without gradient (counted: 'ill').
  4. per mode: cost Q at p_out (envelope theorem: the cost's total derivative = its partial derivative) and the Fisher sd of the
     solve (GLS Jacobian J^T J incl. the prior, as solve_fast) at p_out; posterior over the modes exactly as solve.model_average
     (w ~ exp(-(Q + penalty) / (2 temp)), dedup fixed) -> r = posterior mean, s_cal = sqrt(s_pm^2 + spread_pm^2) (solve.finish).
"""
import math
import torch
from simcode.solve import pattern as PT
from simcode.solve import solve as SV
from simcode.solve import solve_fast as SF

T = 6
NQ = 5          # q = (x, y, B, t_on, t_off)


# ------------------------------------------------------------------------------------------------ model / cost (dtype generic)
def onfrac(ton, toff, Tn):
    """on-fraction a [n,T] and d a / d t_on, d a / d t_off (as pattern.onfrac, dtype of ton)"""
    fr = torch.arange(Tn, device=ton.device, dtype=ton.dtype)[None]
    a_ = (torch.minimum(toff[:, None], fr + 1) - torch.maximum(ton[:, None], fr)).clamp(0, 1)
    pos = a_ > 0
    d_on = -((ton[:, None] >= fr) & (ton[:, None] < fr + 1) & pos).to(ton.dtype)
    d_off = ((toff[:, None] > fr) & (toff[:, None] <= fr + 1) & pos).to(ton.dtype)
    return a_, d_on, d_off


def model(q, pt, Tn=T):
    """q [N,5] -> mu [N,T] and its Jacobian Jm [N,T,5] (x, y, B, t_on, t_off)"""
    il, dx, dy = PT.illum_at(pt, q[:, 0], q[:, 1])
    a_, d0, d1 = onfrac(q[:, 3], q[:, 4], Tn)
    B = q[:, 2:3]
    mu = B * a_ * il
    return mu, torch.stack([B * a_ * dx, B * a_ * dy, a_ * il, B * il * d0, B * il * d1], -1)


def _chol(S):
    L, info = torch.linalg.cholesky_ex(S)
    return L, info


def cost_terms(q, th, Tn=T):
    """exact solve cost at q [N,5] for the per-mode inputs th (dict: I [N,T], Sig [N,T,T] (already incl. a^2 and the 1e-3), r0, sp [N,2],
    Cj [N,T,2], pt [N,T,5], c (float or [N]), ld0 [N] (log det of Sig)). Returns cost [N], whitened residual rI [N,T], JI [N,T,5],
    rp [N,2] (the GLS quantities of the Fisher matrix)."""
    mu, Jm = model(q, th['pt'], Tn)
    sp = th['sp']
    rp, derivative = SV.prior_terms(q[:, :2] - th['r0'], th['Cj'], SV.prior_whitener(sp))
    Ie = th['I'] + (th['Cj'] * rp[:, None, :]).sum(-1)
    Jm = torch.cat([Jm[..., :2] - derivative, Jm[..., 2:]], -1)
    c = th['c']
    if th['cpos']:
        cc = c if not torch.is_tensor(c) or c.ndim == 0 else c[:, None]
        Sp = th['Sig'] + torch.diag_embed((cc * mu.clamp(min=0)) ** 2 + 1e-6)
        Lp, _ = _chol(Sp)
        ldx = 2 * torch.log(Lp.diagonal(dim1=1, dim2=2).clamp(min=1e-12)).sum(1) - th['ld0']
    else:
        Lp = th['Lc']; ldx = 0.0
    rhs = torch.cat([(Ie - mu)[..., None], Jm], -1)
    W = torch.linalg.solve_triangular(Lp, rhs, upper=False)
    rI, JI = W[..., 0], -W[..., 1:]
    cost = (rI ** 2).sum(1) + (rp ** 2).sum(1) + ldx
    return cost, rI, JI, rp


def fisher_cov(JI, sp, free_cols, exact=False, return_dropped=False):
    """(J^T J)^+ of the solve's free block (x, y, B (, t_on, t_off)) incl. the prior rows, as solve_fast: non-free / identically zero
    columns (t_on / t_off without effect) are zero and the pseudo-inverse drops singular values <= 6 eps_float32 max(s_max, 1) (NOTE: for
    bright emitters this drops the B direction, see RESULT.md; the value is reproduced, the gradient is that of the rank-reduced pinv).
    exact=True: the plain inverse of the kept block (no float32 threshold). -> [N,5,5] (zero rows / columns for non-kept parameters)"""
    Hm = (JI[..., :, None] * JI[..., None, :]).sum(1)
    if sp.ndim == 3:
        W = SV.prior_whitener(sp)
        Hm = Hm + torch.nn.functional.pad(W.mT @ W, (0, 3, 0, 3))
    else:
        isp2 = (1.0 / sp) ** 2
        Hm = Hm + torch.diag_embed(torch.cat([isp2, torch.zeros_like(Hm[:, :3, 0])], 1))
    dg = Hm.diagonal(dim1=1, dim2=2)
    keep = free_cols & (dg > 0)
    km = keep.to(Hm.dtype)
    mm = km[:, :, None] * km[:, None, :]
    Hk0 = Hm * mm
    eye = torch.eye(NQ, device=Hm.device, dtype=Hm.dtype).expand_as(Hm)
    eps6 = 6 * torch.finfo(torch.float32).eps
    w_ = torch.linalg.eigvalsh(Hk0.detach().cpu()).to(Hk0.device)          # small matrices: CPU (batched GPU syevj workspace is huge)
    thr = eps6 * w_.amax(1, keepdim=True).clamp(min=1.0)
    ndrop = (w_ <= thr).sum(1) - (NQ - keep.sum(1))
    safe = (ndrop == 0) | exact
    Lh, info = torch.linalg.cholesky_ex(torch.where(safe[:, None, None], Hk0 + torch.diag_embed(1 - km), eye))
    safe = safe & (info == 0)
    cov = torch.cholesky_inverse(torch.where(safe[:, None, None], Lh, eye)) * mm
    if (~safe).any():
        ub = torch.nonzero(~safe)[:, 0]
        # non-kept diagonal entries filled with distinct values far above the spectrum (no degenerate eigenvalues: finite eigh
        # gradients), removed again after the decomposition
        wmax = w_[ub].amax(1).clamp(min=1.0)
        fill = (1 - km[ub]) * wmax[:, None] * 1e6 * torch.arange(2, NQ + 2, device=Hm.device, dtype=Hm.dtype)[None]
        w2, V = torch.linalg.eigh((Hk0[ub] + torch.diag_embed(fill)).cpu())
        w2, V = w2.to(Hm.device), V.to(Hm.device)
        t2 = eps6 * wmax[:, None]
        wd = w2.detach()
        kw = (wd > t2) & (wd < 1e5 * wmax[:, None])
        iw = torch.where(kw, 1.0 / torch.where(kw, w2, torch.ones_like(w2)), torch.zeros_like(w2))     # no inf in the unused branch's gradient
        cov = cov.index_put((ub,), (V * iw[:, None, :]) @ V.transpose(1, 2))
    return (cov, ndrop) if return_dropped else cov


# ------------------------------------------------------------------------------------------------ inputs
def make_inputs(I, L, r0, sp, Cj, a=1.0, Tn=T):
    """network outputs -> solve inputs as solve.solve_inputs (+ the covariance scale a): Sig = a^2 (L L^T + 1e-3 I), Cj -> a Cj; the
    Cholesky fix of the fast solve (+1e-3 diag where L L^T + 1e-3 is not PD) applied (as a fixed choice)."""
    eye = torch.eye(Tn, device=I.device, dtype=I.dtype)
    Sig = L @ L.transpose(1, 2) + 1e-3 * eye
    if torch.is_tensor(a) or float(a) != 1.0:                                  # a may be a tensor (gradient w.r.t. a)
        Sig = (a * a) * Sig; Cj = a * Cj
    _, info = _chol(Sig.detach())
    bad = info != 0
    if bad.any():
        Sig = torch.where(bad[:, None, None], Sig + 1e-3 * torch.diag_embed(Sig.diagonal(dim1=1, dim2=2)), Sig)
    return I, Sig, r0, sp, Cj


# ------------------------------------------------------------------------------------------------ 1. modes (existing solve)
@torch.no_grad()
def find_modes(I, Sig, r0, sp, pt, Cj, box=1.5, cmult=0.0, nf=1, kin='average', iters=30, temp=1.0, dedup=0.15, compile='off'):
    """run the existing fast solve (float32) and return the mode structure: P [n,M,6] (x, y, B, B, t_on, t_off), st [n,M,2] (start),
    kinetic [M] (bool), pen [M], dup [n,M] (bool; mode weight 0), nll [n,M] (the solve's cost), ref = the existing solve's posterior
    (solve.model_average output + solve.finish fields r, s_cal). Modes ordered per model by the solve's cost (model_average order)."""
    f = lambda t: t.float()
    I, Sig, r0, sp, pt, Cj = map(f, (I, Sig, r0, sp, pt, Cj))
    dr = SV.start_offsets(pt, r0, [r0], nf)
    kw = dict(iters=iters, box=box, cmult=cmult, compile=compile)
    o0 = SF.pattern_solve_all_fast(I, Sig, r0, sp, pt, dr, Cj, kinetics=False, **kw) if kin != 'kinetic' else None
    o1 = SF.pattern_solve_all_fast(I, Sig, r0, sp, pt, dr, Cj, kinetics=True, **kw) if kin != 'none' else None
    models = SV.kin_models(kin, o0, o1)
    ref = SV.model_average(models, temp=temp, dedup=dedup)
    ref['s_cal'] = (ref['s_pm'] ** 2 + ref['spread_pm'] ** 2).sqrt(); ref['r_pm_'] = ref['r_pm']
    st0 = r0[:, None] + dr
    P, ST, KN, PEN, DUP, NLL = [], [], [], [], [], []
    for o, pen, kinetic in models:
        q_, order = o['nll'].sort(1)
        n, H = q_.shape
        g = lambda v: v.gather(1, order[..., None].expand(-1, -1, v.shape[-1]))
        r_ = g(o['r'])
        Dm = ((r_[:, :, None] - r_[:, None, :]) ** 2).sum(-1).sqrt()
        lower = torch.tril(torch.ones(H, H, device=I.device, dtype=torch.bool), -1)
        DUP.append(((Dm < dedup) & lower[None]).any(2) | ~torch.isfinite(q_))
        P.append(g(o['p'])); ST.append(g(st0)); NLL.append(q_)
        KN += [kinetic] * H; PEN += [pen] * H
    cat = lambda v: torch.cat(v, 1)
    return dict(P=cat(P), st=cat(ST), dup=cat(DUP), nll=cat(NLL), kinetic=torch.tensor(KN, device=I.device), pen=torch.tensor(PEN, device=I.device),
                box=float(box), temp=float(temp), ref=ref)


# ------------------------------------------------------------------------------------------------ 2.-4. differentiable layer
def _expand(x, M):
    return x.repeat_interleave(M, 0)


def _theta(I, Sig, r0, sp, pt, Cj, c, M):
    """per-mode inputs (rows of every input repeated M times)"""
    Lc, _ = _chol(Sig)
    ld0 = 2 * torch.log(Lc.diagonal(dim1=1, dim2=2).clamp(min=1e-12)).sum(1)
    cpos = (float(c.max()) if torch.is_tensor(c) else float(c)) > 0
    th = dict(I=I, Sig=Sig, r0=r0, sp=sp, pt=pt, Cj=Cj, Lc=Lc, ld0=ld0)
    th = {k: _expand(v, M) for k, v in th.items()}
    th['c'] = _expand(c, M) if torch.is_tensor(c) and c.ndim > 0 else c
    th['cpos'] = cpos
    return th


def _detach(th):
    return {k: (v.detach() if torch.is_tensor(v) else v) for k, v in th.items()}


def _grad_hess(q, th):
    """cost, gradient [N,5] (graph to th and q) and exact Hessian [N,5,5] (detached) at q (leaf with requires_grad)"""
    cost = cost_terms(q, th)[0]
    g = torch.autograd.grad(cost.sum(), q, create_graph=True)[0]
    H = torch.stack([torch.autograd.grad(g[:, k].sum(), q, retain_graph=True, allow_unused=True)[0] if g.requires_grad else torch.zeros_like(q)
                     for k in range(NQ)], 1)
    return cost, g, torch.nan_to_num(H.detach())


def _bounds(st, box, q0=None, Tn=T):
    """box / clamp bounds of the solve; with q0: t_on / t_off also bounded to their current linear piece of the on-fraction
    [floor(t), floor(t) + 1] (the cost is piecewise smooth in t_on / t_off with kinks at the frame boundaries: the refinement stays in the
    piece, an optimum on a piece boundary is an active (kink) constraint)"""
    lo = torch.cat([st - box, torch.full_like(st[:, :1], 1.0), torch.full_like(st[:, :1], -1.0), torch.full_like(st[:, :1], -1.0)], 1)
    hi = torch.cat([st + box, torch.full_like(st[:, :1], float('inf')), torch.full_like(st[:, :1], Tn - 0.25), torch.full_like(st[:, :1], Tn + 1.0)], 1)
    if q0 is not None:
        fl = q0[:, 3:].floor()
        lo = torch.cat([lo[:, :3], torch.maximum(lo[:, 3:], fl)], 1)
        hi = torch.cat([hi[:, :3], torch.minimum(hi[:, 3:], fl + 1)], 1)
    return lo, hi


def _project(q, lo, hi):
    q = torch.maximum(torch.minimum(q, hi), lo)
    ton = torch.minimum(q[:, 3], hi[:, 4] - 0.25)
    toff = torch.maximum(q[:, 4], ton + 0.25)
    return torch.cat([q[:, :3], ton[:, None], toff[:, None]], 1)


def _free_mask(q, kinetic, lo, hi, Tn=T, tol=1e-5):
    """free parameters: x, y, B unless at a bound; t_on / t_off of kinetic modes unless at a bound or without effect"""
    at = (q - lo < tol) | (hi - q < tol)
    _, d0, d1 = onfrac(q[:, 3], q[:, 4], Tn)
    eff = torch.stack([torch.ones_like(q[:, 0], dtype=torch.bool)] * 3 + [(d0 != 0).any(1), (d1 != 0).any(1)], 1)
    kin = torch.stack([torch.ones_like(kinetic)] * 3 + [kinetic, kinetic], 1)
    gap = (q[:, 4] - q[:, 3] - 0.25).abs() < tol                                # t_off = t_on + 0.25 constraint active
    # t_on / t_off exactly on a frame boundary: a kink of the piecewise-linear on-fraction; an optimum there is held by the kink (the LM
    # ends there often: kinetics_init starts at boundaries) -> an active constraint, fixed
    kink = torch.zeros_like(at)
    kink[:, 3:] = (q[:, 3:] - q[:, 3:].round()).abs() < tol
    fr = ~at & eff & kin & ~kink
    fr[:, 3] &= ~gap; fr[:, 4] &= ~gap
    return fr


def _masked_solve(H, g, fr):
    """solve H_ff d_f = g_f on the free set (identity elsewhere); ok = the free block is PD"""
    fm = fr.to(H.dtype)
    Hf = H * fm[:, :, None] * fm[:, None, :] + torch.diag_embed(1 - fm)
    Lh, info = torch.linalg.cholesky_ex(Hf)
    ok = (info == 0) & torch.isfinite(Hf).all(2).all(1)
    Lh = torch.where(ok[:, None, None], Lh, torch.eye(NQ, device=H.device, dtype=H.dtype).expand_as(Lh))
    d = torch.cholesky_solve((g * fm)[..., None], Lh)[..., 0] * fm
    return d, ok


def refine(q, th, kinetic, lo, hi, steps=3, Tn=T):
    """damped Newton on the exact cost (no gradients w.r.t. th); a step (halved up to 5 times) is taken only if the cost decreases."""
    thd = _detach(th)
    q = q.detach().clone()
    for _ in range(steps):
        qq = q.clone().requires_grad_(True)
        with torch.enable_grad():
            cost, g, H = _grad_hess(qq, thd)
        g = g.detach(); cost = cost.detach()
        fr = _free_mask(q, kinetic, lo, hi, Tn)
        d, ok = _masked_solve(H, g, fr)
        # projected Newton: free parameters whose full step leaves their bounds are snapped to that bound and fixed, the Newton
        # step is recomputed for the others (Hessian / gradient at q; the line search below accepts only a cost decrease)
        qt = q - d
        viol = fr & ((qt < lo) | (qt > hi))
        qs = q.clone()
        if viol.any():
            qs = torch.where(viol & (qt < lo), lo, torch.where(viol & (qt > hi), hi, q))
            d2, ok2 = _masked_solve(H, g + (H @ (qs - q)[..., None])[..., 0], fr & ~viol)
            d = torch.where(viol.any(1, keepdim=True), d2, d); ok = torch.where(viol.any(1), ok2, ok)
        acc = torch.zeros_like(ok)
        step = torch.ones_like(cost)
        for _h in range(12):
            qn = _project(qs - step[:, None] * d, lo, hi)
            with torch.no_grad():
                cn = cost_terms(qn, thd, Tn)[0]
            good = ok & ~acc & torch.isfinite(cn) & (cn <= cost)
            q = torch.where(good[:, None], qn, q); acc |= good
            step = step * 0.5
    return q


def solve_layer(I, L, r0, sp, pt, Cj, modes, c=0.0, a=1.0, newton=0, value='solve', max_step=0.5, Tn=T, exact_step=False):
    """differentiable solve (module doc) on the mode structure `modes` (find_modes on the same inputs, detached). Inputs may be float64.
    value 'solve' (default): the forward values are exactly the existing solve's (each mode at its LM end point p*), the gradient is the
      implicit-function derivative at p* (exact Hessian there); modes whose remaining Newton step exceeds max_step x their Fisher sd
      (not converged by the solve's 30 LM iterations) get no position gradient (counted in 'unconv').
    exact_step=True: take one cost-decreasing projected exact-Hessian step at the LM endpoint before implicit differentiation.
    value 'refined': `newton` damped Newton steps on the exact cost from p* first, then the implicit step (value = the stationary point;
      the reference of the finite-difference gradient check).
    Returns dict r [n,2] (posterior mean), s_cal [n,2], s_pm, spread_pm, R [n,M,2], S [n,M,2], w [n,M], Q [n,M], ill [n,M] (free Hessian
    block not PD: no gradient), unconv [n,M], step [n,M] (Newton step / sd), q [n,M,5], r_map."""
    if value not in ('solve', 'refined'): raise ValueError(f"value {value!r}: 'solve' or 'refined'")
    I, Sig, r0, sp, Cj = make_inputs(I, L, r0, sp, Cj, a, Tn)
    n = I.shape[0]; M = modes['P'].shape[1]; dt = I.dtype
    if not torch.is_tensor(c): c = torch.tensor(float(c), device=I.device, dtype=dt)
    th = _theta(I, Sig, r0, sp, pt, Cj, c, M)
    P = modes['P'].to(dt).reshape(n * M, 6)
    invalid = ~torch.isfinite(P).all(1)
    P = torch.where(invalid[:, None], torch.zeros_like(P), P)
    q0 = torch.cat([P[:, :3], P[:, 4:6]], 1)
    kinetic = modes['kinetic'][None].expand(n, M).reshape(-1)
    lo, hi = _bounds(modes['st'].to(dt).reshape(n * M, 2), modes['box'], q0, Tn)
    if exact_step and value != 'solve':
        raise ValueError("exact_step requires value='solve'")
    steps = newton if value == 'refined' else int(exact_step)
    q_ref = refine(q0, th, kinetic, lo, hi, steps, Tn) if steps else q0
    fr = _free_mask(q_ref, kinetic, lo, hi, Tn)
    # implicit step: delta = -H^-1 g(q_ref; theta) (H detached): d delta / d theta = the implicit derivative of the argmin
    qq = q_ref.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        _, g, H = _grad_hess(qq, th)
    d, ok = _masked_solve(H, g, fr)
    free_cols = torch.stack([torch.ones_like(kinetic)] * 3 + [kinetic, kinetic], 1)
    with torch.no_grad():
        JI0 = cost_terms(q_ref, _detach(th), Tn)[2]
        S0 = fisher_cov(JI0, th['sp'].detach(), free_cols).diagonal(dim1=1, dim2=2)[:, :2].clamp(min=1e-20).sqrt()
        step = (d.detach()[:, :2].abs() / S0).amax(1)
    if value == 'solve':
        unconv = ok & ~(step <= max_step)
        use = ok & ~unconv
        delta = torch.where(use[:, None], -d, torch.zeros_like(d))
        q_out = q_ref + (delta - delta.detach())
    else:
        unconv = torch.zeros_like(ok)
        q_out = _project(q_ref - torch.where(ok[:, None], d, torch.zeros_like(d)), lo, hi)
    # mode cost and Fisher sd at q_out (values: at q_ref for 'solve')
    cost, rI, JI, rp = cost_terms(q_out, th, Tn)
    cov = fisher_cov(JI, th['sp'], free_cols)
    S = cov.diagonal(dim1=1, dim2=2)[:, :2].clamp(min=1e-20).sqrt()
    R = q_out[:, :2].view(n, M, 2); S = S.view(n, M, 2); Q = cost.view(n, M)
    Qp = Q + modes['pen'].to(dt)[None]
    dup = modes['dup'] | invalid.view(n, M) | ~torch.isfinite(Qp.detach())
    valid = (~dup).any(1)
    q0m = Qp.detach().masked_fill(dup, float('inf')).min(1, keepdim=True).values
    logit = torch.where(dup, torch.full_like(Qp, -float('inf')), -(Qp - q0m) / (2 * modes['temp']))
    w = torch.softmax(torch.where(valid[:, None], logit, 0.), 1).masked_fill(dup, 0.)
    positions = torch.where(dup[..., None], torch.zeros_like(R), R)
    sigmas = torch.where(dup[..., None], torch.zeros_like(S), S)
    r_pm = (w[..., None] * positions).sum(1)
    s2 = (w[..., None] * sigmas ** 2).sum(1)
    sp2 = (w[..., None] * (positions - r_pm[:, None]) ** 2).sum(1)
    s_cal = (s2 + sp2).clamp(min=1e-20).sqrt()
    bm = Qp.detach().masked_fill(dup, float('inf')).argmin(1)
    return dict(valid=valid, r=r_pm, s_cal=s_cal, s_pm=s2.sqrt(), spread_pm=sp2.clamp(min=0).sqrt(), R=R, S=S, w=w, Q=Q, ill=(~ok).view(n, M),
                unconv=unconv.view(n, M), step=step.view(n, M), q=q_out.view(n, M, NQ), r_map=R[torch.arange(n, device=R.device), bm], dup=dup)


def position_nll(r, s, r_true):
    """Gaussian NLL of the true position under N(r, diag(s^2)) per detection (constant dropped): sum_xy 0.5 z^2 + log s"""
    z = (r - r_true) / s
    return (0.5 * z ** 2 + torch.log(s)).sum(1), z
