"""
Learned convergence of the pattern solve's LM (2026-11-26, solve-train pilot, extra experiment): the fast solve's LM iteration
(solve_fast: same model, start values, clamps, accept / reject rule and lambda update) with a few learnable parameters, trained by
UNROLLED differentiation through K iterations with the loss = the solve's own cost after K iterations (no ground truth: the solve stays
the MAP estimator, only its convergence changes).

Parameters (all zero = the fast solve exactly):
  a [K]      per-iteration log factor of the damping: lambda_eff,k = lambda_k e^{a_k} (lambda_k the adaptive LM lambda)
  s [5]      per-parameter log step scaling (x, y, B, t_on, t_off) of the LM step
The accept / reject decision and the lambda update are discrete (no gradient); the gradient flows through the accepted steps.
"""
import torch
from torch import nn
from simcode.solve import pattern as C
from simcode.solve import solve_fast as SF
from simcode.solve import solve as SV


class LearnedLM(nn.Module):
    def __init__(self, K=30):
        super().__init__()
        self.K = int(K)
        self.a = nn.Parameter(torch.zeros(self.K))
        self.s = nn.Parameter(torch.zeros(5))

    def setup(self, I, Sig, r0, sp, pt, Cj, dr, kinetics=True, box=1.5, cmult=0.0, kin_starts=((0.0, 0.0), (-0.6, 0.6), None)):
        """the LM rows and start values exactly as solve_fast.pattern_solve_all_fast"""
        n, Tn = I.shape; dev = I.device
        H = dr.shape[1]
        ks = list(kin_starts) if kinetics else [None]
        nk = len(ks); ns = H * nk
        Lc, info = torch.linalg.cholesky_ex(Sig)
        if (info != 0).any():
            Sig = torch.where((info != 0)[:, None, None], Sig + 1e-3 * torch.diag_embed(Sig.diagonal(dim1=1, dim2=2)), Sig)
            Lc, _ = torch.linalg.cholesky_ex(Sig)
        rows = torch.arange(n * ns, device=dev)
        ri = rows // ns; hk = rows % ns; hi_ = hk // nk; kidx = hk % nk
        M = len(rows)
        st = (r0[:, None] + dr)[ri, hi_]
        Ir, r0r, spr, ptr, Cr = I[ri], r0[ri], sp[ri], pt[ri], Cj[ri]
        if cmult > 0:
            Sigr = Sig[ri]; ld0 = (2 * torch.log(Lc.diagonal(dim1=1, dim2=2).clamp(min=1e-12)).sum(1))[ri]; Lfix = None
        else:
            Sigr = ld0 = None
            Lfix = torch.linalg.solve_triangular(Lc, torch.eye(Tn, device=dev).expand(n, Tn, Tn), upper=False)[ri]
        il0 = C.illum_at(ptr, st[:, 0], st[:, 1])[0]
        B0, ton0, toff0 = C.kinetics_init(Ir, il0, Tn)
        if not kinetics:
            ton = torch.full((M,), -1.0, device=dev); toff = torch.full((M,), Tn + 1.0, device=dev)
        else:
            ton = torch.zeros(M, device=dev); toff = torch.zeros(M, device=dev)
            for j, k_ in enumerate(ks):
                m_ = kidx == j
                if k_ is None:
                    ton = torch.where(m_, torch.full_like(ton, -0.5), ton); toff = torch.where(m_, torch.full_like(toff, Tn + 0.5), toff)
                else:
                    ton = torch.where(m_, ton0 + k_[0], ton); toff = torch.where(m_, toff0 + k_[1], toff)
        p = torch.cat([st, B0[:, None], B0[:, None], ton[:, None], toff[:, None]], 1)
        lo_xy, hi_xy = st - box, st + box
        p = SF._clamp(p, lo_xy, hi_xy, Tn)
        return dict(p=p, cc=[ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, lo_xy, hi_xy], cmult=float(cmult), kin=bool(kinetics), Tn=Tn,
                    n=n, H=H, nk=nk)

    def forward(self, S, K=None, learned=True, trace=False):
        """run K iterations from the setup S -> (p [M,6], cost [M]) (differentiable w.r.t. a, s through the accepted steps)"""
        K = self.K if K is None else int(K)
        ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, lo_xy, hi_xy = S['cc']
        cm, kin, Tn = S['cmult'], S['kin'], S['Tn']
        p = S['p']
        rI, JI, rp, cost = SF._eval(p, ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, cm, kin, Tn)
        lam = torch.full((len(p),), 1e-2, device=p.device)
        tr = []
        sc = torch.exp(self.s) if learned else torch.ones(5, device=p.device)
        scf = torch.cat([sc[:3], sc[3:]]) if kin else sc[:3]
        for k in range(K):
            Hm, gr = SF._normal(JI, rI, rp, spr)
            le = lam * (torch.exp(self.a[min(k, self.K - 1)]) if learned else 1.0)
            Hd = Hm + torch.diag_embed(le[:, None] * Hm.diagonal(dim1=1, dim2=2) + 1e-9)
            dpf = -torch.nan_to_num(torch.linalg.solve_ex(Hd, gr[..., None])[0][..., 0]) * scf
            z = torch.zeros_like(dpf[:, :1])
            dp = torch.cat([dpf[:, :3], z, dpf[:, 3:]] if kin else [dpf, z, z, z], 1)
            pn = SF._clamp(p + dp, lo_xy, hi_xy, Tn)
            rIn, JIn, rpn, cn = SF._eval(pn, ptr, Ir, r0r, spr, Cr, Lfix, Sigr, ld0, cm, kin, Tn)
            acc = (cn < cost).detach()
            p = torch.where(acc[:, None], pn, p); rI = torch.where(acc[:, None], rIn, rI)
            JI = torch.where(acc[:, None, None], JIn, JI); rp = torch.where(acc[:, None], rpn, rp)
            cost = torch.where(acc, cn, cost)
            lam = torch.where(acc, lam / 3, lam * 4).clamp(1e-7, 1e7).detach()
            if trace: tr.append((p, cost))
        return (p, cost, tr) if trace else (p, cost)


def solve_all(lm, I, Sig, r0, sp, pt, Cj, dr, kinetics, K, box=1.5, cmult=0.0, learned=True):
    """pattern_solve_all_fast's per-start outputs (r, nll, p, mu-free) with the (learned) LM: best kinetic start per fringe start"""
    S = lm.setup(I, Sig, r0, sp, pt, Cj, dr, kinetics, box, cmult)
    p, cost = lm(S, K, learned)
    n, H, nk = S['n'], S['H'], S['nk']
    costF = torch.nan_to_num(cost, nan=1e30).view(n, H, nk)
    cf, kb = costF.min(2)
    ar = torch.arange(n, device=I.device)[:, None]; hh = torch.arange(H, device=I.device)[None]
    P_ = p.view(n, H * nk, 6)[ar, hh * nk + kb]
    return dict(r=P_[..., :2], nll=cf, p=P_, s=torch.zeros_like(P_[..., :2]), mu=torch.zeros(n, H, S['Tn'], device=I.device),
                dof=torch.full((n,), float(S['Tn'] + 2 - (5 if kinetics else 3)), device=I.device)), (S, p, cost)
