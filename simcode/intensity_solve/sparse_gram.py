"""Exact sparse-patch normal equations and model scatter for JointIntensityFit & JointIntensitySolve.

Avoids allocating dense [B, T, N, H*W] arrays (which are >95% zeros on large FOVs like 120x120)
and replaces dense O(B*T*N^2*H*W) einsums with exact O(n*T*S^2 + npairs*T*S^2) patch operations,
producing bit-equivalent (to float32 ~1e-5) normal matrices A, RHS r, and model images mu.
geometry() holds the parts that depend only on the stamps (valid mask, clipped stamps, the emitter-poly patches, the overlap pairs
and their gathered partner stamps): computed once per batch and passed to every sparse_gram call of that batch (the IRLS iterations of
the pass-0 fit, the learned solve and its sandwich covariance); the results are the same bits as without it (2026-11-29, PERF item 9).
"""
import torch
from simcode.layers.blocks import extract_patches


def scatter_add_stamps(bg, g, b, cx, cy, u_e, H, W):
    """Compute mu = bg + sum_j u_{j,t} * g_{j,t} without dense [B, T, N, HW] design matrix.
    bg: [B, T, HW], g: [n, Tg(1 or T), S, S], b/cx/cy: [n], u_e: [n, T] -> [B, T, HW]."""
    Bn, Tf, HW = bg.shape
    n = len(b)
    if n == 0:
        return bg.clone()
    S = g.shape[-1]
    dev, dt = bg.device, bg.dtype
    o = torch.arange(S, device=dev) - S // 2
    py = cy[:, None] + o[None]                                           # [n, S]
    px = cx[:, None] + o[None]                                           # [n, S]
    valid = ((py >= 0) & (py < H))[:, :, None] & ((px >= 0) & (px < W))[:, None, :]
    flat_idx = (b[:, None, None] * HW
                + py.clamp(0, H - 1)[:, :, None] * W
                + px.clamp(0, W - 1)[:, None, :]).reshape(-1)            # [n*S*S]
    g_exp = g.to(dt).expand(n, Tf, S, S)
    contrib = (u_e[:, :, None, None] * g_exp * valid[:, None].to(dt)).permute(0, 2, 3, 1).reshape(-1, Tf)
    mu_flat = bg.permute(0, 2, 1).contiguous().reshape(Bn * HW, Tf)
    mu_flat.index_add_(0, flat_idx, contrib)
    return mu_flat.reshape(Bn, HW, Tf).permute(0, 2, 1).contiguous()


def _overlap_pairs_s(b, cx, cy, S):
    n = len(b)
    if n < 2:
        e = torch.empty(0, dtype=torch.long, device=b.device)
        return e, e
    same = (b[:, None] == b[None, :])
    near = ((cx[:, None] - cx[None, :]).abs() < S) & ((cy[:, None] - cy[None, :]).abs() < S)
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=b.device), diagonal=1)
    return torch.nonzero(same & near & upper, as_tuple=True)


def geometry(g, b, cx, cy, Tf, H, W, dt=torch.float32, chunk=4096, pairs=None):
    """the w- and resid-independent parts of sparse_gram for the stamps g [n, Tg, S, S] at (b, cx, cy) (module doc)"""
    dev = g.device
    n = len(b)
    S = g.shape[-1]
    G = dict(n=n, S=S, Tf=Tf, H=H, W=W, dt=dt, chunk=chunk, Pk_p={})
    if n == 0:
        return G
    o = torch.arange(S, device=dev) - S // 2
    py = cy[:, None] + o[None]
    px = cx[:, None] + o[None]
    valid = (((py >= 0) & (py < H))[:, :, None] & ((px >= 0) & (px < W))[:, None, :]).to(dt)   # [n, S, S]
    G.update(py=py, px=px, valid=valid, g_exp=g.to(dt).expand(n, Tf, S, S) * valid[:, None])    # [n, T, S, S]
    pi, pj = _overlap_pairs_s(b, cx, cy, S) if pairs is None else pairs
    G.update(pi=pi, pj=pj, gj=[])
    npairs = len(pi)
    if npairs > 0:
        S2 = S * S
        gf = G['g_exp'].reshape(n, Tf, S2)
        gf_pad = torch.cat([gf, torch.zeros(n, Tf, 1, device=dev, dtype=dt)], dim=2)
        u = torch.arange(S, device=dev)
        dx = cx[pj] - cx[pi]
        dy = cy[pj] - cy[pi]
        for s in range(0, npairs, chunk):
            e = min(s + chunk, npairs)
            jj = pj[s:e]
            yj = u[None, :] - dy[s:e, None]
            xj = u[None, :] - dx[s:e, None]
            inb = ((yj >= 0) & (yj < S))[:, :, None] & ((xj >= 0) & (xj < S))[:, None, :]
            idx = torch.where(inb, yj[:, :, None] * S + xj[:, None, :], S2).reshape(e - s, S2)
            G['gj'].append(gf_pad[jj].gather(2, idx[:, None, :].expand(-1, Tf, -1)))
    return G


def _pk_patches(G, Pk):
    """the poly basis Pk [K, HW] on the stamp patches [n, K, S, S] (cached in G per K)"""
    K = Pk.shape[0]
    if K not in G['Pk_p']:
        H, W = G['H'], G['W']
        Pk_img = Pk.reshape(1, K, H, W)
        py_c = G['py'].clamp(0, H - 1); px_c = G['px'].clamp(0, W - 1)
        # Gather Pk on [n, K, S, S]: Pk_img[0, :, py_c[:, :, None], px_c[:, None, :]] -> [K, n, S, S] -> [n, K, S, S]
        G['Pk_p'][K] = Pk_img[0, :, py_c[:, :, None], px_c[:, None, :]].permute(1, 0, 2, 3)
    return G['Pk_p'][K]


def sparse_gram(g, b, slot, cx, cy, Bn, N, w, resid, Pk, H, W, chunk=4096, pairs=None, geom=None):
    """Exact normal matrix A [Bn, T, N+K, N+K] and RHS r [Bn, T, N+K] (or None if resid is None).
    g: [n, Tg(1 or T), S, S], w: [Bn, T, HW], resid: [Bn, T, HW] or None, Pk: [K, HW]; geom: geometry() of these stamps (computed
    here when None)."""
    dev, dt = w.device, w.dtype
    Tf = w.shape[1]
    K = Pk.shape[0]
    n = len(b)
    A = torch.zeros(Bn, Tf, N + K, N + K, device=dev, dtype=dt)
    r = torch.zeros(Bn, Tf, N + K, device=dev, dtype=dt) if resid is not None else None
    w_img = w.reshape(Bn, Tf, H, W)

    # Poly-poly block [Bn, T, K, K] and poly RHS [Bn, T, K]
    if K > 0:
        Pw = Pk[None, None] * w[:, :, None]                              # [Bn, T, K, HW]
        A[:, :, N:, N:] = torch.einsum('btkq,lq->btkl', Pw, Pk)
        if r is not None:
            r[:, :, N:] = torch.einsum('btkq,btq->btk', Pw, resid)

    if n == 0:
        return A, r

    if geom is None:
        geom = geometry(g, b, cx, cy, Tf, H, W, dt, chunk, pairs)
    S = geom['S']
    valid, g_exp = geom['valid'], geom['g_exp']                         # [n, S, S], [n, T, S, S]

    # Extract per-emitter weight patches Wp [n, T, S, S]
    Wp = extract_patches(w_img, b, cy, cx, S) * valid[:, None]
    gw = g_exp * Wp                                                      # [n, T, S, S]

    # Diagonal A_ii [n, T]
    diag_e = (gw * g_exp).sum((2, 3))
    A[b, :, slot, slot] = diag_e

    # Emitter RHS [n, T]
    if r is not None:
        rp = extract_patches(resid.reshape(Bn, Tf, H, W), b, cy, cx, S)
        r[b, :, slot] = (gw * rp).sum((2, 3))

    # Emitter-poly cross block A_ec [n, T, K]
    if K > 0:
        Aec = torch.einsum('ntpq,nkpq->ntk', gw, _pk_patches(geom, Pk))
        A[b, :, slot, N:] = Aec
        A[b, :, N:, slot] = Aec

    # Off-diagonal emitter-emitter pairs (vectorized zero-padded gather + dot)
    pi, pj = geom['pi'], geom['pj']
    npairs = len(pi)
    if npairs > 0:
        S2 = S * S
        gw_f = gw.reshape(n, Tf, S2)
        vals = torch.empty(npairs, Tf, device=dev, dtype=dt)
        for c, s in enumerate(range(0, npairs, geom['chunk'])):
            e = min(s + geom['chunk'], npairs)
            vals[s:e] = (gw_f[pi[s:e]] * geom['gj'][c]).sum(2)
        pb = b[pi]; si = slot[pi]; sj = slot[pj]
        A[pb, :, si, sj] = vals
        A[pb, :, sj, si] = vals

    return A, r
