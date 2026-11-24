"""Detection rules on toy grids with known pairs (simcode.v1net.decode_rules)."""
import pytest
import torch

from simcode.v1net import decode_rules as DR


def grid(spec, H=10, W=10, s=0.05, sz=0.05):
    """spec: list of (ix, iy, p, x, y, z, N) per-pixel predictions."""
    G = {k: torch.zeros(1, H, W) for k in ['p', 'x', 'y', 'z', 'sx', 'sy', 'sz', 'N', 'sN', 'bg']}
    for iy in range(H):
        for ix in range(W):
            G['x'][0, iy, ix], G['y'][0, iy, ix] = ix, iy
    for k in ('sx', 'sy'): G[k] += s
    G['sz'] += sz; G['sN'] += 10.
    for ix, iy, p, x, y, z, N in spec:
        G['p'][0, iy, ix] = p; G['x'][0, iy, ix] = x; G['y'][0, iy, ix] = y; G['z'][0, iy, ix] = z; G['N'][0, iy, ix] = N
    return G


PAIR = [(3, 4, 0.7, 3.0, 4.0, 0., 1000), (2, 4, 0.3, 3.0, 4.0, 0., 1000),       # emitter A at x = 3
        (4, 4, 0.6, 4.0, 4.0, 0., 500), (5, 4, 0.35, 4.0, 4.0, 0., 500)]         # emitter B at x = 4, the adjacent pixel


def test_nms_kills_adjacent_pair():
    r = DR.nms(grid(PAIR), 0.05)
    assert len(r['p']) == 1


@pytest.mark.parametrize('rule', ['merge', 'merge_soft'])
def test_merge_keeps_pair(rule):
    r = DR.detect(grid(PAIR), rule, p_min=0.5)
    assert len(r['p']) == 2
    o = torch.argsort(r['x'])
    assert torch.allclose(r['x'][o], torch.tensor([3., 4.]), atol=1e-4)
    assert torch.allclose(r['N'][o], torch.tensor([1000., 500.]), atol=1e-2)
    assert torch.all(r['p'] >= 0.9)                     # 0.7 + 0.3, 0.6 + 0.35


@pytest.mark.parametrize('rule', ['merge', 'merge_soft'])
def test_merge_single_emitter_spread(rule):
    G = grid([(3, 4, 0.5, 3.1, 4.0, 0.1, 800), (4, 4, 0.3, 3.1, 4.05, 0.1, 800), (2, 4, 0.2, 3.1, 3.95, 0.1, 800)])
    r = DR.detect(G, rule, p_min=0.5)
    assert len(r['p']) == 1 and abs(float(r['x'][0]) - 3.1) < 1e-4 and abs(float(r['p'][0]) - 1.0) < 1e-5


def test_z_gate_separates():
    G = grid([(3, 4, 0.9, 3.0, 4.0, -0.3, 1000), (4, 4, 0.9, 3.2, 4.0, 0.3, 1000)])
    assert len(DR.merge(G, p_min=0.5)['p']) == 2
    G['z'][0, 4, 4] = -0.25
    assert len(DR.merge(G, p_min=0.5)['p']) == 1


def test_soft_splits_mass():
    # a middle pixel with p 0.5 lies between two emitters (0.9 px apart in the soft zone): hard gives it to one seed, soft splits it
    G = grid([(2, 4, 0.9, 2.0, 4.0, 0., 1000), (3, 4, 0.5, 2.5, 4.0, 0., 1000), (4, 4, 0.9, 3.0, 4.0, 0., 1000)], s=0.0)
    h = DR.merge(G, r0=0.55, k=0., p_min=0.1); s = DR.merge_soft(G, r0=0.55, k=0., p_min=0.1)
    assert len(h['p']) == 2 and len(s['p']) == 2
    # mass conserved by the soft rule before clamping: 0.9 + 0.9 + 0.5 split in two shares
    assert torch.allclose(s['p'], torch.ones(2), atol=1e-5)


def test_deterministic_and_batch_independent():
    G = grid(PAIR)
    G2 = {k: torch.cat([v, v]) for k, v in G.items()}
    a = DR.merge_soft(G2, p_min=0.5)
    b = DR.merge_soft(G2, p_min=0.5)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (a['b'] == 0).sum() == (a['b'] == 1).sum() == 2


def test_extra_merged():
    G = grid(PAIR)
    G['extra'] = torch.stack([G['N'], 2*G['N']]); G['sextra'] = torch.ones(2, 1, 10, 10)
    r = DR.merge(G, p_min=0.5)
    o = torch.argsort(r['x'])
    assert torch.allclose(r['extra'][o][:, 1], torch.tensor([2000., 1000.]), atol=1e-2)


def test_merge2_fragments_and_pairs():
    # fragments of one emitter 0.7 px apart (masses 0.5 + 0.4): level 2 merges; two full emitters 0.7 px apart (0.9 + 0.9): stays two
    G = grid([(3, 4, 0.5, 3.0, 4.0, 0., 1000), (4, 4, 0.4, 3.7, 4.0, 0., 1000)])
    assert len(DR.merge(G, r0=0.3, k=0., p_min=0.1)['p']) == 2
    r = DR.merge2(G, r0=0.3, k=0., r2=1.0, k2=0., p_min=0.1)
    assert len(r['p']) == 1 and abs(float(r['p'][0]) - 0.9) < 1e-5
    G = grid([(3, 4, 0.9, 3.0, 4.0, 0., 1000), (4, 4, 0.9, 3.7, 4.0, 0., 1000)])
    assert len(DR.merge2(G, r0=0.3, k=0., r2=1.0, k2=0., p_min=0.1)['p']) == 2
