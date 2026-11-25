"""V1Net(bg_frames=6): six per-frame background maps (separate least-squares head, not in the GMM) instead of one window background.

Option off (bg_frames 1) = the previous model: state_dict layout, outputs and loss (the GMM loss of the preprint, test_v1net_equivalence
checks it against smlmtorch). Option on: shapes, window bg = sum of the 6 maps, sigma_bg = 0, the GMM ignores the bg column, the bg loss,
a toy fit, decode_rules rows 'bg_t', V1NetI / patch_int on a bg_frames base. The last test needs CUDA and the v1net_m1809 live args: the
per-frame bg target of Sim6 is the background of the rendered frames."""
import json
from pathlib import Path

import pytest
import torch

from simcode.v1net.model import V1Net, build_targets
from simcode.v1net.model_i import V1NetI

KW = dict(window=6, max_intensity=20000, max_bg=100, enable3D=True, input_scale=0.01, input_offset=3,
          unet_shared_features=(8, 16), unet_combiner_features=(8, 16), unet_combiner_output_features=16, output_head_features=4)


def toy_targets(b=2, s=3, h=32, w=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    act = (torch.rand(b, s, generator=g) < 0.8).float()
    xyz = torch.stack([torch.rand(b, s, generator=g)*(w - 1), torch.rand(b, s, generator=g)*(h - 1), torch.rand(b, s, generator=g)*0.7], -1)
    bg = 6*(1 + torch.rand(b, s, generator=g)); N = 300 + 1000*torch.rand(b, s, generator=g)
    return build_targets(act, xyz, bg, N)


def test_off_is_the_previous_model():
    torch.manual_seed(0)
    a = V1Net(**KW).eval()
    torch.manual_seed(0)
    b = V1Net(**KW, bg_frames=1).eval()
    assert not hasattr(b, 'output_heads_bg') and list(a.state_dict()) == list(b.state_dict())
    assert b.output_heads_layer_main[1].out_channels == 11 and b.present_base_modules() == list(V1Net.base_modules)
    x = torch.rand(2, 6, 32, 32)*40
    oa, ob = a(x), b(x)
    assert oa.shape == (2, 1, 11, 32, 32) and torch.equal(oa, ob)
    # loss: the plain GMM loss (no bg term, tensor targets)
    t = toy_targets()
    la, lb = a.create_loss(count_loss_weight=0.01), b.create_loss(count_loss_weight=0.01, bg_loss_weight=5.)
    assert torch.equal(la(oa, t), lb(ob, t)) and torch.equal(lb(ob, t), lb.gmm_loss(ob, t).mean())


def test_on_shapes_window_sum_and_gmm_without_bg():
    torch.manual_seed(1)
    net = V1Net(**KW, bg_frames=6).eval()
    assert net.output_heads_layer_main[1].out_channels == 9 and net.output_heads_bg[1].out_channels == 6
    x = torch.rand(2, 6, 32, 32)*40
    o = net(x)
    assert o.shape == (2, 1, 17, 32, 32)
    bt = o[:, 0, 11:]
    assert torch.allclose(o[:, 0, 4], bt.sum(1), rtol=0, atol=1e-5)          # mu_bg = window sum of the 6 maps
    assert torch.all(o[:, 0, 1 + 5 + 3] == 0)                                    # no bg sigma
    assert torch.all(bt.abs() <= 100/6 + 1e-4)
    # the GMM ignores the bg column of the targets and the bg channels of the output
    t = toy_targets()
    L = net.create_loss(count_loss_weight=0.01, bg_loss_weight=0.)
    bgm = torch.rand(2, 6, 32, 32)*5
    l0 = L(o, (t, bgm))
    t2 = t.clone(); t2[..., 4] = 1e4
    o2 = o.clone(); o2[:, 0, 4] = -7; o2[:, 0, 9] = 123.
    assert torch.equal(l0, L(o2, (t2, bgm)))
    # the bg term: sum over frames of the pixel mean of (bg_t - true)^2 / (true + 1)
    L1 = net.create_loss(count_loss_weight=0.01, bg_loss_weight=2.)
    ref = (((bt - bgm)**2)/(bgm + 1)).mean((2, 3)).sum(1).mean()
    assert torch.allclose(L1(o, (t, bgm)), l0 + 2*ref, rtol=1e-6)
    assert abs(L1.last['bg'] - float(ref)) < 1e-4*float(ref)


def test_on_toy_fit_decreases_loss():
    torch.manual_seed(2)
    net = V1Net(**KW, bg_frames=6)
    x = torch.rand(2, 6, 32, 32)*40
    t = toy_targets()
    yy = torch.linspace(0, 1, 32)[None, None, :, None]
    bgm = (6 + 4*yy)*torch.tensor([1.05, 1.05, 1.05, 0.95, 0.95, 0.95])[None, :, None, None]*torch.ones(2, 6, 32, 32)
    L = net.create_loss(count_loss_weight=0.01)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    l = []
    for _ in range(100):
        loss = L(net(x), (t, bgm))
        opt.zero_grad(); loss.backward(); opt.step()
        l.append((float(loss), L.last['bg']))
    assert l[-1][0] < l[0][0] and l[-1][1] < 0.1*l[0][1], (l[0], l[-1])


def test_rows_carry_bg_t():
    from simcode.v1net import decode_rules as DR
    from simcode.v1net.infer import window_rows
    torch.manual_seed(3)
    net = V1Net(**KW, bg_frames=6).eval()
    o = net(torch.rand(2, 6, 32, 32)*40)
    o[:, 0, 0] = 0.; o[0, 0, 0, 10, 10] = 0.7; o[0, 0, 0, 10, 11] = 0.3; o[1, 0, 0, 20, 5] = 0.9       # a few detections
    o[0, 0, 1, 10, 11] = o[0, 0, 1, 10, 10]; o[0, 0, 2, 10, 11] = o[0, 0, 2, 10, 10]; o[0, 0, 3, 10, 11] = o[0, 0, 3, 10, 10]
    G = DR.grid_from_v1net(o)
    assert G['bg_t'].shape == (6, 2, 32, 32) and torch.equal(G['bg'], o[:, 0, 4])
    for rule in ('v1', 'merge', 'merge_soft', 'merge2', None):
        r = window_rows(o, p_min=0.3, rule=rule)
        assert r['bg_t'].shape == (len(r['b']), 6) and len(r['b']) >= 1
        assert torch.allclose(r['bg_t'].sum(1), r['bg'], atol=1e-4)
    # a bg_frames 1 model: no bg_t
    assert 'bg_t' not in window_rows(V1Net(**KW).eval()(torch.rand(1, 6, 32, 32)*40), p_min=0.)
    assert DR.layout(11) == (5, 0) and DR.layout(23) == (11, 0) and DR.layout(17) == (5, 6) and DR.layout(29) == (11, 6)


def test_intensity_models_and_patch_maps_on_a_bg_frames_base():
    from simcode.v1net import patch_int as PI
    torch.manual_seed(4)
    base = V1Net(**KW, bg_frames=6).eval()
    ik = dict(unet_intensity_features=(8, 16), ie_input_features=4, output_intensity_features=4)
    net = V1NetI(**KW, **ik, bg_frames=6).eval()
    net.load_base(base.state_dict())
    x = torch.rand(2, 6, 32, 32)*40
    o, ob = net(x), base(x)
    assert o.shape == (2, 1, 29, 32, 32)
    keep = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16]                                    # p, mu(x, y, z, bg, N), sigma(same)
    assert torch.allclose(o[:, 0, keep], ob[:, 0, :11], atol=1e-5) and torch.allclose(o[:, 0, 23:], ob[:, 0, 11:], atol=1e-5)
    net.freeze_base(True)
    assert not any(p.requires_grad for p in net.output_heads_bg.parameters())
    L = net.create_loss(count_loss_weight=0.01)
    assert L.gmm_loss.num_gaussians == 10                                             # x, y, z, N, N_0..N_5
    out, head, feat = PI.a_maps(base, x)
    assert torch.equal(out, ob) and head.shape == (2, 11, 32, 32)


LIVE = Path('/mnt/data/dmdsf/simcode2_out/v1net_m1809/live_v3.args.json')


@pytest.mark.skipif(not (torch.cuda.is_available() and LIVE.exists()), reason='needs CUDA and the v1net_m1809 live args')
def test_bg_target_is_the_rendered_background(tmp_path):
    """Sim6.bg_frames = the background of the rendered frames: a scene without emitters ('fluct' mode: per-FOV level x per-angle factor
    x jitter + the fluctuation fields) has frames - bg_frames = zero-mean noise in every frame, and the per-frame map follows the frames
    pixel by pixel; on a training scene the window sum is the 'bg' label map and the targets of make() are these maps."""
    from simcode.v1net.sim6 import Sim6, W
    p = tmp_path/'live.json'; p.write_text(LIVE.read_text())
    S = Sim6(p, seed=5, batch=4, size=64)
    rs = S.live.gen.rs['0.5nM']
    dev = 'cuda'
    e = torch.zeros(0, device=dev)
    em = dict(fov=e.long(), x=e, y=e, z=e, bright=e, t0=e, t1=e)
    torch.manual_seed(0)
    n = 8
    sc = rs.scene(n, em=em, bgmode='fluct', bg=3.0, bg_sd=1.0, fluct=1.0, bg_hp=0.2)
    T = sc['frames'].shape[1]
    d = sc['frames'] - sc['bg']
    sd = ((sc['bg'] + sc['rn']**2).sum((2, 3)) + 0.3**2*64*64).sqrt()                # Poisson + read noise + offset error, per frame
    assert torch.all(d.sum((2, 3)).abs() < 5*sd), (d.sum((2, 3))/sd)
    # per-pixel: the map explains the frame-to-frame / pixel-to-pixel variation (regression slope of frames on bg ~ 1)
    f, b = sc['frames'].flatten(), sc['bg'].flatten()
    bc = b - b.mean()
    slope = float((bc*(f - f.mean())).sum()/(bc*bc).sum())
    assert abs(slope - 1) < 0.03, slope
    assert float(sc['bg'].std((2, 3)).mean()) > 0.1 and T >= 6
    # a training scene: the targets are the centre window's per-frame maps, their sum is the bg label at the emitter pixels
    sc, = S.scenes(1, seed=5)
    lab = S.labels(sc)
    m = S.bg_frames(sc)
    assert m.shape == (4, W, 64, 64) and torch.equal(m, sc['bg'][:, S.mid*W:(S.mid + 1)*W].float())
    xi, yi = lab['x'].round().long(), lab['y'].round().long()
    assert torch.allclose(m.sum(1)[lab['fov'], yi, xi], lab['bg'], rtol=1e-5)
    assert torch.allclose(m[lab['fov'], :, yi, xi], lab['bgi'])
    f6, t = S.make(sc, False, 6)
    assert isinstance(t, tuple) and torch.equal(t[1], m) and t[0].shape[-1] == 6
    a = S.angles(sc)
    assert a.shape == (4, W) and set(a.unique().tolist()) <= {0, 1}
