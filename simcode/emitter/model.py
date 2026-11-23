"""
Emitter networks of pass 1 and pass 2, candidate inputs, signed PSF readout and checkpoint reader.
EmitterNet runs on each patch. EmitterNetDense (2026-11-21, opt-in) shares its four full-resolution residual blocks
across candidates of a window. EmitterNetDenseFrame also shares frame features across overlapping windows.
EmitterNetDenseDet reuses the frozen detector classifier's input once per window.
The dense trunk can also use one window U-Net (unet1), or a cached photon-only frame U-Net
followed by an ordered window U-Net (unet2). Both return the same projected stamp store.
Free heads predict positive per-frame intensities and, like the PSF readout, their full covariance with each other and
with the x, y position error (the Cholesky factor L and the block C).
In each architecture the pass-2 network adds illumination inputs.

Per candidate (detector point, detector/select.py), on a 21 x 21 x T patch at the candidate pixel. NO pixel fit:
  inputs   the T frames (normalised and linear), the window mean, the offset of the detector point (coordinate maps), and two
           neighbour channels: a splat of the OTHER detected candidates (detector p x Gaussian sigma 0.5 px at their sub-pixel
           points; candidates p >= NBR_PMIN after NMS, rendered once per window (nbr_map), cropped with the patch gather, the
           candidate's own stamp removed exactly (nbr_patches)) and the cropped detector-probability map; illum = True (pass 2):
           + the 2T illumination patch channels of the estimated pattern (pattern.illumination.illum_maps cropped with the
           frame patch; zero-initialised input weights cin_il, so a pass-2 network starts exactly at its pass-1 network)
  readout  signed per-frame readout w_t = w0 exp(m) / (.. g) + D_t, D_t = T signed maps (zero-initialised conv) with the
           g-component projected out (g = the PSF template of the candidate offset, PSFCol), so w_t . g = 1 for every frame
  outputs  per-frame intensities I_1..I_T with a FULL T x T covariance (Cholesky factor L), per-frame bg, the position prior
           x, y (+- sigma; pattern-free in pass 1, pattern-informed in pass 2) and z with a 3 x 3 covariance (EmitterNet doc)
bf16 autocast for the CNN trunk, fp32 for the output layers, the readout and the Cholesky.
The final position is always the explicit intensity-domain pattern solve (solve/solve.solve_emitters) on these outputs.

Checkpoints ({'model': state dict, 'args', 'step'}): load() reads every emitter-network checkpoint: the architecture tag
args['arch'] = ARCH (checkpoints trained since 2026-11-15; the earlier pass-1 checkpoints store an earlier tag of the same
network, read through util/legacy_names.EMITTER_ARCH_TAGS; the earlier pass-2 ones store none), pass 1 or pass 2 from the state dict (cin_il), a 2D checkpoint
(before 2026-11-14, no z rows) with zero z rows (pad_out; net.z3d False).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from simcode.layers.blocks import ResBlock, extract_patches, norm_photons
from simcode.util.legacy_names import EMITTER_ARCH_TAGS
from simcode.util.repeatable import upsample_bilinear2

dev = 'cuda'
PP = 21                 # patch size (px)
ARCH = 'emitter_net'    # architecture tag of the checkpoints of this network (training args 'arch')
FREE_SIM_PHOTONS = 20000.
FREE_PLAIN_PHOTONS = 30000.
NBR_PMIN = 0.2          # candidates in the neighbour splat (= the gate detection threshold THR0)
SIG_SPLAT = 0.5
OFFS = torch.arange(-3, 4)
EMITTER_Z = ('z', 'lsz', 'bz')       # the network's z outputs carried by the pipeline


# ------------------------------------------------------------------------------------------------ neighbour inputs
def nbr_map(logit, b, iy, ix, x, y, lg):
    """logit [B,H,W] detector map; kept candidates (b, iy, ix, x, y, lg) -> [B,2,H,W]: (splat of all candidates,
    detector probability). Each candidate's stamp: p exp(-d^2 / 2 sig^2) on the 7 x 7 pixels around its NMS pixel."""
    B, H, W = logit.shape
    p = torch.sigmoid(lg.float())
    o = OFFS.to(logit.device)
    py = iy[:, None, None] + o[None, :, None]; px = ix[:, None, None] + o[None, None, :]
    v = p[:, None, None] * torch.exp(-((px - x[:, None, None]) ** 2 + (py - y[:, None, None]) ** 2) / (2 * SIG_SPLAT ** 2))
    ok = (py >= 0) & (py < H) & (px >= 0) & (px < W)
    bb = b[:, None, None].expand_as(py)
    sp = torch.zeros(B * H * W, device=logit.device)
    sp.index_put_((((bb * H + py) * W + px)[ok],), v[ok], accumulate=True)
    return torch.stack([sp.reshape(B, H, W), torch.sigmoid(logit.float())], 1)


def own_stamp(off, p, iy, ix, H, W, P=PP):
    """the candidate's own splat stamp in patch coordinates [n,P,P] (exactly as rendered by nbr_map)"""
    n = len(p); h = P // 2
    o = OFFS.to(off.device)
    v = p[:, None, None] * torch.exp(-((o[None, None, :] - off[:, 0, None, None]) ** 2 + (o[None, :, None] - off[:, 1, None, None]) ** 2)
                                     / (2 * SIG_SPLAT ** 2))
    ok = ((iy[:, None, None] + o[None, :, None]) >= 0) & ((iy[:, None, None] + o[None, :, None]) < H) & \
         ((ix[:, None, None] + o[None, None, :]) >= 0) & ((ix[:, None, None] + o[None, None, :]) < W)
    st = torch.zeros(n, P, P, device=off.device)
    st[:, h - 3:h + 4, h - 3:h + 4] = v * ok
    return st


def nbr_patches(nbr, b, iy, ix, x, y, p):
    """crop the neighbour maps at the candidates and remove the candidate's own stamp from the splat channel"""
    q = extract_patches(nbr, b, iy, ix)
    off = torch.stack([x - ix.float(), y - iy.float()], 1)
    st = own_stamp(off, p.float(), iy, ix, nbr.shape[2], nbr.shape[3])
    return torch.stack([(q[:, 0] - st).clamp(min=0), q[:, 1]], 1)


# ------------------------------------------------------------------------------------------------ network
def lower_median(x):
    """x.median(-1).values. CUDA's median has no deterministic implementation; sort gives the same value."""
    if torch.are_deterministic_algorithms_enabled():
        return x.sort(-1).values[..., (x.shape[-1] - 1) // 2]
    return x.median(-1).values


class RepeatableAvgPool2d(nn.AdaptiveAvgPool2d):
    """AdaptiveAvgPool2d, whose CUDA gradient is not repeatable. In deterministic mode: the same windows as fixed weights."""
    def forward(self, x):
        if not torch.are_deterministic_algorithms_enabled():
            return super().forward(x)
        size = (self.output_size, self.output_size) if isinstance(self.output_size, int) else self.output_size
        weights = []
        for n, m in zip(x.shape[-2:], size):
            w = torch.zeros(m, n, device=x.device)
            for i in range(m):
                a, b = i * n // m, -(-(i + 1) * n // m)
                w[i, a:b] = 1. / (b - a)
            weights.append(w)
        with torch.autocast(x.device.type, enabled=False):
            out = weights[0] @ x.float() @ weights[1].T
        return out.to(x.dtype)


class EmitterNet(nn.Module):
    """The emitter network (module doc); illum = True: the pass-2 network with the illumination patch inputs (cin_il).
    3D position prior (2026-11-14): x, y, z with a 3 x 3 covariance. Output layer q = [dI T | log diag L_I T | off-diag L_I |
    dx, dy | log sx, log sy | bg T | z, log s_z|xy, b_x, b_y] (the last 4 rows appended: a 2D checkpoint loads with zero rows,
    pad_out, and gives exactly its 2D outputs). Covariance in Cholesky form with the order (x, y, z):
        L_p = [[sx, 0, 0], [0, sy, 0], [b_x sx, b_y sy, s_z|xy]]      Sigma_p = L_p L_p^T
    i.e. x and y uncorrelated (as the 2D prior and the solve's prior), z | x, y = z + b_x (x' - x) + b_y (y' - y) with sd
    s_z|xy. z in px of the lateral pixel size relative to the focal plane of the PSF calibration (simulate/batches.z_target_px).
    The NLL of the 3D Gaussian factorizes into the 2D x, y prior NLL (unchanged) + the NLL of z | x, y (nll_z).
    Joint covariance of the position prior and the intensities (2026-11-17): the 12 rows appended after the z rows give C [n,T,2]
    (intensity units, scaled like L), the Cholesky of the joint (x, y, I_1..T) covariance being
        L_J = [[diag(sx, sy), 0], [C, L]]       Sigma_J = L_J L_J^T:  Sigma_pp = diag(sx^2, sy^2), Sigma_Ip = C diag(sx, sy),
                                                                      Sigma_II = C C^T + L L^T
    i.e. L is the Cholesky of the intensity covariance GIVEN the prior position error e_p = (true - prior): E[I_true - I | e_p] =
    C z_p, z_p = e_p / (sx, sy). The NLL factorizes into the x, y prior NLL + the conditional intensity NLL (nll_joint). A
    checkpoint without these rows loads with zero rows (pad_out): C = 0 = the independent prior / intensity model it was trained
    with. z | x, y as above."""
    readout_mode = 'psf'
    dxy_range = 0.5
    z_sigma_max = z_sigma_start = None      # None: the fixed range of log sigma z (0.018 .. 4.5 px)
    NZ = 4      # appended z outputs
    NC = 12     # appended joint-covariance outputs (C, T x 2, row-major) of the 6-frame networks (instances: self.NC = 2 T)

    def __init__(self, T=6, ch=96, nblk=4, P=21, bf16=True, illum=False):
        super().__init__()
        self.T, self.P, self.bf16, self.illum = T, P, bf16, bool(illum)
        self.NC = 2 * T     # joint-covariance outputs C [T, 2] (12 for the 6-frame networks)
        self.amp_dtype = torch.bfloat16      # the autocast type of the trunk (bf16 = as trained; inference option fp16: inference_fast)
        cin = 2 * T + 4 + 2
        self.cin = nn.Conv2d(cin, ch, 3, padding=1)
        self.blk = nn.Sequential(*[ResBlock(ch, 1 + (i % 2)) for i in range(nblk)])
        self.wmap = nn.Sequential(nn.Conv2d(ch, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))
        nn.init.zeros_(self.wmap[-1].weight); nn.init.zeros_(self.wmap[-1].bias)
        self.dmap = nn.Sequential(nn.Conv2d(ch, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, T, 1))
        nn.init.zeros_(self.dmap[-1].weight); nn.init.zeros_(self.dmap[-1].bias)
        self.down = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.GELU(),
                                  RepeatableAvgPool2d(4))
        nsc = 2 * T + 2
        self.mlp = nn.Sequential(nn.Linear(ch * 16 + nsc, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        nt = T * (T + 1) // 2
        self.out = nn.Linear(256, T + nt + 4 + T + self.NZ + self.NC)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.tril = torch.tril_indices(T, T, -1)
        if illum:      # pass 2 (created last: the same construction order as the pass-1 layers above)
            self.cin_il = nn.Conv2d(2 * T, ch, 3, padding=1, bias=False)
            nn.init.zeros_(self.cin_il.weight)

    def trunk(self, x, b0, off, illp=None):
        """bf16 CNN trunk + MLP (the autocast region of forward) -> m1, d1 (bf16 maps before the fp32 1x1 read-outs), hm.
        Separate method (2026-11-11, speed branch; identical ops) so that the fast path can torch.compile this part only."""
        n, T = x.shape[0], self.T
        with torch.autocast('cuda', dtype=getattr(self, 'amp_dtype', torch.bfloat16), enabled=self.bf16):
            hmap = self.blk(F.gelu(self.cin(x) if illp is None else self.cin(x) + self.cin_il(illp)))
            m1 = F.gelu(self.wmap[0](hmap)); d1 = F.gelu(self.dmap[0](hmap))
            h = self.down(hmap).flatten(1)
            sc = torch.cat([norm_photons(b0), off, torch.zeros(n, T, device=x.device)], 1)
            hm = self.mlp(torch.cat([h, sc], 1))
        return m1, d1, hm

    def _diag_idx(self, dev):
        """(2026-11-11) device copies of the Cholesky index tensors: CPU index tensors in the index_put below forced a
        blocking host-to-device copy (a host sync) in every forward; same values -> identical output"""
        c = getattr(self, '_idx_cache', None)
        if c is None or c[0] != dev:
            c = (dev, torch.arange(self.T, device=dev), self.tril[0].to(dev), self.tril[1].to(dev)); self._idx_cache = c
        return c[1:]

    def forward(self, pt, rn2p, off, psf=None, nbrp=None, illp=None, trunk_fn=None):
        """pt [n,T,P,P] photons, rn2p unused (None), off [n,2] detector point - patch centre (px), psf [n,P,P] template (None:
        Gaussian sigma 1.3 px), nbrp [n,2,P,P] (nbr_patches), illp [n,2T,P,P] the illumination patches (pass 2; None for pass 1).
        = inputs -> trunk -> readout (2026-11-20: three methods, the same operations in the same order, so that the fast path
        can compile them as separate graphs; trunk_fn replaces self.trunk)"""
        x, b0 = self.inputs(pt, off, nbrp)
        m1, d1, hm = (trunk_fn or self.trunk)(x, b0, off, illp)
        return self.readout(pt, off, psf, b0, m1, d1, hm)

    def inputs(self, pt, off, nbrp):
        """the fp32 network input channels x [n, 2T+6, P, P] and the per-frame border median b0 [n, T]"""
        n, T, P, _ = pt.shape
        border = torch.cat([pt[:, :, 0], pt[:, :, -1], pt[:, :, 1:-1, 0], pt[:, :, 1:-1, -1]], -1)
        b0 = lower_median(border)
        lvl = b0.mean(1)[:, None, None, None]
        dx, dy = self._dxy(off, P, pt.device)
        cx = dx.expand(n, P, P) / (P // 2); cy = dy.expand(n, P, P) / (P // 2)
        lin = (pt - lvl) / 100.0
        x = torch.cat([norm_photons(pt), norm_photons(pt.mean(1, keepdim=True)), lin, lin.mean(1, keepdim=True),
                       cx[:, None], cy[:, None], nbrp], 1)
        return x, b0

    @staticmethod
    def _dxy(off, P, dev):
        o = torch.arange(P, device=dev, dtype=torch.float32) - P // 2
        return o[None, None, :] - off[:, 0, None, None], o[None, :, None] - off[:, 1, None, None]

    def readout(self, pt, off, psf, b0, m1, d1, hm):
        """the fp32 read-out of the trunk outputs: per-frame readout maps, intensities, covariance, bg, position / z prior"""
        n, T, P, _ = pt.shape
        flat = pt.reshape(n, T, -1)
        dx, dy = self._dxy(off, P, pt.device)
        m = self.wmap[2](m1.float())[:, 0]; d = self.dmap[2](d1.float())
        q = self.out(hm.float())
        if psf is not None:
            g = psf
        else:
            g = torch.exp(-0.5 * (dx ** 2 + dy ** 2) / 1.3 ** 2).expand(n, P, P)
            g = 0.7 * g / g.sum((1, 2), keepdim=True)
        gg = (g * g).sum((1, 2), keepdim=True)
        w0 = g / gg
        w = w0 * torch.exp(m.clamp(-5, 5))
        w = w / (w * g).sum((1, 2), keepdim=True)
        # signed per-frame residual, g-component projected out -> w_t . g = 1
        D = d * w0.amax((1, 2), keepdim=True)[:, None]                         # [n,T,P,P] in units of the template peak
        D = D - ((D * g[:, None]).sum((2, 3), keepdim=True) / gg[:, None]) * g[:, None]
        wt = w[:, None] + D
        bg = _predicted_bg(q, b0)
        Ilin = (wt.reshape(n, T, -1) * (flat - bg[..., None])).sum(-1)
        return _emitter_outputs(self, pt, q, bg, Ilin, w, wt)


def _predicted_bg(q, b0):
    T = b0.shape[1]
    k = T + T * (T + 1) // 2 + 4
    return b0 + q[:, k:k + T] * (b0.abs() + 1).sqrt()


def free_mean(net, logits):
    return net.free_photon_limit * (net.free_output_gain * logits + net.free_mean_bias).sigmoid()


def _emitter_outputs(net, pt, q, bg, Ilin=None, w=None, wt=None):
    """FP32 intensity, conditional covariance and position priors."""
    n, T = pt.shape[:2]
    nt = T * (T + 1) // 2
    k = T + nt + 4
    dI = q[:, :T]
    ld = q[:, T:2 * T]; od = q[:, 2 * T:T + nt]
    L = torch.zeros(n, T, T, device=pt.device)
    ar, t0, t1 = net._diag_idx(pt.device)
    raw_C = q[:, k + T + net.NZ:k + T + net.NZ + net.NC].reshape(n, T, 2)
    if Ilin is None:
        I = free_mean(net, dI)
        diag = net.free_photon_limit * (net.free_output_gain * ld).sigmoid() + 1.0
        L[:, ar, ar] = diag
        # Full covariance, parameterized as in the PSF readout: L off-diagonal and C in units of the noise scale c. The
        # per-frame branch gives the diagonal. c is detached, so the covariance can't pull on the predicted photons through
        # its scale. Zero rows (the initial state, and the checkpoints trained with a diagonal) give exactly a diagonal.
        variance = I.detach().sum(1, keepdim=True) / T + bg.detach().clamp(min=0).mean(1, keepdim=True) * 9
        c = variance.clamp(min=9.).sqrt()
        L[:, t0, t1] = c * od
        Cj = c[:, :, None] * raw_C
    else:
        variance = Ilin.clamp(min=0).sum(1, keepdim=True) / T + bg.clamp(min=0).mean(1, keepdim=True) * 9
        c = variance.sqrt().clamp(min=3.0)
        L[:, ar, ar] = c * torch.exp(ld.clamp(-4, 4)) * 1.5
        L[:, t0, t1] = c * od
        I = Ilin + c * dI
        Cj = c[:, :, None] * raw_C
    raw_xy = q[:, T + nt:T + nt + 2]
    if net.dxy_range != 0.5:
        raw_xy = raw_xy * (0.5 / net.dxy_range)
    dxy = net.dxy_range * torch.tanh(raw_xy)
    lsxy = -4.5 + 5.0 * torch.sigmoid(q[:, T + nt + 2:T + nt + 4])
    qz = q[:, k + T:k + T + net.NZ]
    z = qz[:, 0]                                                    # px, relative to the calibration's focal plane
    if net.z_sigma_max is None:
        lsz = -4.0 + 5.5 * torch.sigmoid(qz[:, 1])                  # log sd of z | x, y (px): 0.018 .. 4.5 px
    else:
        smax, s0 = net.z_sigma_max, net.z_sigma_start
        lsz = torch.log(smax * torch.sigmoid(qz[:, 1] + math.log(s0 / (smax - s0))) + smax / 3000.)
    bz = qz[:, 2:4].clamp(-5.0, 5.0)                                # dz / dx, dz / dy of z | x, y
    out = dict(I=I, L=L, C=Cj, dxy=dxy, lsxy=lsxy, bg=bg, I_lin=Ilin, w=w, wt=wt, dI=dI, z=z, lsz=lsz, bz=bz)
    if Ilin is None:
        del out['I_lin'], out['w'], out['wt']
    return out


class DenseResBlock(nn.Module):
    """LayerNorm over the channels of each pixel. A wider crop cannot change an interior activation."""
    def __init__(self, ch, dilation):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.channel_norm = nn.LayerNorm(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        h = self.c1(F.gelu(x)).permute(0, 2, 3, 1)
        # Native LayerNorm accumulates in fp32 for bf16 inputs. Avoid autocast promoting the entire window.
        with torch.autocast('cuda', enabled=False):
            norm = self.channel_norm
            h = F.layer_norm(h, norm.normalized_shape, norm.weight.to(h.dtype), norm.bias.to(h.dtype), norm.eps)
        h = h.permute(0, 3, 1, 2)
        return x + self.c2(F.gelu(h))


def local_background(frames):
    """Stride-one, per-frame background with radius four (2026-11-21). A 3x3 mean damps single-pixel
    noise before a 5x5 minimum rejects bright cores. A second 3x3 mean smooths the lower envelope.
    Pools use only in-frame pixels at the border, so a constant frame stays constant at every edge."""
    smooth = F.avg_pool2d(frames, 3, stride=1, padding=1, count_include_pad=False)
    floor = -F.max_pool2d(-smooth, 5, stride=1, padding=2)
    return F.avg_pool2d(floor, 3, stride=1, padding=1, count_include_pad=False)


def window_photons(frames, nbr):
    level = local_background(frames)
    return torch.cat([norm_photons(frames), norm_photons(frames.mean(1, keepdim=True)),
                      (frames - level) / 100., nbr], 1)


def frame_photons(frames):
    photons = frames[:, None]
    return torch.cat([norm_photons(photons), (photons - local_background(photons)) / 100.], 1)


def dense_patch_indices(b, iy, ix, padded_height, padded_width, offsets):
    """One index per patch pixel into an NHWC window store, reused across all channels and stores."""
    start = (b * padded_height + iy) * padded_width + ix
    return start[:, None, None] + offsets


def gather_dense_pixels(store, indices):
    """NCHW axes, channels-last storage. Select contiguous pixel vectors without replicating window maps."""
    pixels = store.permute(0, 2, 3, 1).view(-1, store.shape[1])
    return pixels.index_select(0, indices.flatten()).view(*indices.shape, store.shape[1]).permute(0, 3, 1, 2)


class EmitterNetDense(EmitterNet):
    """Shared full-resolution window CNN (2026-11-21). Local background and pixelwise channel LayerNorm
    make training on 64x64 windows applicable to interior candidates of arbitrary inference crops.
    The convolution radius is 11, the background adds 4, and gathering the whole 21x21 patch adds 10.
    Convolutions use zero padding, as does the patch gather outside the feature map.
    A 1x1 projection reduces gather bandwidth. The full splat bypasses the CNN so the head sees it
    and its own stamp in the same coordinates. The candidate keeps its border background and PSF.
    With ch=96, head_ch=16 the convolutions and linear layers cost 2.78 G MAC/window (64x64, pass 1)
    plus 6.32 M MAC/candidate, versus 337.47 M/candidate for the patch emitter.
    """
    def __init__(self, ch=96, head_ch=16, bf16=True, illum=False, T=6, head_blocks=0, readout='psf'):
        if head_ch < 1 or head_blocks < 0:
            raise ValueError('head_ch must be positive and head_blocks must be nonnegative')
        super().__init__(T=T, ch=head_ch, nblk=0, bf16=bf16)
        if readout not in ('psf', 'free'):
            raise ValueError(f'Unknown readout {readout!r}')
        self.readout_mode = readout
        self.frame_readout = None
        if readout == 'free':
            if not isinstance(self, _OrderedFrameWindow):
                raise ValueError("The free per-frame readout requires the unet2 trunk")
            # Construct the inherited layers in their usual order to match all shared initial weights at a given seed.
            del self.wmap, self.dmap
            self.register_buffer('free_photon_limit', torch.tensor(FREE_SIM_PHOTONS))
            self.register_buffer('free_output_gain', torch.tensor(16.0))
            self.register_buffer('free_mean_bias', torch.tensor(math.log(90. / (FREE_SIM_PHOTONS - 90.))))
        self.illum = bool(illum)
        self._init_window_layers(ch, head_ch)
        self.condition = nn.Conv2d(head_ch + 1 + self.T + 3, head_ch, 3, padding=1)
        # Zero blocks gives the original conditioning-only head and checkpoint layout.
        block = BatchResBlock if readout == 'free' and getattr(self, 'unet_norm', 'pixel') == 'batch' else DenseResBlock
        self.head_blocks = nn.Sequential(*[block(head_ch, 1 + i % 2) for i in range(head_blocks)])

    def _init_window_layers(self, ch, head_ch):
        self.cin = nn.Conv2d(2 * self.T + 3, ch, 3, padding=1)
        self.blk = nn.Sequential(*[DenseResBlock(ch, dil) for dil in (1, 2, 1, 2)])
        if self.illum:
            self.cin_il = nn.Conv2d(2 * self.T, ch, 3, padding=1, bias=False)
            nn.init.zeros_(self.cin_il.weight)
        self.project = nn.Conv2d(ch, head_ch, 1)

    def window_features(self, frames, nbr, illum=None):
        """[B,T,H,W] photons -> zero-padded [B,head_ch+1,H+20,W+20] projection and full splat."""
        x = window_photons(frames, nbr)
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.bf16):
            h = self.cin(x.contiguous(memory_format=torch.channels_last))
            if self.illum:
                h = h + self.cin_il(illum.contiguous(memory_format=torch.channels_last))
            features = self.project(self.blk(F.gelu(h)))
        return self.feature_store(features, nbr)

    def feature_store(self, features, nbr):
        store = torch.cat([features, nbr[:, :1].to(features.dtype)], 1).contiguous(memory_format=torch.channels_last)
        return F.pad(store, (self.P // 2,) * 4)

    def gather(self, features, b, iy, ix):
        height, width = features.shape[-2:]
        axis = torch.arange(self.P, device=b.device)
        idx = dense_patch_indices(b, iy, ix, height, width, axis[:, None] * width + axis)
        return gather_dense_pixels(features, idx)

    def forward(self, features, pt, off, stamp, psf=None, *, compact=False):
        n, _, P, _ = pt.shape
        if self.readout_mode == 'free':
            width = self.condition.out_channels + 1
            features, frame_features = features[:, :width], features[:, width:]
        border = torch.cat([pt[:, :, 0], pt[:, :, -1], pt[:, :, 1:-1, 0], pt[:, :, 1:-1, -1]], -1)
        b0 = lower_median(border)
        lin = (pt - b0.mean(1)[:, None, None, None]) / 100.
        dx, dy = self._dxy(off, P, pt.device)
        cx = (dx / (P // 2)).to(features.dtype).expand(n, P, P)
        cy = (dy / (P // 2)).to(features.dtype).expand(n, P, P)
        # Assemble directly in the layout cuDNN consumes. No expanded fp32 coordinate image or second concat.
        x = torch.cat([features.permute(0, 2, 3, 1), lin.permute(0, 2, 3, 1).to(features.dtype),
                       cx[..., None], cy[..., None], stamp[..., None].to(features.dtype)], -1).permute(0, 3, 1, 2)
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.bf16):
            h = self.head_blocks(F.gelu(self.condition(x)))
            if self.readout_mode == 'psf':
                m1, d1 = F.gelu(self.wmap[0](h)), F.gelu(self.dmap[0](h))
            sc = torch.cat([norm_photons(b0), off, torch.zeros_like(b0)], 1)
            head_input = torch.cat([self.down(h).flatten(1), sc], 1)
            hm = self.mlp(head_input)
        if self.readout_mode == 'free':
            q = self.out(hm.float())
            per_frame = self.frame_readout(frame_features, (pt - b0[:, :, None, None]) / 100., hm.float())
            # Keep the shared output layout used by the PSF head and the per-frame training checkpoints.
            q = torch.cat([per_frame[:, :, 0], per_frame[:, :, 1], q[:, 2 * self.T:]], dim=1)
            return _emitter_outputs(self, pt, q, _predicted_bg(q, b0))
        if compact:
            return self.compact_readout(pt, off, psf, b0, m1, d1, hm)
        return self.readout(pt, off, psf, b0, m1, d1, hm)

    def compact_readout(self, pt, off, psf, b0, m1, d1, hm):
        """Inference needs integrated photons, so contract maps directly in fp32 (2026-11-21).
        One small matrix contains the dot products with g and the background-subtracted frames.
        Its diagonal supplies each frame's own residual. This applies the same PSF projection as readout
        without materializing D, wt, or the pixelwise weighted-photon product."""
        q = self.out(hm.float())
        bg = _predicted_bg(q, b0)
        if psf is None:
            dx, dy = self._dxy(off, pt.shape[-1], pt.device)
            g = torch.exp(-0.5 * (dx.square() + dy.square()) / 1.3 ** 2)
            g = 0.7 * g / g.sum((1, 2), keepdim=True)
        else:
            g = psf
        g = g.flatten(1)[:, None]
        m = self.wmap[2](m1.float()).flatten(2)
        d = self.dmap[2](d1.float()).flatten(2)
        seed = g * m.clamp(-5, 5).exp()
        left = torch.cat([g, seed, d], 1)
        right = torch.cat([g, pt.flatten(2) - bg[:, :, None]], 1)
        dots = torch.bmm(left, right.transpose(1, 2))
        gg = dots[:, 0, :1]
        base = dots[:, 1, 1:] / dots[:, 1, :1]
        residual = dots[:, 2:, 1:].diagonal(dim1=1, dim2=2) - dots[:, 2:, 0] * (dots[:, 0, 1:] / gg)
        Ilin = base + (g.amax(2) / gg) * residual
        out = _emitter_outputs(self, pt, q, bg, Ilin, None, None)
        del out['w'], out['wt']
        return out


class EmitterNetDenseFrame(EmitterNetDense):
    """Encode individual frames once, then mix the ordered six-frame context (2026-11-21).
    Frame features see photons only. Detector splats, probabilities and optional illumination belong
    to the window and enter fusion. Both stages use stride one and pixelwise channel normalization.
    At the default width, the encoder projects 16 channels to eight cached channels (19x19 convolution
    support, 27x27 including local background). A 1x1 convolution mixes the six ordered feature vectors
    and detector channels into 32 channels; a residual block expands the spatial support to 31x31.
    The 16-channel projection and candidate head have the same interface as EmitterNetDense.
    At 128x128: 233.31 M encoder MAC/frame, 336.59 M fusion MAC/window (342.88 M with illumination)
    and 6.32 M MAC/candidate. Stride three adds three new frames per window after the first.
    """
    def __init__(self, ch=16, head_ch=16, bf16=True, illum=False, T=6, head_blocks=0, readout='psf'):
        super().__init__(T=T, ch=ch, head_ch=head_ch, bf16=bf16, illum=illum, head_blocks=head_blocks, readout=readout)

    def _init_window_layers(self, ch, head_ch):
        self.frame_ch = max(1, ch // 2)
        fusion_ch = 2 * ch
        self.frame_in = nn.Conv2d(2, ch, 3, padding=1)
        self.frame_blocks = nn.Sequential(*[DenseResBlock(ch, dil) for dil in (1, 2, 2)])
        self.frame_out = nn.Conv2d(ch, self.frame_ch, 1)
        self.fuse = nn.Conv2d(self.T * self.frame_ch + 2, fusion_ch, 1)
        if self.illum:
            self.cin_il = nn.Conv2d(2 * self.T, fusion_ch, 1, bias=False)
            nn.init.zeros_(self.cin_il.weight)
        self.fusion_block = DenseResBlock(fusion_ch, 1)
        self.project = nn.Conv2d(fusion_ch, head_ch, 1)

    def encode_frames(self, frames, batch_fn=None, **crop):
        """[F,H,W] -> [F,K,H,W]. Fixed inference kernel shapes give identical features whether a
        frame is encoded for one window or for a detector batch. Tail slots contain zeros."""
        if self.training:
            return self.encode_batch(frames, **crop)
        encode = batch_fn or self.encode_batch
        block = 24  # divides the 48/192 new frames of stride-three detector batches of 16/64
        parts = []
        for fr in frames.split(block):
            x = F.pad(fr, (0, 0, 0, 0, 0, block - len(fr))) if len(fr) < block else fr
            parts.append(encode(x, **crop)[:len(fr)])
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def encode_batch(self, frames):
        x = frame_photons(frames)
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.bf16):
            h = self.frame_in(x.contiguous(memory_format=torch.channels_last))
            return self.frame_out(self.frame_blocks(F.gelu(h)))

    def fuse_windows(self, ordered, nbr, illum=None):
        """[B,T*K,H,W], chronological frame-major channels -> padded candidate feature store."""
        x = torch.cat([ordered, nbr.to(ordered.dtype)], 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.bf16):
            h = self.fuse(x)
            if self.illum:
                h = h + self.cin_il(illum.contiguous(memory_format=torch.channels_last))
            features = self.project(self.fusion_block(F.gelu(h)))
        return self.feature_store(features, nbr)

    def window_context(self, frames, nbr):
        return nbr

    def window_features(self, frames, nbr, illum=None, **crop):
        """Independent simulated windows: a single batched encoder call shares weights over all B*T frames."""
        b, t, h, w = frames.shape
        encoded = self.encode_frames(frames.reshape(b * t, h, w), **crop)
        return self.fuse_windows(encoded.reshape(b, t * self.frame_ch, h, w), self.window_context(frames, nbr), illum, **crop)


UNET_CH = (48, 96, 160)
FRAME_CH = 16


class BatchResBlock(nn.Module):
    """Two normalized convolutions, with the second GELU after the residual addition."""
    def __init__(self, ch, dilation):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation),
                                    nn.BatchNorm2d(ch), nn.GELU(),
                                    nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch))

    def forward(self, x):
        return F.gelu(x + self.branch(x))


class PixelUNet(nn.Module):
    """Two stride-two levels with additive skips. One stage sees 53 or 57 input pixels along
    each axis, depending on the output pixel modulo four. Two stages see 105 or 109 pixels,
    before the radius-four photon background and the 21-pixel candidate gather."""
    def __init__(self, inputs, widths, outputs, unet_norm='pixel'):
        super().__init__()
        if unet_norm not in ('pixel', 'batch'):
            raise ValueError(f'unknown U-Net normalization {unet_norm!r}')
        batch = unet_norm == 'batch'
        block = BatchResBlock if batch else DenseResBlock

        def projection(conv):
            return nn.Sequential(conv, nn.BatchNorm2d(conv.out_channels), nn.GELU()) if batch else conv

        c0, c1, c2 = widths
        self.input = nn.Conv2d(inputs, c0, 3, padding=1)
        # The optional pass-2 illumination convolution contributes to this same input sum.
        self.input_activation = nn.Sequential(nn.BatchNorm2d(c0), nn.GELU()) if batch else nn.GELU()
        self.before_projection = nn.Identity() if batch else nn.GELU()
        self.enc0 = block(c0, 1)
        self.down1 = projection(nn.Conv2d(c0, c1, 3, stride=2, padding=1))
        self.enc1 = block(c1, 1)
        self.down2 = projection(nn.Conv2d(c1, c2, 3, stride=2, padding=1))
        self.middle = block(c2, 1)
        self.up1 = projection(nn.Conv2d(c2, c1, 1))
        self.dec1 = block(c1, 1)
        self.up0 = projection(nn.Conv2d(c1, c0, 1))
        self.dec0 = block(c0, 1)
        self.output = projection(nn.Conv2d(c0, outputs, 1))

    def forward(self, x, origin=(0, 0), illum=None, cin_il=None):
        h, w = x.shape[-2:]
        left, top = origin[0] % 4, origin[1] % 4
        pad = (left, (-left-w) % 4, top, (-top-h) % 4)
        if any(pad):
            x = F.pad(x, pad, mode='replicate')
            if cin_il is not None:
                illum = F.pad(illum, pad, mode='replicate')
        x = self.input(x.contiguous(memory_format=torch.channels_last))
        if cin_il is not None:
            x = x + cin_il(illum.contiguous(memory_format=torch.channels_last))
        s0 = self.enc0(self.input_activation(x))
        s1 = self.enc1(self.down1(self.before_projection(s0)))
        x = self.middle(self.down2(self.before_projection(s1)))
        x = self.dec1(s1 + upsample_bilinear2(self.up1(self.before_projection(x))))
        x = self.dec0(s0 + upsample_bilinear2(self.up0(self.before_projection(x))))
        return self.output(x)[..., top:top+h, left:left+w]


class _UNetWindow:
    norm = 'pixel'  # crop_arguments supplies the movie-grid phase

    def __init__(self, *, ch=UNET_CH, unet_norm='pixel', **kw):
        self.unet_norm = unet_norm
        super().__init__(ch=ch, **kw)

    def _init_context(self, inputs, widths, head_ch):
        del self.cin, self.blk  # inherited patch input layers
        self.context = PixelUNet(inputs, widths, head_ch, self.unet_norm)
        if self.illum:
            self.cin_il = nn.Conv2d(2 * self.T, widths[0], 3, padding=1, bias=False)
            nn.init.zeros_(self.cin_il.weight)

    def context_store(self, x, nbr, illum, origin):
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.bf16):
            features = self.context(x, origin, illum, getattr(self, 'cin_il', None))
        return self.feature_store(features, nbr)


class EmitterNetUNet1(_UNetWindow, EmitterNetDense):
    def _init_window_layers(self, widths, head_ch):
        self._init_context(2 * self.T + 3, widths, head_ch)

    def window_features(self, frames, nbr, illum=None, *, origin=(0, 0)):
        x = window_photons(frames, nbr)
        return self.context_store(x, nbr, illum, origin)


class FrameReadout(nn.Module):
    """One shared predictor per frame, with a common candidate context."""
    def __init__(self, frame_ch, patch, batch_norm=False):
        super().__init__()
        self.frame = nn.Linear(frame_ch * (patch // 3) ** 2 + patch ** 2, 32)
        self.context = nn.Linear(256, 32, bias=False)
        self.norm = nn.BatchNorm2d(32) if batch_norm else None
        self.output = nn.Linear(32, 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, encoded, photons, context):
        n, t, p, _ = photons.shape
        pooled = F.avg_pool2d(encoded.reshape(n * t, -1, p, p), 3).reshape(n, t, -1)
        x = torch.cat([pooled.float(), photons.flatten(2)], dim=-1)
        h = self.frame(x) + self.context(context)[:, None]
        if self.norm is not None:
            h = self.norm(h.flatten(0, 1)[:, :, None, None]).reshape_as(h)
        return self.output(F.gelu(h))


class _OrderedFrameWindow(_UNetWindow):
    """Window fusion and candidate readout for ordered per-frame features."""
    def __init__(self, *, frame_ch=FRAME_CH, frame_unet_ch=None, plain=False, **kw):
        self.frame_ch = frame_ch
        self.frame_unet_ch = frame_unet_ch
        super().__init__(**kw)
        if self.readout_mode == 'free':
            self.frame_readout = FrameReadout(frame_ch, self.P, self.unet_norm == 'batch')
            if plain:
                self.free_photon_limit.fill_(FREE_PLAIN_PHOTONS)
                self.free_mean_bias.fill_(math.log(680. / (FREE_PLAIN_PHOTONS - 680.)))

    def _init_window_layers(self, widths, head_ch):
        self._init_context(self.T * self.frame_ch + 3, widths, head_ch)

    def window_context(self, frames, nbr):
        return torch.cat([nbr, norm_photons(frames.mean(1, keepdim=True))], 1)

    def fuse_windows(self, ordered, context, illum=None, *, origin=(0, 0)):
        x = torch.cat([ordered, context.to(ordered.dtype)], 1)
        store = self.context_store(x, context, illum, origin)
        if self.frame_readout is not None:
            store = torch.cat([store, F.pad(ordered, (self.P//2,)*4)], dim=1).contiguous(memory_format=torch.channels_last)
        return store


class EmitterNetUNet2(_OrderedFrameWindow, EmitterNetDenseFrame):
    def _init_window_layers(self, widths, head_ch):
        self.encoder = PixelUNet(2, widths if self.frame_unet_ch is None else self.frame_unet_ch, self.frame_ch, self.unet_norm)
        super()._init_window_layers(widths, head_ch)

    def encode_batch(self, frames, *, origin=(0, 0)):
        x = frame_photons(frames)
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.bf16):
            return self.encoder(x, origin)


class EmitterNetDenseDet(EmitterNetDense):
    """Reuse the paired detector's last full-resolution activation (2026-11-21).
    A pointwise projection mixes its learned context with the six raw temporal channels in both
    photon scales, window mean and neighbour maps. One residual block refines the projection.
    The detector already sees pass-2 illumination; a direct, zero-initialized pointwise input also
    exposes the frame phases to the emitter without forcing the detector to retain them.
    At 128x128 with 48 detector channels and width 16, this adds 96.21 M MAC/window in pass 1,
    plus 6.324 M MAC/candidate. Detector GroupNorm and the downsampling grid affect crop sensitivity.
    """
    def __init__(self, ch=16, head_ch=16, bf16=True, illum=False, det_ch=48, T=6, head_blocks=0, readout='psf'):
        self.det_ch = det_ch
        super().__init__(T=T, ch=ch, head_ch=head_ch, bf16=bf16, illum=illum, head_blocks=head_blocks, readout=readout)

    def _init_window_layers(self, ch, head_ch):
        self.cin = nn.Conv2d(self.det_ch + 2 * self.T + 3, ch, 1)
        self.blk = DenseResBlock(ch, 1)
        if self.illum:
            self.cin_il = nn.Conv2d(2 * self.T, ch, 1, bias=False)
            nn.init.zeros_(self.cin_il.weight)
        self.project = nn.Conv2d(ch, head_ch, 1)

    def window_features(self, frames, nbr, illum=None, det_features=None):
        if det_features is None:
            raise ValueError('dense_det requires the feature map from the detector that processed these windows')
        photons = window_photons(frames, nbr)
        dtype = self.amp_dtype if self.bf16 else self.cin.weight.dtype
        x = torch.cat([photons.to(dtype), det_features.to(dtype)], 1)
        with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.bf16):
            h = self.cin(x.contiguous(memory_format=torch.channels_last))
            if self.illum:
                h = h + self.cin_il(illum.contiguous(memory_format=torch.channels_last))
            features = self.project(self.blk(F.gelu(h)))
        return self.feature_store(features, nbr)


def uses_psf(net):
    return getattr(net, 'readout_mode', 'psf') == 'psf'


def z_sigma_scaling(z_range, z_max):
    """(maximum, start) of sigma z for a training with z uniform over z_range, all in px. The maximum is DECODE's 3 z_max;
    the start is the sd of z before anything is known. The fixed 4.5 px cap saturated for good at a z range of 15 px:
    sigma started at 0.29 px, so Lion drove it through the cap, where the sigmoid has no gradient."""
    low, high = z_range
    return 3. * z_max, (high - low) / math.sqrt(12.)


def build_emitter(args, illum, *, with_aux=True):
    net = _build_emitter(args, illum)
    net.dxy_range = float(args.get('dxy_range', 0.5))
    if not math.isfinite(net.dxy_range) or net.dxy_range <= 0:
        raise ValueError('dxy_range must be finite and positive')
    if ('z_sigma_max' in args) != ('z_sigma_start' in args):
        raise ValueError('z_sigma_max and z_sigma_start go together')
    if 'z_sigma_max' in args:
        smax, s0 = float(args['z_sigma_max']), float(args['z_sigma_start'])
        if not 0 < s0 < smax or not math.isfinite(smax):
            raise ValueError('sigma z scaling requires 0 < start < finite maximum')
        net.z_sigma_max, net.z_sigma_start = smax, s0
    if with_aux and args.get('aux_mix', 0):
        if not isinstance(net, EmitterNetDense):
            raise ValueError('--aux_mix requires a dense emitter')
        with torch.random.fork_rng(devices=[]):
            net.aux_layer = nn.Conv2d(net.condition.out_channels, 1 + 2 * (3 + net.T), 1)
            nn.init.constant_(net.aux_layer.bias[:1], -4.)
    return net


def aux_state(net, state):
    """Warm starts may add or remove the training-only projection."""
    if hasattr(net, 'aux_layer') and 'aux_layer.weight' not in state:
        return dict(state, **{'aux_layer.' + k: v for k, v in net.aux_layer.state_dict().items()})
    if not hasattr(net, 'aux_layer') and 'aux_layer.weight' in state:
        return {k: v for k, v in state.items() if not k.startswith('aux_layer.')}
    return state


class SharedFrameEmitter(_OrderedFrameWindow, EmitterNetDenseDet):
    """Fuse the ordered native-grid features already evaluated by the paired detector."""
    def window_features(self, frames, nbr, illum=None, det_features=None, *, origin=(0, 0)):
        expected = (*frames.shape[:2], self.frame_ch, *frames.shape[-2:])
        if det_features is None or det_features.shape != expected:
            raise ValueError(f'shared_unet2 requires paired detector frame features shaped {expected}')
        ordered = det_features.flatten(1, 2)
        if not self.bf16:
            ordered = ordered.float()  # detector inference may have cached bfloat16 features
        return self.fuse_windows(ordered, self.window_context(frames, nbr), illum, origin=origin)


def _build_emitter(args, illum):
    free = args.get('readout') == 'free'
    trunk = args.get('trunk', 'unet2' if free else 'dense')
    if args.get('unet_norm', 'pixel') != 'pixel' and trunk not in ('unet1', 'unet2', 'shared_unet2'):
        raise ValueError('--unet_norm batch requires a U-Net trunk')
    arch = args.get('emitter_arch', 'dense' if 'trunk' in args or free else 'patch')
    ch = args.get('ch')
    if ch is None:
        ch = 16 if arch in ('dense_frame', 'dense_det') else 96
    kw = dict(T=int(args.get('T', 6)), ch=ch, bf16=bool(args.get('bf16', 1)), illum=illum)
    if trunk != 'dense' and arch != 'dense':
        raise ValueError(f'trunk {trunk!r} requires --emitter_arch dense')
    if arch == 'patch':
        if args.get('readout', 'psf') != 'psf':
            raise ValueError('the patch emitter requires --readout psf')
        return EmitterNet(**kw)
    kw.update(head_ch=args.get('head_ch', 16), head_blocks=args.get('head_blocks', 0), readout=args.get('readout', 'psf'))
    if arch == 'dense_det':
        return EmitterNetDenseDet(det_ch=args.get('det_ch', 48), **kw)
    if arch == 'dense_frame':
        return EmitterNetDenseFrame(**kw)
    if arch == 'dense':
        if trunk in ('unet1', 'unet2', 'shared_unet2'):
            kw['unet_norm'] = args.get('unet_norm', 'pixel')
            kw['ch'] = args.get('unet_ch', UNET_CH)
            if len(kw['ch']) != 3 or min(kw['ch']) < 1 or args.get('frame_ch', FRAME_CH) < 1:
                raise ValueError('U-Net widths must be positive, with three values for --unet_ch')
            if trunk in ('unet2', 'shared_unet2'):
                frame_widths = args.get('frame_unet_ch')
                if frame_widths is not None and (len(frame_widths) != 3 or min(frame_widths) < 1):
                    raise ValueError('expected three positive widths for --frame_unet_ch')
                model_cls = SharedFrameEmitter if trunk == 'shared_unet2' else EmitterNetUNet2
                model = model_cls(frame_ch=args.get('frame_ch', FRAME_CH), frame_unet_ch=frame_widths, plain=args.get('plain', False), **kw)
                if free and ('free_photon_limit' in args or 'free_photon_start' in args):
                    limit = float(args.get('free_photon_limit', model.free_photon_limit.item()))
                    start = float(args.get('free_photon_start', 680. if args.get('plain') else 90.))
                    if not 0 < start < limit or not math.isfinite(limit):
                        raise ValueError('free photon scaling requires 0 < start < finite limit')
                    model.free_photon_limit.fill_(limit)
                    model.free_mean_bias.fill_(math.log(start / (limit - start)))
                return model
            return EmitterNetUNet1(**kw)
        if trunk != 'dense':
            raise ValueError(f'Unknown trunk {trunk!r}')
        return EmitterNetDense(**kw)
    raise ValueError(f'Unknown emitter_arch {arch!r}')


def pad_out(sd, head):
    """state dict of an earlier head layout -> the current one: a 2D head (no z rows, no C rows) or a 3D head without the joint
    C rows gets zero rows appended (exactly its outputs: z = 0 at the focal plane, s_z|xy = exp(-1.25) px, b = 0; C = 0);
    a current state dict is returned unchanged"""
    n = head.out.weight.shape[0]
    if sd['out.weight'].shape[0] == n: return sd
    sd = dict(sd); k = n - sd['out.weight'].shape[0]
    assert k in (head.NC, head.NZ + head.NC), f"out layer {sd['out.weight'].shape[0]} rows, expected {n}, {n - head.NC} or {n - head.NZ - head.NC}"
    sd['out.weight'] = torch.cat([sd['out.weight'], sd['out.weight'].new_zeros(k, sd['out.weight'].shape[1])])
    sd['out.bias'] = torch.cat([sd['out.bias'], sd['out.bias'].new_zeros(k)])
    return sd


def is_3d(sd, T=6):
    """True for a state dict of a 3D head (the z rows of the out layer exist; with or without the joint C rows); T = window
    length of the network (6; plain SMLM 3)"""
    nt = T * (T + 1) // 2; n0 = T + nt + 4 + T + EmitterNet.NZ
    return sd['out.weight'].shape[0] in (n0, n0 + 2 * T)


def is_joint(sd, T=6):
    """True for a state dict with the joint prior / intensity covariance rows (C)"""
    nt = T * (T + 1) // 2
    return sd['out.weight'].shape[0] == T + nt + 4 + T + EmitterNet.NZ + 2 * T


def nll_full(Ig, I, L):
    e = (Ig - I)[..., None]
    z = torch.linalg.solve_triangular(L, e, upper=False)[..., 0]
    nll = (0.5 * (z ** 2).sum(1) + torch.log(L.diagonal(dim1=1, dim2=2).abs().clamp(min=1e-6)).sum(1)
           - torch.log((Ig.clamp(min=0).sum(1) / 6 + 30).sqrt()) * 6)
    return nll, z


def nll_joint(Ig, I, L, C, zp):
    """conditional part of the joint (x, y, I) NLL: the intensity NLL given the prior position error, zp [n,2] = (true -
    prior) / (sx, sy) (EmitterNet: Sigma_J = L_J L_J^T, L_J = [[diag(sx, sy), 0], [C, L]]). The joint NLL = the x, y prior NLL +
    this. The constant term is that of nll_full (depends on Ig only). -> per target [n], whitened residual [n,T]"""
    e = (Ig - I - (C * zp[:, None, :]).sum(-1))[..., None]
    z = torch.linalg.solve_triangular(L, e, upper=False)[..., 0]
    nll = (0.5 * (z ** 2).sum(1) + torch.log(L.diagonal(dim1=1, dim2=2).abs().clamp(min=1e-6)).sum(1)
           - torch.log((Ig.clamp(min=0).sum(1) / 6 + 30).sqrt()) * 6)
    return nll, z


def nll_z(out, tx, ty, tz):
    """NLL of the true z given the true x, y under the head's 3D prior (the z | x, y factor of the 3D Gaussian NLL; the x, y
    factor is the 2D prior NLL). x, y of the prior are detached here: the x, y loss stays the 2D one. -> per target [n]"""
    zc = out['z'] + out['bz'][:, 0] * (tx - out['x'].detach()) + out['bz'][:, 1] * (ty - out['y'].detach())
    return 0.5 * ((tz - zc) / out['lsz'].exp()) ** 2 + out['lsz']


def prior_cov(out):
    """3 x 3 covariance of the head's position prior (x, y, z; px^2) [n,3,3] = L_p L_p^T (see EmitterNet)"""
    sx, sy, sz = out['lsxy'][:, 0].exp(), out['lsxy'][:, 1].exp(), out['lsz'].exp()
    L = torch.zeros(len(sx), 3, 3, device=sx.device)
    L[:, 0, 0] = sx; L[:, 1, 1] = sy; L[:, 2, 2] = sz
    L[:, 2, 0] = out['bz'][:, 0] * sx; L[:, 2, 1] = out['bz'][:, 1] * sy
    return L @ L.transpose(1, 2)


def mod_slope(I, Ig):
    """regression slope of the mean-removed (per emitter) network intensities on the mean-removed GT intensities"""
    a = I - I.mean(1, keepdim=True); g = Ig - Ig.mean(1, keepdim=True)
    return float((a * g).sum() / (g * g).sum().clamp(min=1e-9))


# ------------------------------------------------------------------------------------------------ on detector candidates
class PSFCol:
    """unit-sum-free PSF columns on the PP x PP patch: the calibrated PSF of the simulator (sim.psf = simcode.psf.calib_psf, the
    angle average) at z fixed 50 nm, offset off [n, 2] px from the patch centre"""
    def __init__(self, sim, z=0.05):
        self.psf = sim.psf if sim.psf.roisize == PP else sim.psf.resized(PP); self.z = z

    def __call__(self, off):
        with torch.no_grad():
            return self.psf.render(torch.cat([off, torch.full_like(off[:, :1], self.z)], 1))

    def fixed_z(self, check=True):
        """(2026-11-20, speed-tune) a faster function off [n, 2] -> the same templates [n, P, P] for an integrated / cubic
        SplinePSF (torch_psf, 'sep' or 'conv' backend): the z contraction of the spline coefficients is the same for every
        candidate (z fixed), so it is done once (the knot plane at z), and per candidate only the P x P lateral contraction of
        its Lw x Lw block remains (4x fewer coefficients gathered; = SplinePSF._render_sep after the z step). Equal to
        __call__ up to float32 round-off (the z sum is done once instead of per candidate: on the 1809/2 v4 PSF max relative
        difference 1.5e-7, 91 % of the values bit-identical). None for any other PSF type, or when the self-check against
        __call__ on random offsets fails (relative difference > 1e-5)."""
        p = self.psf
        need = ('_knot_coords', '_z_weights', '_lat_weights', 'default_volume', 'Lw', 'nu', 'nv', 'nz', 'S', 'taps', 'spline_index')
        if type(p).__name__ != 'SplinePSF' or not all(hasattr(p, k) for k in need) or not getattr(p, 'integrated', False):
            return None
        try:
            with torch.no_grad():
                if p.spline_index.numel() == 1:
                    K = p.knots.reshape(-1, p.nz, p.nv, p.nu)[int(p.spline_index.reshape(-1)[0])]
                elif p.n_angles and p.angle is not None and not p.has_dipole:
                    K = p.knots.reshape(-1, p.nz, p.nv, p.nu)[int(p.spline_index[p.angle])]
                else:
                    K = p.default_volume()
                if tuple(K.shape) != (p.nz, p.nv, p.nu):
                    return None
                fr, i0 = p._knot_coords(torch.tensor([[0.0, 0.0, self.z]], device=K.device))
                wz = p._z_weights(fr[:, 0], False)[0]
                iz = int(i0[0, 0])
                plane = torch.einsum('z,zvu->vu', wz, K[iz:iz + 4]).contiguous().reshape(-1)
                r = torch.arange(p.Lw, device=K.device)
                pat = (r[:, None] * p.nu + r[None, :]).reshape(-1)
                Lw, S, T, nu, z = p.Lw, p.S, p.taps, p.nu, self.z

                def tmpl(off):
                    pos = torch.cat([off, torch.full_like(off[:, :1], z)], 1)
                    fr, i0 = p._knot_coords(pos)
                    A = plane.index_select(0, ((i0[:, 1] * nu + i0[:, 2])[:, None] + pat).reshape(-1)).reshape(len(off), Lw, Lw)
                    wy = p._lat_weights(fr[:, 1], False); wx = p._lat_weights(fr[:, 2], False)
                    Ax = torch.einsum('nvjt,nt->nvj', A.unfold(2, T, S), wx)
                    return torch.einsum('nijt,nt->nij', Ax.unfold(1, T, S), wy)
                if check:
                    g = torch.Generator(device=K.device).manual_seed(0)
                    off = (torch.rand(256, 2, device=K.device, generator=g) - 0.5) * 3.0
                    a, b = self(off), tmpl(off)
                    if not bool(((a - b).abs().max() <= 1e-5 * a.abs().max()).item()):
                        return None
            return tmpl
        except Exception:
            return None


def detector_maps(det, frames, illum=None, *, return_features=False, origin=(0, 0), encoded=None, track_grad=False):
    from simcode.detector.model import crop_arguments
    kw = crop_arguments(det, origin)
    if encoded is not None:
        kw["encoded"] = encoded
    with torch.set_grad_enabled(track_grad and torch.is_grad_enabled()), torch.autocast('cuda', dtype=torch.bfloat16):
        if return_features:
            return det(frames, illum if det.illum else None, return_features=True, **kw)
        return det(frames, illum, **kw) if det.illum else det(frames, **kw)


def detect_candidates(det, frames, illum=None, k=640):
    """detector -> kept candidates (p >= NBR_PMIN; dict b, iy, ix, x, y, logit) + neighbour maps [B,2,H,W] + the logit map.
    illum [B,2T,H,W]: the illumination maps, used by a pass-2 detector (det.illum)"""
    return candidates_from_maps(detector_maps(det, frames, illum), k)


def candidates_from_maps(dd, k=640):
    from simcode.detector.select import select_subpixel
    lgm = dd['logit'].float(); lgm = lgm[:, 0] if lgm.dim() == 4 else lgm
    c = select_subpixel(lgm, dd['dxy'].float(), k, p_min=NBR_PMIN, radius=0.7)
    kp = torch.isfinite(c['logit'])
    cc = {kk: c[kk][kp] for kk in ('b', 'iy', 'ix', 'x', 'y', 'logit')}
    nbr = nbr_map(lgm, cc['b'], cc['iy'], cc['ix'], cc['x'], cc['y'], cc['logit'])
    return cc, nbr, lgm


def shared_features(net, frames, nbr, illum=None, det_features=None, *, origin=(0, 0)):
    """Build the window store once before iterating over candidate batches."""
    if isinstance(net, EmitterNetDenseDet):
        from simcode.detector.model import crop_arguments
        return net.window_features(frames, nbr, illum, det_features, **crop_arguments(net, origin))
    if isinstance(net, EmitterNetDense):
        from simcode.detector.model import crop_arguments
        return net.window_features(frames, nbr, illum, **crop_arguments(net, origin))


def apply_to_candidates(net, col, frames, illum, b, iy, ix, x, y, nbr, p, features=None, *, det_features=None):
    """the emitter network on candidates (b, pixel iy / ix, detector point x / y, detector p) of the windows frames [B,T,H,W]:
    patches, neighbour patches of nbr (nbr_map), the PSF template col(offset) (col None: Gaussian template), and for a pass-2
    network (net.illum) the illumination patches of illum [B,2T,H,W] (ignored by a pass-1 network). -> the network outputs
    + x, y (prior position, px), x_det, y_det (the detector point)"""
    off = torch.stack([x - ix.float(), y - iy.float()], 1)
    pt = extract_patches(frames, b, iy, ix)
    psf = col(off) if col is not None and uses_psf(net) else None
    if isinstance(net, EmitterNetDense):
        if features is None:
            features = shared_features(net, frames, nbr, illum, det_features)
        st = own_stamp(off, p.float(), iy, ix, *frames.shape[-2:])
        o = net(net.gather(features, b, iy, ix), pt, off, st, psf)
    else:
        nbp = nbr_patches(nbr, b, iy, ix, x, y, p)
        if net.illum:
            o = net(pt, None, off, psf, nbp, extract_patches(illum, b, iy, ix))
        else:
            o = net(pt, None, off, psf, nbp)
    o['x'] = x + o['dxy'][:, 0]; o['y'] = y + o['dxy'][:, 1]
    o['x_det'] = x; o['y_det'] = y          # detector point
    return o


def emitter_z(net, o):
    """the network's z outputs (z, lsz, bz) of o; NaN for a 2D checkpoint (net.z3d False: zero z rows, not an estimate)"""
    r = {k: o[k].float() for k in EMITTER_Z}
    if not getattr(net, 'z3d', True):
        r = {k: torch.full_like(v, float('nan')) for k, v in r.items()}
    return r


# ------------------------------------------------------------------------------------------------ checkpoints
def is_pass2(sd):
    """True for the state dict of a pass-2 network (illumination inputs)"""
    return 'cin_il.weight' in sd


def load(ck):
    """emitter-network checkpoint (path; relative paths resolved in the models directory) -> patch or dense emitter in eval mode
    (net.illum: pass 2; net.z3d: False for a 2D checkpoint, whose z outputs are not estimates)"""
    from simcode.config import resolve
    c = torch.load(resolve(ck), map_location=dev, weights_only=False)
    return _load_checkpoint(c, ck)


def load_pair(detector, emitter):
    """Load the detector saved with a joint emitter, or the supplied standalone detector."""
    from simcode.config import resolve
    from simcode.detector import model as dm
    ck = torch.load(resolve(emitter), map_location=dev, weights_only=False)
    if 'detector' in ck:
        det, _ = dm.from_checkpoint(ck['detector'], emitter, dev)
    else:
        detector = detector or (ck.get('args') or {}).get('detector')
        if not detector:
            raise ValueError('supply the paired detector for this emitter checkpoint')
        det, _ = dm.load(detector, dev)
    return det, _load_checkpoint(ck, emitter)


def _load_checkpoint(c, ck):
    from simcode.config import resolve
    a = c.get('args') or {}
    if 'state' in c and 'psf' in c:            # a 4Pi emitter network (simcode/emitter/fourpi.py, by its arch tag)
        from simcode.emitter import fourpi
        return fourpi.load(resolve(ck))[0]
    if EMITTER_ARCH_TAGS.get(a.get('arch', ARCH), a.get('arch', ARCH)) != ARCH:
        raise ValueError(f"{ck}: emitter network arch {a.get('arch')!r} is not supported (only the neighbour-aware {ARCH!r} network)")
    net = build_emitter(a, is_pass2(c['model']), with_aux=False).to(dev)
    if isinstance(net, EmitterNetDenseDet):
        net.detector_checkpoint = ck if 'detector' in c else a.get('detector')
    net.z3d = is_3d(c['model'], net.T)
    net.load_state_dict(aux_state(net, pad_out(c['model'], net))); net.eval()
    return net
