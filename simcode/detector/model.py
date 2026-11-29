"""
The detector network of pass 1 and pass 2 (one class, `Detector`; the pass-2 detector is the same network with illumination
inputs).

Fully convolutional U-Net (3 levels, residual blocks, GroupNorm) on a T-frame window (photons [B,T,H,W]) -> per pixel of the
native 108 nm grid: detection logit, sub-pixel offset (dx, dy) in [-1.5, 1.5] px relative to the pixel centre, log-sigma
of the offset. Input: a per-frame stem (2 conv layers, weights shared over the frames) -> T x stem_ch channels + the
normalised window mean, fused by the input conv. Normalisation sign(x) log1p(|x| / 30) on photons (layers.blocks.norm_photons);
the window mean uses the same scale.
illum = True (pass 2): the illumination pattern estimated after pass 1 as input (pattern.illumination.illum_maps, [B,2T,H,W]):
  the stem's first conv gets 2 extra input channels per frame (frame_t, cos_t, sin_t), so it can demodulate frame t with its
  own illumination, and the fusion conv gets the 2T illumination maps (cin_il). Trained from a pass-1 detector with these
  extra weights zero (detector.train), i.e. starting exactly at the pass-1 detector.
With norm='pixel' (2026-11-21), each residual block normalizes only its channel vector.
origin=(movie_x, movie_y) aligns the two strided convolutions to the sensor grid. Replicate padding
on both sides is removed before candidate selection, so offsets and illumination retain crop coordinates.
Along either axis a classifier output depends on 97 input pixels. For output phases 0..3 the left
halos are 50,51,48,49 and the right halos are 46,45,48,47 (bilinear upsampling, align_corners=False).
A bare 64x64 training window therefore includes boundary context at every output.
With shared_frame_ch > 0 the photon-only frame U-Net runs first. Its ordered feature maps
feed the emitter and a 1x1 projection for detection. Pass 2 adds phase maps at window fusion.
The shared checkpoint owns the encoder, including its BatchNorm statistics.
Candidate selection: detector/select.py.

Checkpoints ({'model': state dict, 'args': training arguments, 'step'}) are read by load(): pass 1 or pass 2 follows from
the state dict (the illumination weights cin_il), the channel widths and the window length T (default 6; plain 4Pi: 1)
from the args; every detector checkpoint since 2026-11-09 has the native-grid output (args 'up' = 1); since 2026-11-15 the
args carry the tag arch = ARCH.
init_T(net, sd): a T-frame detector from a 6-frame state dict (the input conv's per-frame slots summed: on T identical
frames ... the start equals the 6-frame detector on a window of 6 copies of the frame when T = 1).
"""
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from simcode.layers.blocks import ResBlock, norm_photons
from simcode.util.repeatable import upsample_bilinear2

ARCH = 'detector'       # architecture tag of the checkpoints trained since 2026-11-15 (training args 'arch'; earlier ones carry none)


class Detector(nn.Module):
    def __init__(self, T=6, ch=(48, 96, 160), stem_ch=16, illum=False, dxy_range=1.5, norm='group', shared_frame_ch=0):
        super().__init__()
        self.T, self.illum, self.dxy_range = T, bool(illum), dxy_range
        self.norm = norm
        self.shared_frame_ch = shared_frame_ch
        block = partial(ResBlock, norm=norm)
        c0, c1, c2 = ch
        if shared_frame_ch:
            from simcode.emitter.model import PixelUNet
            self.frame_encoder = PixelUNet(2, (48, 96, 192), shared_frame_ch, 'batch')
            self.stem = nn.Conv2d(shared_frame_ch, stem_ch, 1)
        else:
            self.stem = nn.Sequential(nn.Conv2d(1, stem_ch, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(stem_ch, stem_ch, 3, padding=1), nn.GELU())
        self.cin = nn.Conv2d(T * stem_ch + 1, c0, 3, padding=1)
        self.e0 = nn.Sequential(block(c0), block(c0))
        self.d1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.e1 = nn.Sequential(block(c1), block(c1))
        self.d2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(block(c2, 1), block(c2, 2))
        self.u1 = nn.Conv2d(c2, c1, 1)
        self.r1 = block(c1)
        self.u0 = nn.Conv2d(c1, c0, 1)
        self.r0 = block(c0)
        self.head = nn.Sequential(nn.Conv2d(c0, c0, 3, padding=1), nn.GELU(), nn.Conv2d(c0, 4, 1))
        nn.init.constant_(self.head[-1].bias, 0.0)
        with torch.no_grad():
            self.head[-1].bias[0] = -4.0
        if illum:      # pass 2: the pass-1 layers above (same construction order) + the illumination inputs
            if not shared_frame_ch:
                self.stem[0] = nn.Conv2d(3, stem_ch, 3, padding=1)
            self.cin_il = nn.Conv2d(2 * T, c0, 3, padding=1, bias=False)
            nn.init.zeros_(self.cin_il.weight)

    def load_pass1(self, sd):
        """pass-1 detector state dict -> this pass-2 detector, the illumination weights zero (= the pass-1 detector)"""
        own = self.state_dict()
        for k, v in sd.items():
            if k == 'stem.0.weight':
                w = torch.zeros_like(own[k]); w[:, :1] = v; own[k] = w
            else:
                own[k] = v
        nn.init.zeros_(self.cin_il.weight)
        own['cin_il.weight'] = torch.zeros_like(own['cin_il.weight'])
        self.load_state_dict(own)

    def encode_frames(self, frames, *, origin=(0, 0)):
        from simcode.emitter.model import frame_photons
        # Limit full-resolution U-Net activations for large batches of movie windows.
        if not self.training and len(frames) > 24:
            return torch.cat([self.frame_encoder(frame_photons(block), origin) for block in frames.split(24)])
        return self.frame_encoder(frame_photons(frames), origin)

    def forward(self, frames, illum=None, *, return_features=False, origin=(0, 0), encoded=None):
        """frames [B,T,H,W] photons, illum [B,2T,H,W] (pass 2 only; pattern.illumination.illum_maps) -> dict logit [B,H,W],
        dxy [B,2,H,W] (px, rel. to pixel centre), log_sig [B,H,W]. Optionally expose the native-grid activations used by the final
        classifier (2026-11-21)."""
        if self.illum and illum is None: raise ValueError('a pass-2 detector needs the illumination maps')
        B, T, H, W = frames.shape
        if self.shared_frame_ch and encoded is None:
            encoded = self.encode_frames(frames.reshape(B*T, H, W), origin=origin).reshape(B, T*self.shared_frame_ch, H, W)
        left, top = (origin[0] % 4, origin[1] % 4) if self.norm == 'pixel' else (0, 0)
        ph, pw = (-H - top) % 4, (-W - left) % 4
        if ph or pw or left or top:
            frames = F.pad(frames, (left, pw, top, ph), mode='replicate')
            if self.illum: illum = F.pad(illum, (left, pw, top, ph), mode='replicate')
        m = norm_photons(frames.mean(1, keepdim=True))
        Hp, Wp = frames.shape[-2:]
        if self.shared_frame_ch:
            projected = self.stem(encoded.reshape(B*T, self.shared_frame_ch, H, W)).reshape(B, -1, H, W)
            if ph or pw or left or top:
                projected = F.pad(projected, (left, pw, top, ph), mode='replicate')
            x = self.cin(torch.cat([projected, m], 1))
            if self.illum:
                x = x + self.cin_il(illum)
            x = F.gelu(x)
        elif self.illum:
            f = norm_photons(frames)
            s = self.stem(torch.stack([f, illum[:, :T], illum[:, T:]], 2).reshape(B * T, 3, Hp, Wp)).reshape(B, -1, Hp, Wp)
            x = F.gelu(self.cin(torch.cat([s, m], 1)) + self.cin_il(illum))
        else:
            s = self.stem(norm_photons(frames).reshape(B * T, 1, Hp, Wp)).reshape(B, -1, Hp, Wp)
            x = F.gelu(self.cin(torch.cat([s, m], 1)))
        if self.norm == 'pixel':
            x = x.contiguous(memory_format=torch.channels_last)
        s0 = self.e0(x)
        s1 = self.e1(self.d1(F.gelu(s0)))
        x = self.e2(self.d2(F.gelu(s1)))
        x = upsample_bilinear2(self.u1(F.gelu(x))) + s1
        x = self.r1(x)
        x = upsample_bilinear2(self.u0(F.gelu(x))) + s0
        x = self.r0(x)
        if return_features and not self.shared_frame_ch:
            features = self.head[1](self.head[0](F.gelu(x)))
            o = self.head[2](features)[..., top:top+H, left:left+W]
        else:
            o = self.head(F.gelu(x))[..., top:top+H, left:left+W]
        result = dict(logit=o[:, 0], dxy=torch.tanh(o[:, 1:3]) * self.dxy_range, log_sig=-5.0 + 6.0 * torch.sigmoid(o[:, 3]))
        if return_features:
            result['features'] = (encoded.view(B, T, self.shared_frame_ch, H, W) if self.shared_frame_ch
                                  else features[..., top:top+H, left:left+W])
        return result


def focal_w(logits, label, ign, wpos, gamma=2.0, alpha=0.75):
    """focal loss of the detection logits (label 0 / 1 maps, ign = ignored pixels, wpos = per-pixel positive weights), per positive"""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, label, reduction='none')
    pt = p * label + (1 - p) * (1 - label)
    w = (alpha * label * wpos + (1 - alpha) * (1 - label)) * (~ign).float()
    return (w * (1 - pt) ** gamma * ce).sum() / label.sum().clamp(min=1)


def crop_arguments(det, origin):
    """Only pixel-norm calls need the movie-grid phase. Bounded integers also bound compile variants."""
    if getattr(det, 'norm', 'group') == 'pixel' or getattr(det, 'shared_frame_ch', 0):
        return {'origin': (origin[0] % 4, origin[1] % 4)}
    return {}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build(args=None, illum=False):
    """a new detector with the window length T and channel widths of the training arguments (defaults if absent: T = 6)"""
    args = args or {}
    return Detector(args.get('T', 6), tuple(args.get('ch', (48, 96, 160))), args.get('stem_ch', 16), illum=illum,
                    norm=args.get('norm', 'group'), shared_frame_ch=args.get('shared_frame_ch', 0))


def init_T(net, sd):
    """pass-1 state dict of a detector with another window length -> net (T frames): every weight copied except the
    input conv, whose per-frame stem slots are summed into one and spread evenly over net's T slots (the window-mean
    slot copied). For T = 1 the start is the source detector applied to copies of the frame."""
    own = net.state_dict(); w = sd['cin.weight']; S = net.stem.out_channels if net.shared_frame_ch else net.stem[0].out_channels
    T0 = (w.shape[1] - 1) // S; T = net.T
    for k, v in sd.items():
        if k != 'cin.weight': own[k] = v
    ws = w[:, :T0 * S].reshape(w.shape[0], T0, S, *w.shape[2:]).sum(1) / T
    own['cin.weight'] = torch.cat([ws[:, None].expand(-1, T, -1, -1, -1).reshape(w.shape[0], T * S, *w.shape[2:]), w[:, T0 * S:]], 1)
    net.load_state_dict(own)


def is_pass2(sd):
    """True for the state dict of a pass-2 detector (illumination inputs)"""
    return 'cin_il.weight' in sd


def load(ck, dev='cuda'):
    """detector checkpoint (path; relative paths resolved in the models directory) -> (Detector in eval mode, args).
    net.illum tells whether it needs the illumination maps (pass 2)."""
    from simcode.config import resolve
    c = torch.load(resolve(ck), map_location=dev, weights_only=False)
    return from_checkpoint(c.get('detector', c), ck, dev)


def from_checkpoint(c, ck, dev):
    a = c.get('args') or {}
    if a.get('arch', ARCH) != ARCH or a.get('up', 1) != 1 or a.get('inp', 'stem') != 'stem':
        raise ValueError(f"{ck}: detector arch {a.get('arch')!r} / output grid up={a.get('up')} / input {a.get('inp')!r} is not supported (native grid, per-frame stem)")
    net = build(a, illum=is_pass2(c['model'])).to(dev); net.load_state_dict(c['model']); net.eval()
    return net, a
