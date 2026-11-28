"""V1NetD2: the pattern-aware (pass-2) detection network of the V1Net chain (2026-11-28).

A V1Net (simcode.v1net.model: shared per-frame U-Net -> combiner over the window -> Gaussian-mixture head) whose SHARED per-frame
U-Net also gets the estimated illumination of its frame: per frame the two maps of simcode.pattern.illumination.illum_maps
(cos part rel (1 + m cos(.)) - 1, quadrature rel m sin(.)). The illumination enters through `illum_in`, a 1 x 1 conv (2 -> the shared
U-Net's first width, no bias) whose output is added to the output of the shared U-Net's first 1 x 1 conv (unet_shared.inc.conv),
before that layer's BatchNorm: mathematically a first conv with 1 + 2 input channels. `illum_in` is ZERO-initialised, so a V1NetD2
initialised from a V1Net (load_base) gives exactly the V1Net's output (tests/test_v1net_d2.py, TF32 off); it is a separate module so
that the V1Net state_dict loads strictly and the new path can have its own learning rate (train6 stage 'p2det': lr for illum_in,
base_lr for the V1Net modules).

forward(images [B, window, H, W], illum [B, 2 window, H, W] = the cos parts of frames 0..window-1, then the sin parts) -> the V1Net
output layout (unchanged); illum None = zeros (= the V1Net).
"""
import torch
import torch.nn as nn

from .model import V1Net


class V1NetD2(V1Net):
    ILLUM = 2

    def __init__(self, **kw):
        super().__init__(**kw)
        c = self.unet_shared.inc.conv
        self.illum_in = nn.Conv2d(self.ILLUM, c.out_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.illum_in.weight)

    illum_modules = ('illum_in',)

    def load_base(self, state_dict):
        """initialise from a V1Net (stage 'base') state_dict; illum_in stays zero (exactly the V1Net at step 0)"""
        r = self.load_state_dict(state_dict, strict=False)
        assert not r.unexpected_keys and all(k.split('.')[0] in self.illum_modules for k in r.missing_keys), r
        return r

    def illum_frames(self, illum, b, frames, h, w, dtype, device):
        """[B, 2 T, H, W] (cos parts, then sin parts) -> [B T, 2, H, W] (per frame its two maps); None -> zeros"""
        if illum is None:
            return torch.zeros(b*frames, self.ILLUM, h, w, device=device, dtype=dtype)
        return illum.to(dtype).reshape(b, self.ILLUM, frames, h, w).permute(0, 2, 1, 3, 4).reshape(b*frames, self.ILLUM, h, w)

    def shared(self, x, il):
        """the shared per-frame U-Net with the illumination added after its first conv (before BatchNorm / activation)"""
        u = self.unet_shared
        inc = u.inc
        y = inc.conv(x) + self.illum_in(il)
        if inc.batch_norm:
            y = inc.bn(y)
        y = inc.activation(y)
        outputs = []
        for e in u.encoders:
            x1, y = e(y)
            outputs.append(x1)
        for i, d in enumerate(u.decoders):
            y = d(y, outputs[-i - 1]) if d.skip_channel else d(y)
        return u.outc(y)

    def trunk(self, images, illum=None):
        b, frames, h, w = images.shape
        assert frames == self.window
        x = self.prepare_input(images).reshape(b*frames, 1, h, w)
        il = self.illum_frames(illum, b, frames, h, w, x.dtype, x.device)
        x = self.shared(x, il).reshape(b, -1, h, w)
        return self.head(self.unet_combiner(x))

    def forward(self, images, illum=None):
        return self.to_global_coords(self.apply_output_scaling(self.trunk(images, illum)))

