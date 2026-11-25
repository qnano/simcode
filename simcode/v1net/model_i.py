"""V1NetI: V1Net (window frames -> one set of outputs) plus the intensity branch of the preprint SFLocalizationModel (smlmtorch/nn/sf_model.py).

Stage 2 of the staged training: the base (V1Net trunk + main head, incl. the total window photons N) is trained first; this adds
  * `ie_outc`: ie_input_features * window extra combiner outputs (in the original these are extra rows of the combiner's outc conv;
    kept as a separate 1x1 conv here so that the base state_dict loads strictly, mathematically the same layer),
  * `unet_intensity`: per-frame U-Net on [ie inputs of the frame, shared per-frame features], `output_heads_intensities`: N_i and its sigma.
Outputs per pixel: p, mu(x, y[, z], bg, N, N_0..N_{w-1}), sigma(same), N_i = photoelectrons of frame i of the window incl. the pattern modulation.
With the preprint's use_on_prob = False (no per-frame on-probability, no target mask).
"""
import numpy as np
import torch
import torch.nn as nn

from .model import V1Net
from .unet import UNet, Conv


def unet_hidden(u, x):
    """UNet.forward without the final 1x1 outc conv (so the extra intensity rows can be a separate layer)."""
    x = u.inc(x)
    outputs = []
    for e in u.encoders:
        x1, x = e(x)
        outputs.append(x1)
    for i, d in enumerate(u.decoders):
        x = d(x, outputs[-i - 1]) if d.skip_channel else d(x)
    return x


class V1NetI(V1Net):
    def __init__(self, window=6, unet_intensity_features=(48, 96, 192), ie_input_features=32, output_intensity_features=32,
                 freeze_base=False, **kw):
        super().__init__(window=window, **kw)
        n0 = self.gmm_params                                   # base parameters (x, y, z, bg, N)
        self.n_base, self.n_int = n0, window
        n_shared, n_int = self.unet_shared.outc.out_channels, window
        self.ie_input_features = ie_input_features
        self.param_names = [*self.param_names, *[f'N{i}' for i in range(n_int)]]
        scale = [*self.output_scale[1:1 + n0].tolist(), *[self.output_scale[n0].item()]*n_int]    # intensities scaled like N
        bg_scale = self.output_scale[1 + 2*n0:].tolist()                                           # bg_frames > 1: the per-frame bg maps
        self.gmm_params = n = n0 + n_int
        self.output_scale = torch.tensor([1, *scale, *scale, *bg_scale], dtype=torch.float32)      # replaces the base buffer (non-persistent)
        self.eps_features = 1 + n + np.arange(n)
        self.sigmoid_features = [0, *(1 + n + np.arange(n))]
        self.tanh_features = np.arange(1, n + 1)
        act = nn.ELU()
        self.ie_outc = nn.Conv2d(self.unet_combiner.outc.in_channels, ie_input_features*n_int, kernel_size=1)
        unet_intensity_features = list(unet_intensity_features)
        self.unet_intensity = UNet(n_shared + ie_input_features, unet_intensity_features, unet_intensity_features[0], act, batch_norm=True)
        self.output_heads_intensities = nn.Sequential(
            Conv(unet_intensity_features[0], output_intensity_features*2, activation=nn.ELU(), batch_norm=False),
            nn.Conv2d(output_intensity_features*2, 2, kernel_size=1, stride=1, groups=2))
        self._frozen = False
        for m in (self.ie_outc, self.unet_intensity, self.output_heads_intensities):
            m.apply(self.weight_init)
        if freeze_base:
            self.freeze_base(True)

    def load_base(self, state_dict):
        """Initialise the base trunk / main head from a V1Net (stage 1) state_dict; the intensity part keeps its own init."""
        r = self.load_state_dict(state_dict, strict=False)
        assert not r.unexpected_keys and all(k.split('.')[0] not in self.present_base_modules() for k in r.missing_keys), r
        return r

    def freeze_base(self, on=True):
        """Base frozen: no gradients, BatchNorm in eval mode (also while the module is in train mode)."""
        self._frozen = on
        for name in self.present_base_modules():
            for p in getattr(self, name).parameters():
                p.requires_grad_(not on)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self._frozen:
            for name in self.present_base_modules():
                getattr(self, name).eval()
        return self

    def trunk_i(self, images):
        """-> (main head output [B, 1, 1 + 2 n0, H, W], intensity output [B, 1, 2 w, H, W]) before scaling."""
        b, frames, h, w = images.shape
        assert frames == self.window
        x = self.prepare_input(images).reshape(b*frames, 1, h, w)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self._frozen):
            shared = self.unet_shared(x)                                       # [b*frames, F, h, w]
            hid = unet_hidden(self.unet_combiner, shared.reshape(b, -1, h, w))
            main = self.head(self.unet_combiner.outc(hid))[:, 0]
        ie = self.ie_outc(hid).reshape(b*frames, self.ie_input_features, h, w)
        ie = self.output_heads_intensities(self.unet_intensity(torch.cat([ie, shared], dim=1)))   # [b*frames, 2, h, w]
        return main[:, None], ie.reshape(b, frames*2, h, w)[:, None]

    def forward(self, images):
        main, ie = self.trunk_i(images)
        return self.to_global_coords(self.apply_output_scaling(self.assemble(main, ie)))

    def assemble(self, main, ie):
        """main head [B, 1, 1 + 2 n0 (+ T bg maps), H, W] + intensity heads -> p, mu, N_i, sigma, sigma N_i (, bg_0 .. bg_{T-1})"""
        n0 = self.n_base
        return torch.cat([main[:, :, :1 + n0], ie[:, :, ::2], main[:, :, 1 + n0:1 + 2*n0], ie[:, :, 1::2], main[:, :, 1 + 2*n0:]], dim=2)

    def trunk(self, images):
        raise NotImplementedError('use trunk_i')


class V1NetP2(V1NetI):
    """Pass 2 of the v1 design: the pass-1 intensity estimator (V1NetI) with the illumination pattern as an extra input of its intensity
    U-Net. Per frame two channels (the zero-mean modulation rel (1 + m cos(.)) - 1 and the quadrature rel m sin(.) of the estimated pattern,
    simcode.pattern.illumination.illum_maps) are concatenated to the intensity U-Net's input [ie features of the frame, shared per-frame
    features]; the weights of these extra input channels (first, 1 x 1 conv) are ZERO at the start (load_pass1), so that the output equals the
    pass-1 model's exactly. The base (shared U-Net, combiner, main head: p, x, y, z, bg, N) is frozen in the pass-2 stage (freeze_base), the
    intensity part (ie_outc, unet_intensity, intensity heads) is fine-tuned. forward(images [B, 6, H, W], illum [B, 12, H, W] = cos part of
    frames 0..5, then the sin parts); illum None = zeros."""
    ILLUM = 2

    def __init__(self, **kw):
        super().__init__(**kw)
        c = self.unet_intensity.inc.conv
        new = nn.Conv2d(c.in_channels + self.ILLUM, c.out_channels, kernel_size=1)
        with torch.no_grad():
            new.weight.zero_(); new.bias.copy_(c.bias); new.weight[:, :c.in_channels] = c.weight
        self.unet_intensity.inc.conv = new

    def load_pass1(self, state_dict):
        """Initialise from a V1NetI (stage 2) state_dict; the illumination input weights stay zero."""
        sd = dict(state_dict)
        k = 'unet_intensity.inc.conv.weight'
        if sd[k].shape[1] == self.unet_intensity.inc.conv.weight.shape[1] - self.ILLUM:
            sd[k] = torch.cat([sd[k], torch.zeros(sd[k].shape[0], self.ILLUM, *sd[k].shape[2:], dtype=sd[k].dtype, device=sd[k].device)], 1)
        return self.load_state_dict(sd)

    def trunk_i(self, images, illum=None):
        b, frames, h, w = images.shape
        assert frames == self.window
        x = self.prepare_input(images).reshape(b*frames, 1, h, w)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self._frozen):
            shared = self.unet_shared(x)
            hid = unet_hidden(self.unet_combiner, shared.reshape(b, -1, h, w))
            main = self.head(self.unet_combiner.outc(hid))[:, 0]
        ie = self.ie_outc(hid).reshape(b*frames, self.ie_input_features, h, w)
        if illum is None:
            il = torch.zeros(b*frames, self.ILLUM, h, w, device=images.device, dtype=ie.dtype)
        else:
            il = illum.float().reshape(b, 2, frames, h, w).permute(0, 2, 1, 3, 4).reshape(b*frames, 2, h, w)
        ie = self.output_heads_intensities(self.unet_intensity(torch.cat([ie, shared, il], dim=1)))
        return main[:, None], ie.reshape(b, frames*2, h, w)[:, None]

    def forward(self, images, illum=None):
        main, ie = self.trunk_i(images, illum)
        return self.to_global_coords(self.apply_output_scaling(self.assemble(main, ie)))


def build_targets_i(active, xyz, bg, photons, intensities):
    """GMM targets [B, 1, S, 1 + n]: [active, x, y, z, bg, N, N_0..N_{w-1}]. photons None: without the total N (the original's layout)."""
    cols = [active[..., None], xyz, bg[..., None]] + ([photons[..., None]] if photons is not None else []) + [intensities]
    return torch.cat(cols, dim=-1)[:, None]
