"""V1Net / V1NetLoss: SFLocalizationModel (preprint v1, smlmtorch) without the intensity U-Net. See __init__.py."""
import numpy as np
import torch
import torch.nn as nn

from .gmm_loss import GMMLoss
from .unet import UNet, Conv


def build_targets(active, xyz, bg, photons):
    """GMM targets [batch, 1, max_spots, 1 + 5]: columns [active, x, y, z, bg, N] (the order of V1Net.param_names).
    active [B, S] (0/1), xyz [B, S, 3] (x, y: pixels, pixel centre = integer; z: um), bg [B, S], photons [B, S]."""
    return torch.cat([active[..., None], xyz, bg[..., None], photons[..., None]], dim=-1)[:, None]


class V1NetLoss(nn.Module):
    """The preprint GMM loss (+ count loss) on the centre-frame output; mirrors SFLocalizationModelLoss with num_intensities = 1."""
    def __init__(self, param_names, **gmm_kwargs):
        super().__init__()
        self.param_names = param_names
        self.gmm_loss = GMMLoss(len(param_names), **gmm_kwargs)
        self.last = {}

    def forward(self, model_output, targets):
        return self.gmm_loss(model_output, targets).mean()


class V1Net(nn.Module):
    """Shared per-frame U-Net -> combiner U-Net over the window -> main output head (grouped 1x1 convs, one group per output).
    Input [batch, window, H, W]; output [batch, 1, 1 + 2 * n_params, H, W] = p, mu(x, y[, z], bg, N), sigma(...), global pixel
    coordinates (x column index, y row index, pixel centre = integer), parameters scaled to physical units like the original.

    cov: a stored kwarg of the removed full-covariance head (cov 'full_xyz', docs/DESIGN_HISTORY.md); only None is accepted.

    bg_frames / bg_init: stored kwargs of the removed per-frame background maps (bg_frames > 1, docs/DESIGN_HISTORY.md); only bg_frames 1
    is accepted (bg_init has no effect then).
    """
    def __init__(self, window=3, max_intensity=20000., max_bg=100., xyz_scale=(1., 1., 1.), enable3D=True,
                 unet_shared_features=(48, 96), unet_combiner_features=(48, 96, 192), unet_combiner_output_features=256,
                 output_head_features=32, unet_batch_norm=True, input_scale=0.01, input_offset=3., unet_act=None, bg_frames=1, bg_init=2., cov=None):
        super().__init__()
        if cov is not None:
            raise ValueError(f"V1Net cov {cov!r}: the full-covariance head (cov 'full_xyz') was removed (docs/DESIGN_HISTORY.md)")
        if int(bg_frames) != 1:
            raise ValueError(f'V1Net bg_frames {bg_frames}: the per-frame background maps (bg_frames > 1) were removed (docs/DESIGN_HISTORY.md); 1 only')
        xyz_scale = list(xyz_scale)[:3 if enable3D else 2]
        names = ['x', 'y', 'z'][:len(xyz_scale)]
        self.param_names = [*names, 'bg', 'N']
        param_scale = [*xyz_scale, max_bg, max_intensity]
        self.gmm_params = n = len(param_scale)
        self.window, self.enable3D = window, enable3D
        self.input_scale, self.input_offset = input_scale, input_offset
        self.xy_param_ix = [0, 1]
        self.bg_ix = len(names)                     # index of 'bg' in param_names
        self.n_head = n                             # parameters of the main head layout (x, y[, z], bg, N)
        self.register_buffer('output_scale', torch.tensor([1, *param_scale, *param_scale], dtype=torch.float32), persistent=False)
        self.eps_features = 1 + n + np.arange(n)
        self.sigmoid_features = [0, *(1 + n + np.arange(n))]
        self.tanh_features = np.arange(1, n + 1)
        act = unet_act if unet_act is not None else nn.ELU()
        unet_shared_features, unet_combiner_features = list(unet_shared_features), list(unet_combiner_features)
        self.unet_shared = UNet(1, unet_shared_features, unet_shared_features[0], act, batch_norm=unet_batch_norm)
        self.unet_combiner = UNet(unet_shared_features[0]*window, unet_combiner_features, unet_combiner_output_features, act,
                                  batch_norm=unet_batch_norm)
        main = 1 + 2*n                                   # p, mu, sigma
        self.output_heads_layer_main = nn.Sequential(
            Conv(unet_combiner_output_features, output_head_features*main, activation=nn.ELU(), batch_norm=False),
            nn.Conv2d(output_head_features*main, main, kernel_size=1, stride=1, groups=main))
        self.apply(self.weight_init)

    @staticmethod
    def weight_init(m):                                  # kaiming normal, zero bias (as LocalizationModel.weight_init)
        if type(m) == nn.Conv2d:
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def prepare_input(self, images):
        return ((images.float() - self.input_offset)*self.input_scale)[:, :, None]

    base_modules = ('unet_shared', 'unet_combiner', 'output_heads_layer_main')      # the base (stage-1) modules of every V1Net

    def present_base_modules(self):
        return list(self.base_modules)

    def head(self, feat):
        """combiner output [B, F, H, W] -> raw head output [B, 1, C, H, W] in the output layout (before output scaling)."""
        return self.output_heads_layer_main(feat)[:, None]

    def apply_output_scaling(self, x):
        return self._scale_diagonal(x)

    def _scale_diagonal(self, x):
        x[:, :, self.tanh_features] = x[:, :, self.tanh_features].tanh()
        x[:, :, self.sigmoid_features] = x[:, :, self.sigmoid_features].sigmoid()
        x[:, :, self.eps_features] = torch.clip(x[:, :, self.eps_features], min=0) + 1e-3     # DECODE trick: no near-zero sigmas
        return x*self.output_scale[None, None, :, None, None]

    def to_global_coords(self, output):
        _, _, _, height, width = output.shape
        output = output.clone()
        output[:, :, 1 + self.xy_param_ix[1]] += torch.arange(height, dtype=torch.float32, device=output.device)[None, None, :, None]
        output[:, :, 1 + self.xy_param_ix[0]] += torch.arange(width, dtype=torch.float32, device=output.device)[None, None, None, :]
        return output

    def trunk(self, images):
        """Shared per-frame features -> combiner -> main head (before output scaling). images [B, window, H, W]."""
        b, frames, h, w = images.shape
        assert frames == self.window
        x = self.prepare_input(images).reshape(b*frames, 1, h, w)
        x = self.unet_shared(x).reshape(b, -1, h, w)
        return self.head(self.unet_combiner(x))

    def forward(self, images):
        return self.to_global_coords(self.apply_output_scaling(self.trunk(images)))

    def create_loss(self, **gmm_kwargs):
        return V1NetLoss(self.param_names, **gmm_kwargs)
