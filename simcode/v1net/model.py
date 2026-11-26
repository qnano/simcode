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
    """The preprint GMM loss (+ count loss) on the centre-frame output; mirrors SFLocalizationModelLoss with num_intensities = 1.

    bg_frames > 1 (V1Net(bg_frames=T)): the background is NOT a GMM parameter; the GMM runs over the other parameters (x, y, z, N[, N_i])
    and the T per-frame background maps (output channels 1 + 2 n ... 1 + 2 n + T - 1) get a separate per-pixel, per-frame least-squares
    term, Poisson-weighted (the weighting of the emitter / patch-intensity trainers):
        L_bg = bg_loss_weight x sum_t mean_pixels (bg_t - bg_true,t)^2 / (bg_true,t + 1)      (per image, added to the GMM loss)
    targets is then a tuple (GMM targets [B, 1, S, 1 + n] with the bg column (ignored), true per-frame bg maps [B, T, H, W])."""
    def __init__(self, param_names, bg_frames=1, bg_loss_weight=1., cov=None, **gmm_kwargs):
        super().__init__()
        self.cov = cov
        self.param_names, self.bg_frames, self.bg_loss_weight = param_names, bg_frames, float(bg_loss_weight)
        if bg_frames > 1:
            keep = [i for i, nm in enumerate(param_names) if nm != 'bg']
            n = len(param_names)
            fch = torch.tensor([0, *[1 + i for i in keep], *[1 + n + i for i in keep]])
            tch = torch.tensor([0, *[1 + i for i in keep]])
            self.gmm_loss = GMMLoss(len(keep), which_feature_chan=fch, which_target_chan=tch, **gmm_kwargs)
        else:
            self.gmm_loss = GMMLoss(len(param_names), **gmm_kwargs)
        self.last = {}

    def bg_loss(self, model_output, bg_true):
        """per image [B]: sum_t mean_pixels (bg_t - bg_true,t)^2 / (bg_true,t + 1) (unweighted)."""
        n = len(self.param_names)
        bt = model_output[:, 0, 1 + 2*n:1 + 2*n + self.bg_frames]
        return (((bt - bg_true)**2)/(bg_true + 1.)).mean((2, 3)).sum(1)

    def forward(self, model_output, targets):
        partial = model_output[:, :, -3:] if self.cov else None
        if self.bg_frames == 1:
            features = model_output[:, :, :-3] if self.cov else model_output
            return self.gmm_loss(features, targets, partial=partial).mean()
        targets, bg_true = targets
        g = self.gmm_loss(model_output[:, :, :1 + 2*len(self.param_names)], targets, partial=partial).mean()
        b = self.bg_loss(model_output, bg_true).mean()
        self.last = dict(gmm=float(g.detach()), bg=float(b.detach()))
        return g + self.bg_loss_weight*b


class V1Net(nn.Module):
    """Shared per-frame U-Net -> combiner U-Net over the window -> main output head (grouped 1x1 convs, one group per output).
    Input [batch, window, H, W]; output [batch, 1, 1 + 2 * n_params, H, W] = p, mu(x, y[, z], bg, N), sigma(...), global pixel
    coordinates (x column index, y row index, pixel centre = integer), parameters scaled to physical units like the original.

    cov='full_xyz' appends three dimensionless partial correlations (xy, xz, yz given x) after all legacy channels.
    Pass the model to infer.window_rows to decode this layout. Sigma channels always contain marginal SDs.

    bg_frames = T > 1 (default 1 = the original): the background is T per-pixel maps, one per input frame (photoelectrons / px in that
    frame), from a separate head (shared 1x1 conv + grouped 1x1 conv, one group per frame, tanh x max_bg / T like the bg mean of the
    original; initialised to ~bg_init per frame: last-layer weights x 0.01, bias atanh(bg_init T / max_bg)), trained by least squares
    (V1NetLoss), no sigma, not in the Gaussian mixture. The main head then predicts p, mu, sigma of
    the other parameters only. The output keeps the original layout and appends the maps:
    [B, 1, 1 + 2 n + T, H, W] = p, mu(x, y, z, bg, N), sigma(x, y, z, bg, N), bg_0 .. bg_{T-1}, with mu_bg = sum_t bg_t (the window
    background, as before) and sigma_bg = 0 (no sigma).
    """
    def __init__(self, window=3, max_intensity=20000., max_bg=100., xyz_scale=(1., 1., 1.), enable3D=True,
                 unet_shared_features=(48, 96), unet_combiner_features=(48, 96, 192), unet_combiner_output_features=256,
                 output_head_features=32, unet_batch_norm=True, input_scale=0.01, input_offset=3., unet_act=None, bg_frames=1, bg_init=2., cov=None):
        super().__init__()
        if cov not in (None, 'full_xyz') or (cov and (not enable3D or len(xyz_scale) < 3)):
            raise ValueError("cov must be None or 'full_xyz' with three spatial dimensions")
        if cov and not all(np.isfinite(s) and s > 0 for s in xyz_scale[:3]):
            raise ValueError('full_xyz requires positive finite xyz scales')
        self.cov = cov
        self.bg_frames = T = int(bg_frames)
        if T not in (1, window):
            raise ValueError(f'bg_frames {bg_frames}: 1 (one window map) or the window ({window}, one map per frame)')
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
        bg_scale = [max_bg/T]*T if T > 1 else []
        self.register_buffer('output_scale', torch.tensor([1, *param_scale, *param_scale, *bg_scale], dtype=torch.float32), persistent=False)
        self.eps_features = 1 + n + np.arange(n)
        self.sigmoid_features = [0, *(1 + n + np.arange(n))]
        self.tanh_features = np.arange(1, n + 1)
        act = unet_act if unet_act is not None else nn.ELU()
        unet_shared_features, unet_combiner_features = list(unet_shared_features), list(unet_combiner_features)
        self.unet_shared = UNet(1, unet_shared_features, unet_shared_features[0], act, batch_norm=unet_batch_norm)
        self.unet_combiner = UNet(unet_shared_features[0]*window, unet_combiner_features, unet_combiner_output_features, act,
                                  batch_norm=unet_batch_norm)
        main = 1 + 2*n if T == 1 else 1 + 2*(n - 1)     # p, mu, sigma (bg_frames > 1: without bg)
        self.output_heads_layer_main = nn.Sequential(
            Conv(unet_combiner_output_features, output_head_features*main, activation=nn.ELU(), batch_norm=False),
            nn.Conv2d(output_head_features*main, main, kernel_size=1, stride=1, groups=main))
        if T > 1:                                        # per-frame background maps
            self.output_heads_bg = nn.Sequential(
                Conv(unet_combiner_output_features, output_head_features*T, activation=nn.ELU(), batch_norm=False),
                nn.Conv2d(output_head_features*T, T, kernel_size=1, stride=1, groups=T))
        self.apply(self.weight_init)
        if T > 1:            # start near a typical background (bg_init photoelectrons / px / frame) instead of random +-max_bg / T maps
            last = self.output_heads_bg[1]
            with torch.no_grad():
                last.weight.mul_(0.01); last.bias.fill_(float(np.arctanh(min(bg_init*T/max_bg, 0.99))))

        if cov:
            self.cov_head = nn.Conv2d(unet_combiner_output_features, 3, 1)
            nn.init.zeros_(self.cov_head.weight)
            nn.init.zeros_(self.cov_head.bias)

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
        """base_modules + the per-frame bg head of a bg_frames > 1 model"""
        return [*self.base_modules, *(['output_heads_bg'] if hasattr(self, 'output_heads_bg') else []), *(['cov_head'] if self.cov else [])]

    def head(self, feat):
        """combiner output [B, F, H, W] -> raw head output [B, 1, C, H, W] in the output layout (before output scaling).
        bg_frames > 1: the main head's p, mu, sigma with zero placeholders in the bg mu / sigma columns (set by apply_output_scaling),
        then the T raw per-frame background maps."""
        main = self.output_heads_layer_main(feat)
        if self.bg_frames > 1:
            n, k = self.n_head, self.bg_ix
            z = torch.zeros_like(main[:, :1])
            m = n - 1
            main = torch.cat([main[:, :1 + k], z, main[:, 1 + k:1 + m + k], z, main[:, 1 + m + k:], self.output_heads_bg(feat)], 1)
        if self.cov:
            main = torch.cat((main, self.cov_head(feat)), 1)
        return main[:, None]

    def apply_output_scaling(self, x):
        if self.cov:
            partial = 0.95 * x[:, :, -3:].float().tanh()
            x = x[:, :, :-3].clone()
            return torch.cat((self._scale_diagonal(x), partial), 2)
        return self._scale_diagonal(x)

    def _scale_diagonal(self, x):
        T, n = self.bg_frames, self.gmm_params
        if T > 1:
            bt = x[:, :, 1 + 2*n:].tanh()*self.output_scale[None, None, 1 + 2*n:, None, None]
            x = x[:, :, :1 + 2*n]
        x[:, :, self.tanh_features] = x[:, :, self.tanh_features].tanh()
        x[:, :, self.sigmoid_features] = x[:, :, self.sigmoid_features].sigmoid()
        x[:, :, self.eps_features] = torch.clip(x[:, :, self.eps_features], min=0) + 1e-3     # DECODE trick: no near-zero sigmas
        if T == 1:
            return x*self.output_scale[None, None, :, None, None]
        x = x*self.output_scale[None, None, :1 + 2*n, None, None]
        k = self.bg_ix
        x = torch.cat([x[:, :, :1 + k], bt.sum(2, keepdim=True), x[:, :, 2 + k:1 + n + k], torch.zeros_like(bt[:, :, :1]),
                       x[:, :, 2 + n + k:], bt], 2)
        return x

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

    def create_loss(self, bg_loss_weight=1., **gmm_kwargs):
        return V1NetLoss(self.param_names, bg_frames=self.bg_frames, bg_loss_weight=bg_loss_weight, cov=self.cov, **gmm_kwargs)
