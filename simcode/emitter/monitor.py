"""Emitter training-window reductions. Keep detached scalars on device until logging."""
import torch


class EmitterMonitor:
    def __init__(self, head):
        self.peaks = {}
        self.hits = {}
        self.totals = {}
        self.frames = head.T
        self.mean_bias = getattr(head, 'free_mean_bias', None)
        self.gain = getattr(head, 'free_output_gain', None)
        for name in ('encoder', 'context'):
            unet = getattr(head, name, None)
            if unet is not None:
                for stage in ('input_activation', 'enc0', 'down1', 'enc1', 'down2', 'middle',
                              'up1', 'dec1', 'up0', 'dec0', 'output'):
                    self.watch(getattr(unet, stage), name + '.' + stage)
        self.watch(head.head_blocks if hasattr(head, 'head_blocks') else head.blk, 'head.spatial')
        self.watch(head.mlp, 'head.mlp')
        self.watch(head.out, 'head.output')
        if getattr(head, 'frame_readout', None) is None:
            head.out.register_forward_hook(self.diagonal_bounds)
        else:
            self.watch(head.frame_readout.output, 'head.frame_output')
            head.frame_readout.output.register_forward_hook(self.frame_bounds)

    def frame_bounds(self, module, inputs, q):
        if module.training:
            mu = (self.gain * q[:,:,0].detach() + self.mean_bias).sigmoid()
            self.count('I', (mu==0)|(mu==1))
            sig = (self.gain * q[:,:,1].detach()).sigmoid()
            self.count('L_diag', (sig==0)|(sig==1))

    def maximum(self, key, value):
        self.peaks[key] = torch.maximum(self.peaks[key], value) if key in self.peaks else value

    def watch(self, module, key):
        def record(module, inputs, output):
            if module.training:
                lo, hi = torch.aminmax(output.detach())
                self.maximum('activation_absmax.' + key, torch.maximum(-lo, hi).float())
        module.register_forward_hook(record)

    def count(self, key, mask):
        self.hits[key] = self.hits.get(key, 0) + mask.sum()
        self.totals[key] = self.totals.get(key, 0) + mask.numel()

    def diagonal_bounds(self, module, inputs, q):
        if module.training:
            # Test representable output bounds. The PSF path clamps a raw log multiplier.
            ld = q.detach()[:, self.frames:2 * self.frames]
            self.count('L_diag', ld.abs() >= 4)

    @torch.no_grad()
    def outputs(self, out):
        for key, lo, hi in (('lsxy', -4.5, 0.5), ('lsz', -4., 1.5), ('bz', -5., 5.)):
            value = out[key]
            self.count(key, (value <= lo) | (value >= hi))

    def grad_norm(self, norm):
        self.maximum('grad_norm_preclip_max', norm.detach())

    def flush(self):
        values = dict(self.peaks)
        values.update({'bound_fraction.' + key: hit / self.totals[key] for key, hit in self.hits.items()})
        record = dict(zip(values, torch.stack(list(values.values())).tolist())) if values else {}
        record.setdefault('grad_norm_preclip_max', None)  # all losses in the window were non-finite
        self.peaks.clear()
        self.hits.clear()
        self.totals.clear()
        return record


@torch.no_grad()
def modulation_metrics(pred, truth, isolated):
    from simcode.emitter.model import mod_slope
    delta = pred - truth
    centered = delta - delta.mean(1, keepdim=True)
    noise = (truth.clamp_min(0).mean(1, keepdim=True) + 30).sqrt()
    mr = torch.nn.functional.huber_loss(centered/noise, torch.zeros_like(centered), delta=3.)
    return dict(slope=mod_slope(pred, truth), mr=float(mr),
                slope_iso=mod_slope(pred[isolated], truth[isolated]) if isolated.any() else None,
                frame_rel_med=float((delta.abs()/truth.clamp_min(1)).median()))
