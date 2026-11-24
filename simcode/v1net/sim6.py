"""Live SIM scenes (the m1809 SIMCODE recipe) as 6-frame-window batches for V1Net / V1NetI.

The scene is exactly examples.baselines.decode_replay.SimLive's (simcode.simulate.batches.TrainingBatches + setups.widefield.scene_source,
the stage's stored args.json: v4 per-axis PSF with heights 0..0.7 um, photon_scale 0.8, bgr 0.5-4 / frame, dens 0.0025-0.2, 6 pattern frames
per window with the DMD modulation): 3 windows are simulated (emitter blinking context), the CENTRE window's 6 raw frames are the input.
Labels (SimLive.packet's rule): round(x), round(y) inside the supervised square, window photons >= min_phot (60) and >= min_on frames on.
Units: frames / photons / bg in detected photoelectrons; x, y px (pixel centre = integer), z um; N = 6-frame window sum, N_i = frame i
(photoelectrons that frame, incl. the pattern modulation and the on/off state; gt['phot'] of the simulator), bg = the centre-window background
map summed over the 6 frames at the emitter's pixel.
"""
import torch

from .model import build_targets
from .model_i import build_targets_i

W = 6


class Sim6:
    def __init__(self, args_json, seed, batch=16, size=40, halo=0, device='cuda'):
        from examples.baselines.decode_replay import SimLive
        self.live = SimLive(args_json, seed, batch, size=size, halo=halo)
        self.halo, self.size, self.batch, self.seed, self.device = self.live.halo, self.live.size, self.live.batch, seed, device
        self.min_on, self.min_phot = self.live.min_on, self.live.label_min
        self.label_min = self.min_phot

    def scenes(self, n, seed=None):
        torch.manual_seed(self.seed if seed is None else seed)
        for _ in range(n):
            with torch.no_grad():                      # leave no_grad before yielding: the consumer trains
                sc = self.live.source.batch(self.batch)
            yield sc

    def labels(self, scene):
        """Flat per-emitter labels of the centre window: dict fov, x, y, z, N, Ni [n, 6], bg, onf (tensors on the scene's device)."""
        g, h, mid = scene['gt'], self.halo, 1
        sl = slice(mid*W, (mid + 1)*W)
        frames = scene['frames'][:, sl]
        side = frames.shape[-1]
        phot = g['phot'][:, sl]
        n = phot.sum(1)
        onf = g['onf'][:, sl].sum(1)
        xr, yr = g['x'].round(), g['y'].round()
        keep = (xr >= h) & (xr < side - h) & (yr >= h) & (yr < side - h) & (n >= self.min_phot) & (onf >= self.min_on)
        bgmap = scene['bg'][:, sl].sum(1)
        fov = g['fov'][keep].long()
        xi, yi = xr[keep].long().clamp(0, side - 1), yr[keep].long().clamp(0, side - 1)
        return dict(fov=fov, x=g['x'][keep] - h, y=g['y'][keep] - h, z=g['z'][keep], N=n[keep], Ni=phot[keep], onf=onf[keep],
                    bg=bgmap[fov, yi, xi])

    @staticmethod
    def pad(lab, b):
        """Flat labels -> padded [B, S, ...] tensors + active mask."""
        fov = lab['fov']
        order = torch.argsort(fov, stable=True)
        fov = fov[order]
        counts = torch.bincount(fov, minlength=b)
        s = max(1, int(counts.max()))
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(len(fov), device=fov.device) - start[fov]
        out = {}
        for k, v in lab.items():
            if k == 'fov':
                continue
            t = torch.zeros((b, s, *v.shape[1:]), dtype=torch.float32, device=v.device)
            t[fov, pos] = v[order].float()
            out[k] = t
        act = torch.zeros(b, s, device=fov.device)
        act[fov, pos] = 1.
        return act, out

    def make(self, scene, intensities=False):
        """-> (frames [B, 6, H, W], targets). targets: base (x, y, z, bg, N) or, with intensities, + N_0..N_5 (build_targets_i)."""
        lab = self.labels(scene)
        frames = scene['frames'][:, W:2*W].float()
        act, p = self.pad(lab, len(frames))
        xyz = torch.stack([p['x'], p['y'], p['z']], -1)
        if intensities:
            return frames, build_targets_i(act, xyz, p['bg'], p['N'], p['Ni'])
        return frames, build_targets(act, xyz, p['bg'], p['N'])
