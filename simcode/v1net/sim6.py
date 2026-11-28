"""Live SIM scenes (the m1809 SIMCODE recipe) as 6-frame-window batches for V1Net / V1NetI.

The scene is exactly examples.baselines.decode_replay.SimLive's (simcode.simulate.batches.TrainingBatches + setups.widefield.scene_source,
the stage's stored args.json: v4 per-axis PSF with heights 0..0.7 um, photon_scale 0.8, bgr 0.5-4 / frame, dens 0.0025-0.2, 6 pattern frames
per window with the DMD modulation): 3 windows are simulated (emitter blinking context), the CENTRE window's 6 raw frames are the input.
Labels (SimLive.packet's rule): round(x), round(y) inside the supervised square, window photons >= min_phot (60) and >= min_on frames on.
Live args key "preset" (2026-11-26, optional): absent = the two presets, one per batch (unchanged); "wide" = one training regime, every FOV
drawing its own preset-dependent settings from ranges covering both (simcode.simulate.batches.TrainingBatches preset, acquisition.WIDE).
Units: frames / photons / bg in detected photoelectrons; x, y px (pixel centre = integer), z um; N = 6-frame window sum, N_i = frame i
(photoelectrons that frame, incl. the pattern modulation and the on/off state; gt['phot'] of the simulator), bg = the centre-window background
map summed over the 6 frames at the emitter's pixel.
photon_label (2026-11-24): 'model' (default; the above, the PSF model's total photons) | 'detected': N and N_i are the photons the
simulator puts into the image, gt['phot'] x the mass of the emitter's rendered PSF on the render support (exact per emitter and frame:
AcquisitionSim.record_psf_sum; the v4 PSFs hold ~0.93 of the model photons at z = 0 and ~0.49 at z = 0.7 um on 41 x 41). The label cut
label_min then applies to the detected window photons (an image-visibility cut); the labels also carry N_model (the model-total N).
The FOV crop is not counted (a label next to the FOV edge keeps its full on-support photons).
"""
import torch

from .model import build_targets
from .model_i import build_targets_i

W = 6


class Sim6:
    def __init__(self, args_json, seed, batch=16, size=40, halo=0, device='cuda', illum=False, pert_model='real', label_min=None,
                 photon_label='model', illum_mix=None):
        """label_min: window-photon cut of the labels (None: the SimLive rule, 60); photon_label 'model' | 'detected' (module doc);
        illum_mix (illumination scenes only): None = the pass-2 photon mix 'paper' (unchanged) | 'emitter' = the pass-1 scenes' photon
        draw (simcode.simulate.batches.TrainingBatches.illumination_batch mix)"""
        if illum_mix not in (None, 'paper', 'emitter'):
            raise ValueError(f"illum_mix {illum_mix!r}: None, 'paper' or 'emitter'")
        if illum_mix and not illum:
            raise ValueError('illum_mix needs illum=True')
        self.illum_mix = illum_mix
        if photon_label not in ('model', 'detected'):
            raise ValueError(f"photon_label {photon_label!r}: 'model' or 'detected'")
        self.photon_label = photon_label
        from examples.baselines.decode_replay import SimLive
        self.live = SimLive(args_json, seed, batch, size=size, halo=halo)
        self.illum, self.pert_model = illum, pert_model
        self.mid = 0 if illum else 1          # index of the input window in the scene (illumination scenes: one 6-frame window, see _illum_source)
        if illum:
            self._illum_source(args_json)
        self.halo, self.size, self.batch, self.seed, self.device = self.live.halo, self.live.size, self.live.batch, seed, device
        self.min_on, self.min_phot = self.live.min_on, self.live.label_min if label_min is None else float(label_min)
        self.label_min = self.min_phot
        if photon_label == 'detected':
            for rs in self.live.gen.all_rs():
                rs.record_psf_sum = True

    def _illum_source(self, args_json):
        """Stage 3 (pass 2): the scenes of the pass-2 training of the SIMCODE emitter networks (TrainingBatches.illumination_batch: a generic
        illumination pattern in a share 1 - P_STD of the fields of view, the acquisition's own pattern in the rest, pair_curr, 'paper'
        photon mix; ONE 6-frame window: the generic-pattern draw of the simulator is for 6 frames, so no neighbouring windows as blinking context)
        with the same PSF / camera / photon scale / background range / density as the stage-1/2 scenes (the stored args.json)."""
        import json
        from pathlib import Path
        from types import SimpleNamespace
        from simcode import config
        from simcode.setups.widefield import scene_source
        from simcode.simulate.batches import TrainingBatches, parse_bnoise, P_STD
        a = json.loads(Path(args_json).read_text()); L = self.live
        if a.get('preset'): raise ValueError(f"live args preset {a['preset']!r}: not supported by the illumination (pass-2) scenes")
        side = L.size + 2*L.halo
        bgr = tuple(map(float, a['bgr'].split(','))) if a.get('bgr') else None
        gen = TrainingBatches(side, side, L.WINDOW, seed=int(a.get('seed', 0)), bgr=bgr, p_std=P_STD,
                              calib=[config.resolve(c) for c in str(a['calib']).split(',')], bnoise=parse_bnoise(a.get('bnoise', '')),
                              photon_scale=float(a.get('photon_scale', 1.)), bright_tail=not a.get('no_bright_tail', False))
        e = SimpleNamespace(dens=a.get('dens') or '0.0005,0.04', tau=a.get('tau') or '15,80', illum=1, no_illum=0,
                            med=a.get('med') or '40,2500', pair_frac=float(a.get('pair_frac', .25)), readout='free',
                            pert_model=self.pert_model, bnoise=a.get('bnoise', ''), illum_mix=self.illum_mix)
        L.gen = gen; L.source = scene_source(e, gen, emitter=True)
        import torch
        torch.manual_seed(L.generator_seed)

    def scenes(self, n, seed=None):
        with torch.random.fork_rng():
            torch.manual_seed(self.seed if seed is None else seed)
            for _ in range(n):
                with torch.no_grad():
                    sc = self.live.source.batch(self.batch)
                yield sc

    def mixed_scene(self, groups):
        """Draw independent background and modulation settings for each preset subgroup."""
        if getattr(getattr(self.live, 'gen', None), 'preset', None) == 'wide':
            raise ValueError("mix_presets with the 'wide' preset: every FOV already draws its own settings (use mix_presets 1)")
        if type(groups) is not int or not 2 <= groups <= self.batch:
            raise ValueError('mix_presets must be an integer between 2 and batch, or 1 to disable')
        scenes = []
        first = torch.randint(2, ()).item()
        presets = ('0.5nM', '2.5nM')
        for i in range(groups):
            n = self.batch // groups + int(i < self.batch % groups)
            scenes.append(self.live.source.batch(n, preset=presets[(first + i) % 2]))
        offset = 0
        gt = []
        for sc in scenes:
            gt.append(dict(sc['gt'], fov=sc['gt']['fov'] + offset))
            offset += sc['nb']
        combined = dict(nb=offset, gt={k: torch.cat([g[k] for g in gt]) for k in gt[0]})
        for k, v in scenes[0].items():
            if torch.is_tensor(v):
                combined[k] = torch.cat([s[k] for s in scenes])
            elif k not in ('gt', 'nb'):
                combined[k] = [s[k] for s in scenes for _ in range(s['nb'])]
        return combined

    def training_scenes(self, n, start=0, mix=1):
        """Each absolute update owns its CPU/CUDA stream, including stochastic target construction.
        A saved step is sufficient to resume. Validation length and logging cannot advance the next step.
        """
        with torch.random.fork_rng():
            for step in range(start, start + n):
                # Odd stride permutes 64-bit seeds. The low 32 bits also vary for CUDA.
                torch.manual_seed((self.seed + 0x517cc1b7 + step * 0x9e3779b1) % (1 << 63))
                with torch.no_grad():
                    scene = self.live.source.batch(self.batch) if mix == 1 else self.mixed_scene(mix)
                yield scene

    def labels(self, scene):
        """Flat per-emitter labels of the centre window: dict fov, x, y, z, N, Ni [n, 6], bg, onf, bgi [n, 6] (per-frame bg at the pixel),
        rn2 (read-noise variance at the pixel, e^2) (+ N_model and psf_sum [n, 6] with photon_label 'detected') (tensors on the scene's device)."""
        g, h, mid = scene['gt'], self.halo, self.mid
        sl = slice(mid*W, (mid + 1)*W)
        frames = scene['frames'][:, sl]
        side = frames.shape[-1]
        phot = g['phot'][:, sl]
        n_model = phot.sum(1)
        if self.photon_label == 'detected':
            phot = phot * g['psf_sum'][:, sl]
        n = phot.sum(1)
        onf = g['onf'][:, sl].sum(1)
        xr, yr = g['x'].round(), g['y'].round()
        keep = (xr >= h) & (xr < side - h) & (yr >= h) & (yr < side - h) & (n >= self.min_phot) & (onf >= self.min_on)
        bgmap = scene['bg'][:, sl].sum(1)
        fov = g['fov'][keep].long()
        xi, yi = xr[keep].long().clamp(0, side - 1), yr[keep].long().clamp(0, side - 1)
        out = dict(fov=fov, x=g['x'][keep], y=g['y'][keep], z=g['z'][keep], N=n[keep], Ni=phot[keep], onf=onf[keep],
                   bg=bgmap[fov, yi, xi])
        # per-frame background at the emitter's pixel [n, 6] and the read-noise variance there [n] (the per-frame intensity CRLB of tb.py)
        out['bgi'] = scene['bg'][:, sl][fov, :, yi, xi]
        if scene.get('rn') is not None:
            out['rn2'] = scene['rn'][fov, 0, yi, xi].float()**2
        if self.photon_label == 'detected':
            out['N_model'] = n_model[keep]
            out['psf_sum'] = g['psf_sum'][:, sl][keep]          # [n, 6] detected / model photons per frame
        return out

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

    def illumination(self, scene):
        """[B, 12, H, W] illumination input of the centre window: the TRUE pattern of its 6 frames perturbed with the pattern-estimation
        error model (self.pert_model, simcode.pattern.illumination.MODELS) as in the pass-2 training of the SIMCODE emitter networks."""
        from simcode.pattern import illumination as IL
        patt = scene['patt'][:, self.mid*W:(self.mid + 1)*W]
        h, w = scene['frames'].shape[-2:]
        return IL.illum_maps(IL.perturb(patt, h, w, 1.0, self.pert_model), h, w)

    def bg_frames(self, scene):
        """[B, 6, H, W] true per-frame background map of the input window (photoelectrons / px / frame): the simulator's expected
        background of every frame (AcquisitionSim.background: per-FOV level x per-angle factor x per-frame jitter, + the temporal
        fluctuation fields in 'fluct' mode), i.e. the background part of the Poisson mean of the rendered frames. Summed over the 6 frames
        it is the window map of the 'bg' labels."""
        return scene['bg'][:, self.mid*W:(self.mid + 1)*W].float()

    def angles(self, scene):
        """[B, 6] pattern angle (step // 3) of every frame of the input window."""
        return (scene['steps'][:, self.mid*W:(self.mid + 1)*W]//3).long()

    def supervised_grid(self, tensor):
        h = self.halo
        return tensor[..., h:-h, h:-h] if h else tensor

    def make(self, scene, intensities=False, bg_frames=1):
        """-> (frames [B, 6, H, W], targets). targets: base (x, y, z, bg, N) or, with intensities, + N_0..N_5 (build_targets_i);
        bg_frames > 1 (V1Net(bg_frames=6)): targets = (those GMM targets, the per-frame bg maps [B, 6, H, W], self.bg_frames)."""
        lab = self.labels(scene)
        frames = scene['frames'][:, self.mid*W:(self.mid + 1)*W].float()
        act, p = self.pad(lab, len(frames))
        xyz = torch.stack([p['x'], p['y'], p['z']], -1)
        if intensities:
            t = build_targets_i(act, xyz, p['bg'], p['N'], p['Ni'])
            f = (frames, self.illumination(scene)) if self.illum else frames
        else:      # base targets; illumination scenes: + the illumination input (the pattern-aware detection network, V1NetD2)
            t = build_targets(act, xyz, p['bg'], p['N'])
            f = (frames, self.illumination(scene)) if self.illum else frames
        if bg_frames > 1:
            t = (t, self.supervised_grid(self.bg_frames(scene)))
        return f, t
