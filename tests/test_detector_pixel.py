"""Native-grid registration, finite context and checkpoint compatibility (2026-11-21)."""
import pytest
import tempfile
import unittest
from pathlib import Path

import torch

from simcode.detector import model as DM
from simcode.detector.train import eval_pattern_hold, load_for_training
from simcode.emitter import model as EM
from simcode.pattern.illumination import illum_maps
from simcode.processing.inference_fast import QueuedFront


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
class TestPixelDetector(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(507)
        self.old_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        torch.backends.cudnn.allow_tf32 = self.old_tf32

    @torch.no_grad()
    def test_checkpoint_and_training_init(self):
        x = torch.rand(1, 6, 43, 45, device='cuda')
        il = torch.rand(1, 12, 43, 45, device='cuda')
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            for norm in ('group', 'pixel'):
                args = dict(ch=[8, 16, 24], stem_ch=8)
                if norm == 'pixel':
                    args['norm'] = norm
                net = DM.build(args).cuda().eval()
                count = sum(isinstance(m, torch.nn.GroupNorm) for m in net.modules())
                self.assertEqual(count, 8 if norm == 'group' else 0)
                ck = Path(tmp)/'det.pt'
                torch.save(dict(args=args, model=net.state_dict()), ck)
                restored, _ = DM.load(ck)
                p2 = load_for_training(ck, True).eval()
                self.assertEqual(p2.norm, norm)
                a = net(x, origin=(3, 2), return_features=True)
                b = restored(x, origin=(3, 2), return_features=True)
                c = p2(x, il, origin=(3, 2), return_features=True)
                for k in a:
                    self.assertTrue(torch.equal(a[k], b[k]))
                    torch.testing.assert_close(c[k], a[k], atol=1e-5, rtol=1e-5)
                if norm == 'group':
                    self.assertTrue(torch.equal(a['logit'], net(x)['logit']))

    def test_heldout_crowding_counts(self):
        class Peaks(torch.nn.Module):
            illum = False

            def forward(self, x):
                logits = torch.full_like(x[:, 0], -20)
                logits[0, 10, [10, 12, 14]] = 5  # two true detections, one false in the same crowding bin
                logits[1, 17, 10] = 5            # false detection in an empty window
                return dict(logit=logits, dxy=torch.zeros_like(x[:, :2]))

        gt = dict(x=torch.tensor([10., 12.]), y=torch.tensor([10., 10.]), fov=torch.zeros(2, dtype=torch.long),
                  onf=torch.ones(2, 6), phot=torch.full((2, 6), 100.))
        h = dict(frames=torch.zeros(2, 6, 32, 32, device='cuda'), nb=2, gt=gt)
        metrics = eval_pattern_hold(Peaks(), [h], by_nn=True)
        self.assertEqual(metrics['by_nn']['nn1.5-2.5'], dict(matched=2, targets=2, recall=1., fp=1, fp_per_win=.5))
        self.assertEqual(metrics['fp_empty_window'], 1)
        self.assertEqual(metrics['fp_per_win'], 1.)

    @torch.no_grad()
    def test_queued_phase(self):
        # Odd non-square padding inside a square loaded crop. Check that padding never enters NMS.
        x = torch.rand(12, 35, 35, device='cuda') * 100
        starts = [0, 3, 6]
        origin = (17, 26)
        for pass2 in (False, True):
            det = DM.Detector(ch=(8, 16, 24), illum=pass2, norm='pixel').cuda().eval()
            det.head[-1].bias[0] = 3
            emitter = EM.EmitterNetDenseDet(det_ch=8, illum=pass2).cuda().eval()
            front = QueuedFront(det, {'h': emitter}, None)
            pw = torch.rand(3, 6, 5, device='cuda') if pass2 else None
            out = front.run(x, starts, 9, pw, det_batch=2, emitter_batch=8, origin=origin)
            for i in (0, 2):
                fr = torch.stack([x[s:s+6] for s in starts[i:i+2]])
                il = illum_maps(pw[i:i+2], 35, 35) if pass2 else None
                # Independent oracle: explicitly pad to the world grid, then crop before selection.
                pad = (1, 0, 2, 3)
                pad_image = lambda v: torch.nn.functional.pad(v, pad, mode='replicate')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    dd = det(pad_image(fr), pad_image(il) if pass2 else None)
                maps = {k: v[..., 2:37, 1:36] for k, v in dd.items()}
                cand, _, _ = EM.candidates_from_maps(maps, 9)
                rows = (out['w'] >= i) & (out['w'] < i+2)
                for actual, expected in [('ix','ix'), ('iy','iy'), ('x','x'), ('y','y')]:
                    self.assertTrue(torch.equal(out[actual][rows], cand[expected]))

    @torch.no_grad()
    def test_context_and_phase(self):
        self.check_context_and_phase(False)

    def test_pass2_context_and_phase(self):
        self.check_context_and_phase(True)

    @torch.no_grad()
    def check_context_and_phase(self, pass2):
        # Every pixel of the 64x64 core has its real 64px halo; a bare 64x64 input has no RF-safe pixel.
        det = DM.Detector(norm='pixel', illum=pass2).cuda().eval()
        net = EM.EmitterNetDenseDet(bf16=False, illum=pass2).cuda().eval()
        if pass2:
            det.cin_il.weight.normal_(0, .02)
            net.cin_il.weight.normal_(0, .02)
        for layer in (net.out, net.wmap[-1], net.dmap[-1]):
            layer.weight.normal_(0, .025)
        y, x = torch.meshgrid(torch.arange(246, device='cuda'), torch.arange(250, device='cuda'), indexing='ij')
        bright = (100 + 30*(x%13) + 35*torch.sin(y/3) + torch.rand(1, 6, 246, 250, device='cuda')*50)
        phase = x*.24 + y*.18 + torch.arange(6, device='cuda')[:, None, None]
        illum = torch.cat([phase.cos(), phase.sin()])[None]
        core = torch.rand(1, 6, 64, 64, device='cuda')*40
        ys, xs = torch.tensor([[12, 32, 51], [14, 33, 48]], device='cuda')
        b = torch.zeros_like(xs)

        def read(fr, core_x, core_y, origin, maps):
            il = maps if pass2 else None
            d = det(fr, il, origin=origin, return_features=True)
            ix, iy = xs+core_x, ys+core_y
            off = d['dxy'][b, :, iy, ix]
            logits = d['logit'][b, iy, ix]
            # Compare the same candidate pixels. Use each crop's own logits, offsets and feature map.
            nb = EM.nbr_map(d['logit'], b, iy, ix, ix+off[:, 0], iy+off[:, 1], logits)
            f = net.window_features(fr, nb, il, det_features=d['features'])
            st = EM.own_stamp(off, logits.sigmoid(), iy, ix, *fr.shape[-2:])
            o = net(net.gather(f, b, iy, ix), EM.extract_patches(fr, b, iy, ix), off, st)
            core_slice = (..., slice(core_y, core_y+64), slice(core_x, core_x+64))
            outputs = {k: v[core_slice] for k, v in d.items()}
            outputs['fused'] = f[..., core_y+10:core_y+74, core_x+10:core_x+74]
            outputs.update({f'head_{k}': v for k, v in o.items()})
            return outputs

        def compare(label, a, ref, exact):
            for k, v in a.items():
                delta = v-ref[k]
                self.assertTrue(torch.isfinite(delta).all(), k)
                if exact:
                    torch.testing.assert_close(v, ref[k], atol=2e-5 if k != 'head_I' and k != 'head_I_lin' else 2e-4,
                                               rtol=2e-5, msg=k)
                if k in ('logit', 'dxy', 'features', 'fused', 'head_I', 'head_dxy'):
                    print(label, k, 'rms/max', delta.square().mean().sqrt().item(), delta.abs().max().item())
            if not exact:
                self.assertGreater((a['features']-ref['features']).abs().max().item(), 1e-5)

        for x0, y0 in [(20, 24), (23, 25)]:
            scene = bright.clone()
            scene[..., y0+64:y0+128, x0+64:x0+128] = core
            crop = scene[..., y0:y0+192, x0:x0+192].contiguous()
            crop_il = illum[..., y0:y0+192, x0:x0+192].contiguous()
            ref = read(scene, x0+64, y0+64, (0, 0), illum)
            if x0 % 4 == 0:
                compare('aligned', read(crop, 64, 64, (0, 0), crop_il), ref, True)
                # Measure the bare crop at its centre rather than including the outermost pixels.
                bare = read(core, 0, 0, (0, 0), crop_il[..., 64:128, 64:128])
                for k in ('logit', 'dxy', 'features', 'fused'):
                    delta = (bare[k]-ref[k])[..., 28:36, 28:36]
                    print('bare64 centre', k, 'rms/max', delta.square().mean().sqrt().item(), delta.abs().max().item())
                for k in ('head_I', 'head_dxy'):
                    print('bare64 central candidate', k, 'max', (bare[k][1]-ref[k][1]).abs().max().item())
            else:
                compare('uncorrected', read(crop, 64, 64, (0, 0), crop_il), ref, False)
                compare('pipeline-aligned', read(crop, 64, 64, (x0, y0), crop_il), ref, True)


if __name__ == '__main__':
    unittest.main()
