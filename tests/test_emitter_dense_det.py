"""Frozen detector sharing and crop sensitivity of dense_det (2026-11-21)."""
import pytest
import tempfile
import unittest
from pathlib import Path

import torch

from simcode.detector.model import Detector
from simcode.emitter import model as EM
from simcode.emitter.heldout import _heldout_outputs
from simcode.emitter.train import load_for_training
from simcode.processing.inference_fast import QueuedFront


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
class TestDetectorFeatures(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(307)

    def test_tap_and_checkpoint(self):
        frames = torch.rand(2, 6, 29, 31, device='cuda') * 100
        il = torch.rand_like(frames).repeat(1, 2, 1, 1)
        args = dict(emitter_arch='dense_det', ch=16, det_ch=8)
        idx = torch.tensor([0, 1], device='cuda')
        y, x = idx + 14, idx + 18
        p = torch.ones_like(x).float()
        for illum in (False, True):
            det = Detector(ch=(8, 16, 24), illum=illum).cuda().eval()
            maps = il if illum else None
            taps = []
            hook = det.head[-1].register_forward_pre_hook(lambda _, a: taps.append(a[0].detach()))
            ref = EM.detector_maps(det, frames, maps)
            hook.remove()
            dd = EM.detector_maps(det, frames, maps, return_features=True)
            self.assertEqual(dd.keys() - ref.keys(), {'features'})
            for k in ref:
                self.assertTrue(torch.equal(dd[k], ref[k]))
            self.assertTrue(torch.equal(dd['features'], taps[0][..., :29, :31]))
            net = EM.build_emitter(args, illum).cuda()
            with torch.no_grad():
                net.out.weight.normal_(0, .03)
            nb = torch.rand_like(frames[:, :2])
            inputs = None, frames, maps, idx, y, x, x.float(), y.float(), nb, p
            out = EM.apply_to_candidates(net, *inputs, det_features=dd['features'])
            out['lsxy'].mean().backward()
            self.assertIsNone(det.head[0].weight.grad)
            self.assertGreater(net.cin.weight.grad[:, -8:].abs().sum().item(), 0)
            self.assertGreater(net.condition.weight.grad.abs().sum().item(), 0)
            if illum:
                self.assertGreater(net.cin_il.weight.grad.abs().sum().item(), 0)
            with tempfile.TemporaryDirectory(dir='.') as tmp, torch.no_grad():
                ck = Path(tmp)/'emitter.pt'
                torch.save(dict(args=args, model=net.state_dict()), ck)
                loaded = EM.load(ck)
                self.assertIs(type(loaded), EM.EmitterNetDenseDet)
                other = EM.apply_to_candidates(loaded, *inputs, det_features=dd['features'])
                for k in out:
                    self.assertTrue(torch.equal(out[k], other[k]))
                if not illum:
                    warm = load_for_training(ck, True, **args)
                    f = loaded.window_features(frames, nb, None, dd['features'])
                    self.assertTrue(torch.equal(f, warm.window_features(frames, nb, il, dd['features'])))

    @torch.no_grad()
    def test_queue_and_heldout(self):
        starts = [0, 3, 6, 9, 12]
        frames = torch.rand(18, 28, 28, device='cuda') * 100
        x = torch.stack([frames[s:s+6] for s in starts])
        for illum in (False, True):
            det = Detector(ch=(8, 16, 24), illum=illum).cuda().eval()
            det.head[-1].bias[0] = 3
            net = EM.EmitterNetDenseDet(bf16=False, det_ch=8, illum=illum).cuda().eval()
            net.out.weight.normal_(0, .02)
            q = QueuedFront(det, {'h': net}, None)
            calls = []
            hook = det.register_forward_hook(lambda m, a, out: calls.append(len(out['features'])))
            pw = torch.rand(5, 6, 5, device='cuda') if illum else None
            r = q.run(frames, starts, 7, pw, det_batch=2, emitter_batch=8)
            hook.remove()
            self.assertEqual(calls, [2, 2, 1])
            from simcode.pattern.illumination import illum_maps
            il = illum_maps(pw, 28, 28) if illum else None
            # Replay the same detector batches and candidate coordinates without the queue.
            for first in range(0, len(x), 2):
                sl = slice(first, first+2)
                m = (r['w'] >= first) & (r['w'] < first+2)
                maps = il[sl] if illum else None
                dd = EM.detector_maps(det, x[sl], maps, return_features=True)
                c, nb, _ = EM.candidates_from_maps(dd, 7)
                args = [c[k] for k in ('b', 'iy', 'ix', 'x', 'y')]
                out = EM.apply_to_candidates(net, None, x[sl], maps, *args, nb,
                                             c['logit'].sigmoid(), det_features=dd['features'])
                for k, v in r['emitters']['h'].items():
                    torch.testing.assert_close(v[m], out[k], rtol=2e-4, atol=.003, msg=k)
            if not illum:
                fr = x[sl].half().float()
                det_map = EM.detector_maps(det, fr, return_features=True)['features']
                b, iy, ix, xs, ys = args
                p = c['logit'].sigmoid()
                psf = torch.full((len(b), 21, 21), 1/441., device='cuda')
                stored = dict(windows=[dict(frames=fr.half(), nbr=nb.half(), b=b, iy=iy, ix=ix, p=p)],
                              off=torch.stack([xs-ix, ys-iy], 1), pt=EM.extract_patches(fr, b, iy, ix), psf=psf)
                expected = EM.apply_to_candidates(net, lambda _: psf, fr, None, *args, nb.half().float(), p,
                                                  det_features=det_map)
                for rows, out in _heldout_outputs(net, stored, 3, det):
                    for k, v in out.items():
                        torch.testing.assert_close(v, expected[k][rows], atol=.003, rtol=2e-4, msg=k)

    @torch.no_grad()
    def test_static_feature_graphs(self):
        det = Detector(ch=(8, 16, 24)).cuda().eval()
        net = EM.EmitterNetDenseDet(det_ch=8).cuda().eval()
        x = torch.rand(2, 6, 32, 32, device='cuda') * 100
        nbr = torch.rand_like(x[:, :2])
        compiled_det = torch.compile(det, backend='eager', dynamic=False, fullgraph=True)
        compiled_trunk = torch.compile(net.window_features, backend='eager', dynamic=False, fullgraph=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            dd = compiled_det(x, return_features=True)
        ref = EM.detector_maps(det, x, return_features=True)
        for k in ref:
            self.assertTrue(torch.equal(dd[k], ref[k]))
        actual = compiled_trunk(x, nbr, None, dd['features'])
        self.assertTrue(torch.equal(actual, net.window_features(x, nbr, None, ref['features'])))

    @torch.no_grad()
    def test_crop_sensitivity(self):
        # Same geometry, 34x34 interior and three candidate locations as the round-2 invariance test.
        top, left = 23, 37
        reg = (..., slice(top, top+64), slice(left, left+64))
        frames = torch.rand(1, 6, 64, 64, device='cuda') * 40
        surround = torch.rand(1, 6, 128, 131, device='cuda')
        nbr = torch.rand_like(surround[:, :2])
        b = torch.zeros(3, dtype=torch.long, device='cuda')
        iy, ix = torch.tensor([[25, 32, 38], [38, 25, 31]], device='cuda')
        off = torch.rand(3, 2, device='cuda') - .5
        p = torch.tensor([.8, .91, .47], device='cuda')
        phase = torch.rand(1, 6, 128, 131, device='cuda') * 6.283185
        illumination = torch.cat([phase.cos(), phase.sin()], 1)

        def run(fr, nb, il, dy, dx):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                dd = det(fr, il, return_features=True)['features']
            f = net.window_features(fr, nb, il, dd)
            pt = EM.extract_patches(fr, b, iy+dy, ix+dx)
            stamp = EM.own_stamp(off, p, iy+dy, ix+dx, *fr.shape[-2:])
            out = net(net.gather(f, b, iy+dy, ix+dx), pt, off, stamp)
            return dict(det=dd[..., 15+dy:49+dy, 15+dx:49+dx],
                        fused=f[:, :-1, 25+dy:59+dy, 25+dx:59+dx], I=out['I'], dxy=out['dxy'],
                        sigma_xy=out['lsxy'].exp())
        for illum in (False, True):
            det = Detector(illum=illum).cuda().eval()
            net = EM.EmitterNetDenseDet(illum=illum).cuda().eval()
            for layer in (net.out, net.wmap[-1], net.dmap[-1]):
                layer.weight.normal_(0, .015)  # avoid trivial equality from the zero-initialized readout
            if illum:
                net.cin_il.weight.normal_(0, .015)
            for bf16 in (False, True):
                net.bf16 = bf16
                small = run(frames, nbr[reg], illumination[reg] if illum else None, 0, 0)
                for label, large in [('matched', surround*40), ('bright', surround*500+100)]:
                    large[reg] = frames
                    big = run(large, nbr, illumination if illum else None, top, left)
                    for k, a in small.items():
                        delta = big[k].float()-a.float()
                        rms = delta.square().mean().sqrt().item()
                        peak = delta.abs().max().item()
                        self.assertTrue(torch.isfinite(delta).all())
                        if k in ('det', 'fused') or (k == 'I' and label == 'bright'):
                            self.assertGreater(rms, 0)
                        rel = rms/a.float().square().mean().sqrt().item()
                        print(f'pass={1+illum} bf16={bf16} {label} {k}: rms={rms:.6g} '
                              f'max={peak:.6g} relative_rms={rel:.5g}')


if __name__ == '__main__':
    unittest.main()
