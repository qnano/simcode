"""The detector and emitter share one ordered encoding, including across overlapping windows."""
import unittest
from unittest.mock import Mock
import torch
from simcode.detector.model import build
from simcode.emitter.frame_cache import FrameFeatureCache
from simcode.emitter.model import build_emitter, shared_features, apply_to_candidates


class SharedFrameTest(unittest.TestCase):
    def test_both_passes_and_window_lengths(self):
        for t in (3, 6):
            args = dict(T=t, shared_frame_ch=4, ch=(8, 16, 32), stem_ch=4)
            detector = build(args).eval()
            pass2 = build(args, illum=True).eval()
            pass2.load_pass1(detector.state_dict())
            frames = torch.rand(2, t, 19, 23)
            illum = torch.rand(2, 2*t, 19, 23)
            nbr = torch.zeros(2, 2, 19, 23)
            origin = (2, 1)
            for det, il in ((detector, None), (pass2, illum)):
                head = build_emitter(dict(T=t, trunk='shared_unet2', readout='free', frame_ch=4,
                                          unet_ch=(8, 16, 32), head_ch=8, bf16=False), il is not None).eval()
                count = Mock(return_value=None)
                hook = det.frame_encoder.register_forward_hook(count)
                dd = det(frames, il, origin=origin, return_features=True)
                store = shared_features(head, frames, nbr, il, dd['features'], origin=origin)
                b = torch.arange(2)
                ix = torch.tensor([6, 9]); iy = torch.tensor([4, 8])
                pred = apply_to_candidates(head, None, frames, il, b, iy, ix, ix.float(), iy.float(),
                                           nbr, torch.ones(2), store)
                self.assertEqual(pred['I'].shape, (2, t))
                self.assertEqual(count.call_count, 1)
                self.assertFalse(hasattr(head, 'encoder'))
                hook.remove()
                with self.assertRaisesRegex(ValueError, 'paired detector'):
                    shared_features(head, frames, nbr, il)
                torch.testing.assert_close(dd['logit'], detector(frames, origin=origin)['logit'])
            # The detector stage trains the encoder.
            dd['logit'].mean().backward()
            self.assertIsNotNone(next(pass2.frame_encoder.parameters()).grad)

    @torch.no_grad()
    def test_overlapping_windows(self):
        det = build(dict(T=3, shared_frame_ch=4, ch=(8, 16, 32))).eval()
        frames = torch.rand(5, 15, 17)
        encoded_count = []
        def encode(block):
            encoded_count.append(len(block))
            return det.encode_frames(block)
        cache = FrameFeatureCache(frames, [0, 1, 2], 1, 3, encode)
        for s in range(3):
            cache.advance()
            window = frames[s:s+3].unsqueeze(0)
            cached = det(window, encoded=cache.windows(), return_features=True)
            direct = det(window, return_features=True)
            for key in direct:
                torch.testing.assert_close(cached[key], direct[key], atol=2e-5, rtol=2e-5)
        self.assertEqual(sum(encoded_count), 5)


    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    @torch.no_grad()
    def test_queued_movie_reuses_physical_frames(self):
        from simcode.processing.inference_fast import QueuedFront
        movie = torch.rand(12, 24, 24, device='cuda')
        for pass2 in (False, True):
            det = build(dict(T=6, shared_frame_ch=4, ch=(8, 16, 32)), illum=pass2).cuda().eval()
            det.head[-1].bias[0] = 4.0
            head = build_emitter(dict(T=6, trunk='shared_unet2', readout='free', frame_ch=4,
                                      unet_ch=(8, 16, 32), head_ch=8), pass2).cuda().eval()
            encoded = []
            det.frame_encoder.register_forward_pre_hook(lambda module, args: encoded.append(len(args[0])))
            front = QueuedFront(det, {'shared': head}, None)
            pattern = torch.rand(3, 6, 5, device='cuda') if pass2 else None
            out = front.run(movie, [0, 3, 6], 8, pattern, det_batch=2, emitter_batch=4)
            intensity = out['emitters']['shared']['I']
            self.assertGreater(len(intensity), 0)
            self.assertTrue(intensity.isfinite().all())
            self.assertEqual(sum(encoded), len(movie))
