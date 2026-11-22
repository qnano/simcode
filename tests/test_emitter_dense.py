"""Dense sharing, checkpoint compatibility and queue boundaries (2026-11-21)."""
import subprocess
import tempfile
import types
import unittest
from itertools import product
from pathlib import Path

import torch

from simcode.emitter import model as EM
from simcode.layers.blocks import extract_patches
from simcode.pattern.illumination import illum_maps
from simcode.processing.inference_fast import QueuedFront


class Peaks(torch.nn.Module):
    illum = True

    def forward(self, x, illum):
        lg = torch.full_like(x[:, 0], -20)
        lg[:, 0, 0], lg[:, 8, 9], lg[:, -1, -1] = 3, 2, 1
        return dict(logit=lg, dxy=torch.zeros_like(x[:, :2]) + 0.2)


class PlainPeaks(Peaks):
    illum = False

    def forward(self, x):
        return super().forward(x, None)


class TestDense(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(120)
        self.frames = torch.rand(2, 6, 24, 24, device='cuda') * 50
        self.nbr = torch.rand_like(self.frames[:, :2])
        self.b, self.iy, self.ix = torch.tensor([[1, 1, 0], [0, 13, 23], [0, 11, 23]], device='cuda')
        self.off = torch.rand(3, 2, device='cuda') - 0.5
        self.pt = extract_patches(self.frames, self.b, self.iy, self.ix)

    def call_dense(self, net):
        il = self.frames.repeat(1, 2, 1, 1) if net.illum else None
        fp = net.window_features(self.frames, self.nbr, il)
        crop = net.gather(fp, self.b, self.iy, self.ix)
        explicit = torch.stack([fp[b, :, y:y+21, x:x+21] for b, y, x in zip(self.b, self.iy, self.ix)])
        self.assertTrue(torch.equal(crop, explicit))
        return net(crop, self.pt, self.off, self.pt[:, 0] / 50)

    @torch.no_grad()
    def test_default_head_matches_committed_dense(self):
        root = Path(__file__).resolve().parents[1]
        path = 'simcode/emitter/model.py'
        src = subprocess.check_output(['git', '-c', f'safe.directory={root.as_posix()}', '-C', str(root),
                                       'show', f'2439b66:{path}'])
        legacy = types.ModuleType('legacy_dense')
        exec(compile(src, path, 'exec'), legacy.__dict__)
        torch.manual_seed(123)
        ref = legacy.EmitterNetDense().cuda().eval()
        for depth in ({}, {'head_blocks': 0}):
            torch.manual_seed(123)
            net = EM.EmitterNetDense(**depth).cuda().eval()
            self.assertEqual(ref.state_dict().keys(), net.state_dict().keys())
            for key, value in ref.state_dict().items():
                self.assertTrue(torch.equal(value, net.state_dict()[key]), key)
        # Exercise feature-dependent outputs with a populated legacy checkpoint.
        for layer in (ref.out, ref.wmap[-1], ref.dmap[-1]):
            layer.weight.normal_(0, 0.02)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            ck = Path(tmp) / 'legacy.pt'
            torch.save(dict(model=ref.state_dict(), args=dict(emitter_arch='dense')), ck)
            actual = self.call_dense(EM.load(ck))
        for key, value in self.call_dense(ref).items():
            self.assertTrue(torch.equal(actual[key], value), key)

    def test_shapes_gradients_and_checkpoint(self):
        ref = EM.EmitterNet(ch=16).cuda()(self.pt, None, self.off, None, self.pt[:, :2])
        for illum, depth in product((False, True), (0, 2)):
            args = dict(emitter_arch='dense', ch=24, head_ch=8, head_blocks=depth)
            net = EM.build_emitter(args, illum).cuda()
            with torch.no_grad():
                net.out.weight.normal_(0, 0.02)  # zero-init readout initially blocks feature gradients
                net.dmap[-1].weight.normal_(0, 0.01)
            out = self.call_dense(net)
            self.assertEqual(out.keys(), ref.keys())
            for k in out:
                self.assertEqual(out[k].shape, ref[k].shape)
                self.assertEqual(out[k].dtype, ref[k].dtype)
            (out['lsxy'].mean() + out['wt'].mean()).backward()
            layers = [net.cin, net.blk[-1].c2, net.project, net.condition, net.out]
            layers.extend(block.c2 for block in net.head_blocks)
            self.assertEqual(len(net.head_blocks), depth)
            for layer in layers + ([net.cin_il] if illum else []):
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            with tempfile.TemporaryDirectory(dir='.') as tmp:
                path = Path(tmp) / 'dense.pt'
                torch.save(dict(args=args, model=net.state_dict()), path)
                loaded = EM.load(path)
                self.assertIs(type(loaded), EM.EmitterNetDense)
                for k, v in self.call_dense(loaded).items():
                    self.assertTrue(torch.equal(v, out[k]), k)

    @torch.no_grad()
    def test_psf_readout_matches_committed_unet(self):
        root = Path(__file__).resolve().parents[1]
        path = 'simcode/emitter/model.py'
        source = subprocess.check_output(['git', '-c', f'safe.directory={root.as_posix()}', '-C', str(root),
                                          'show', f'd34bd8f:{path}'])
        legacy = types.ModuleType('legacy_unet')
        exec(compile(source, path, 'exec'), legacy.__dict__)
        args = dict(trunk='unet2', unet_ch=(8, 16, 24), head_ch=8, head_blocks=3)
        torch.manual_seed(47)
        ref = legacy.build_emitter(args, False).cuda().eval()
        for layer in (ref.wmap[-1], ref.dmap[-1], ref.out):
            layer.weight.normal_(0, 0.015)
        def inputs(net):
            features = net.window_features(self.frames, self.nbr)
            return net.gather(features, self.b, self.iy, self.ix), self.pt, self.off, self.pt[:, 0]/50, self.pt[:, 0]/100
        for mode in ({}, {'readout': 'psf'}):
            net = EM.build_emitter(dict(args, **mode), False).cuda().eval()
            net.load_state_dict(ref.state_dict(), strict=True)
            for compact in (False, True):
                expected = ref(*inputs(ref), compact=compact)
                actual = net(*inputs(net), compact=compact)
                self.assertEqual(actual.keys(), expected.keys())
                for k in expected:
                    self.assertTrue(torch.equal(actual[k], expected[k]), k)

    def test_free_readout(self):
        from simcode.emitter.train import load_for_training
        for trunk, t in [('dense', 3), ('unet1', 3), ('unet2', 6)]:
            args = dict(emitter_arch='dense', trunk=trunk, readout='free', T=t, ch=8, unet_ch=(8, 16, 24), head_ch=8)
            net = EM.build_emitter(args, False).cuda()
            self.assertFalse(any(k.startswith(('wmap.', 'dmap.')) for k in net.state_dict()))
            bias = net.out.bias
            with torch.no_grad():
                bias[:t].copy_(torch.linspace(-0.25, 0.75, t))
                bias[-2*t:].fill_(0.2)
            pt = self.pt[:, :t]
            fp = net.gather(net.window_features(self.frames[:, :t], self.nbr), self.b, self.iy, self.ix)
            out = net(fp, pt, self.off, pt[:, 0])
            expected = (1000*bias[:t]).expand_as(out['I'])
            torch.testing.assert_close(out['I'], expected, rtol=0, atol=0)
            c = (expected.clamp_min(0).mean(1) + 9*out['bg'].clamp_min(0).mean(1)).sqrt().clamp_min(3)
            torch.testing.assert_close(out['L'], torch.diag_embed((1.5*c[:, None]).expand_as(expected)))
            torch.testing.assert_close(out['C'], (0.2*c[:, None, None]).expand_as(out['C']))
            self.assertFalse({'w', 'wt', 'I_lin'} & out.keys())
            other = net(fp, pt, self.off, pt[:, 0], psf=torch.full_like(pt[:, 0], float('nan')), compact=True)
            for k in out:
                self.assertTrue(torch.equal(out[k], other[k]), k)
            out['I'].sum().backward()
            torch.testing.assert_close(bias.grad[:t], torch.full_like(bias[:t], 1000*len(pt)))
            with tempfile.TemporaryDirectory(dir='.') as tmp:
                ck = Path(tmp)/'free.pt'
                torch.save(dict(model=net.state_dict(), args=args), ck)
                loaded = EM.load(ck)
                self.assertEqual(loaded.readout_mode, 'free')
                self.assertTrue(torch.equal(loaded(fp, pt, self.off, pt[:, 0])['I'], expected))
                if t == 6:
                    warm = load_for_training(ck, True, **{k:v for k,v in args.items() if k != 'T'})
                    self.assertEqual(warm.readout_mode, 'free')
                    self.assertEqual(torch.count_nonzero(warm.cin_il.weight).item(), 0)
                    compiled = torch.compile(loaded.forward, backend='eager', fullgraph=True, dynamic=False)
                    for k, v in compiled(fp, pt, self.off, pt[:, 0], compact=True).items():
                        self.assertTrue(torch.equal(v, out[k]), k)

    @torch.no_grad()
    def test_free_queue_skips_template(self):
        def forbidden(_):
            self.fail('free readout rendered a template')
        movie = self.frames.flatten(0, 1)
        starts = [0, 3, 6]
        windows = torch.stack([movie[i:i+6] for i in starts])
        for pass2 in (False, True):
            net = EM.build_emitter(dict(trunk='unet2', readout='free', unet_ch=(8, 16, 24), bf16=0), pass2).cuda().eval()
            net.out.weight.normal_(0, 0.005)
            det = Peaks() if pass2 else PlainPeaks()
            pw = torch.rand(3, 6, 5, device='cuda') if pass2 else None
            il = illum_maps(pw, 24, 24) if pass2 else None
            front = QueuedFront(det, {'h': net}, forbidden)
            actual = front.run(movie, starts, 8, pw, det_batch=2, emitter_batch=4)['emitters']['h']
            cand, nbr, _ = EM.detect_candidates(det, windows, il, k=8)
            ref = EM.apply_to_candidates(net, forbidden, windows, il, *(cand[k] for k in ('b','iy','ix','x','y')),
                                         nbr, cand['logit'].sigmoid())
            for k, v in actual.items():
                torch.testing.assert_close(v, ref[k], atol=3e-4, rtol=1e-4)

    def test_interior_is_invariant_to_window_size(self):
        self.check_window_invariance(EM.EmitterNetDense, 32)

    def test_frame_interior_is_invariant_to_window_size(self):
        self.check_window_invariance(EM.EmitterNetDenseFrame, 16)

    @torch.no_grad()
    def test_unet_crop_invariance(self):
        frames = torch.rand(1, 3, 185, 193, device='cuda') * 80
        nbr = torch.rand_like(frames[:, :2])
        illum = torch.rand_like(frames).repeat(1, 2, 1, 1)
        tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            for trunk, norm in product(('unet1', 'unet2'), ('pixel', 'batch')):
                net = EM.build_emitter(dict(trunk=trunk, T=3, unet_ch=(8, 16, 24), frame_ch=5,
                                            unet_norm=norm, bf16=0), True).cuda().eval()
                net.cin_il.weight.normal_(0, 0.03)
                if norm == 'batch':
                    net.train().window_features(frames, nbr, illum)
                    net.eval()
                full = net.window_features(frames, nbr, illum)
                for x, y in ((12, 8), (13, 11)):
                    crop = (..., slice(y, y+159), slice(x, x+163))
                    local = net.window_features(frames[crop], nbr[crop], illum[crop], origin=(x, y))
                    # Store includes a 10-pixel gather border. Compare all four stride phases
                    # where even the chained encoder, background and full stamp have real context.
                    self.assertEqual(local.shape[-2:], (179, 183))
                    torch.testing.assert_close(local[..., 78:105, 78:105], full[..., y+78:y+105, x+78:x+105],
                                               atol=5e-6, rtol=2e-5)
        finally:
            torch.backends.cudnn.allow_tf32 = tf32

    @torch.no_grad()
    def test_unet_checkpoint_and_pass2_init(self):
        from simcode.emitter.train import load_for_training
        for trunk, norm in product(('unet1', 'unet2'), ('pixel', 'batch')):
            args = dict(emitter_arch='dense', trunk=trunk, unet_norm=norm, unet_ch=(8, 16, 24), frame_ch=5, head_ch=8, head_blocks=1)
            net = EM.build_emitter(args, False).cuda().eval()
            if norm == 'batch':
                net.train().window_features(self.frames, self.nbr)
                net.eval()
                for unet in (net.context, getattr(net, 'encoder', net.context)):
                    norms = [m for m in unet.modules() if isinstance(m, torch.nn.BatchNorm2d)]
                    self.assertEqual(len(norms), sum(isinstance(m, torch.nn.Conv2d) for m in unet.modules()))
                    self.assertTrue(all(m.num_batches_tracked.item() == 1 for m in norms))
            with tempfile.TemporaryDirectory(dir='.') as tmp:
                path = Path(tmp) / 'unet.pt'
                torch.save(dict(model=net.state_dict(), args=args), path)
                loaded = EM.load(path)
                self.assertFalse(any(m.training for m in loaded.modules()))
                for k, buf in net.named_buffers():
                    self.assertTrue(torch.equal(buf, loaded.get_buffer(k)), k)
                p2 = load_for_training(path, True, **args).eval()
                f = loaded.window_features(self.frames, self.nbr)
                self.assertTrue(torch.equal(f, net.window_features(self.frames, self.nbr)))
                self.assertTrue(torch.equal(f, p2.window_features(self.frames, self.nbr, self.frames.repeat(1, 2, 1, 1))))

    @torch.no_grad()
    def test_window_monitor(self):
        from simcode.emitter.monitor import EmitterMonitor
        net = EM.build_emitter(dict(trunk='unet2', T=3, unet_ch=(8, 16, 24), unet_norm='batch'), False)
        monitor = EmitterMonitor(net)
        for n, bias in ((1, 100.), (3, 0.)):
            net.out.bias.fill_(bias)
            net.out(torch.zeros(n, 256))
            lsxy = torch.full((n, 2), .5 if bias else 0.)
            monitor.outputs(dict(lsxy=lsxy, lsz=lsxy[:, 0] * 3, bz=lsxy * 10))
            monitor.grad_norm(torch.tensor(bias + 1))
        # A held-out forward in the middle of a window must leave its statistics alone.
        net.eval().out.bias.fill_(200.)
        net.out(torch.zeros(10, 256))
        r = monitor.flush()
        self.assertEqual(r['activation_absmax.head.output'], 100.)
        self.assertEqual(r['grad_norm_preclip_max'], 101.)
        for key in ('lsxy', 'lsz', 'bz', 'L_diag'):
            self.assertEqual(r['bound_fraction.' + key], .25)
        net.train().out.bias.zero_()
        net.out(torch.zeros(1, 256))
        self.assertEqual(monitor.flush()['activation_absmax.head.output'], 0.)

    @torch.no_grad()
    def check_window_invariance(self, model, ch):
        # Asymmetric embedding, a large background jump and structure outside the crop expose spatial
        # normalization, size-dependent interpolation and strided background-grid phase errors.
        top, left = 23, 37
        region = (..., slice(top, top + 64), slice(left, left + 64))
        def embed(ch):
            small = torch.rand(1, ch, 64, 64, device='cuda') * 40
            large = torch.rand(1, ch, 128, 131, device='cuda') * 500 + 100
            large[region] = small
            return small, large
        fs, fl = embed(6)
        flat = torch.full_like(fs, 10)
        flat[:, :, 32, 32] += 1000
        self.assertTrue(torch.equal(EM.local_background(flat), torch.full_like(flat, 10)))
        ns, nl = embed(2)
        il_s, il_l = embed(12)
        iy, ix = torch.tensor([[25, 32, 38], [38, 25, 31]], device='cuda')
        b = torch.zeros_like(iy)
        off = self.off
        p = torch.tensor([0.8, 0.91, 0.47], device='cuda')
        pt = extract_patches(fs, b, iy, ix)
        pt_large = extract_patches(fl, b, iy + top, ix + left)
        st = EM.own_stamp(off, p, iy, ix, 64, 64)
        st_large = EM.own_stamp(off, p, iy + top, ix + left, *fl.shape[-2:])
        tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            for bf16, illum in product((False, True), repeat=2):
                net = model(ch=ch, illum=illum, bf16=bf16).cuda().eval()
                for layer in [net.out, net.dmap[-1], net.wmap[-1]] + ([net.cin_il] if illum else []):
                    layer.weight.normal_(0, 0.015)
                small = net.window_features(fs, ns, il_s)
                large = net.window_features(fl, nl, il_l)
                # All feature pixels with full context: halo 10 in the output store, support radius 15.
                features = small[:, :, 25:59, 25:59]
                nested = large[:, :, top+25:top+59, left+25:left+59]
                # Different cuDNN kernels may round at different intermediate bf16 boundaries.
                feature_atol, rtol = (0.008, 0.016) if bf16 else (3e-6, 2e-5)
                torch.testing.assert_close(features, nested, atol=feature_atol, rtol=rtol)
                s = net.gather(small, b, iy, ix)
                l = net.gather(large, b, iy + top, ix + left)
                for compact in (False, True):
                    a = net(s, pt, off, st, compact=compact)
                    c = net(l, pt_large, off, st_large, compact=compact)
                    for k in a:
                        torch.testing.assert_close(a[k], c[k], atol=0.016 if bf16 else 3e-5, rtol=rtol, msg=k)
        finally:
            torch.backends.cudnn.allow_tf32 = tf32

    @torch.no_grad()
    def test_cached_frames_match_independent_encoding(self):
        from simcode.emitter.frame_cache import FrameFeatureCache
        # Revisit frames after skipping forward; the last batch contains a single repeated window.
        starts = [0, 3, 6, 18, 9, 3, 6]
        movie = torch.rand(24, 32, 32, device='cuda') * 100
        for bf16 in (True, False):
            net = EM.EmitterNetDenseFrame(bf16=bf16, illum=True).cuda().eval()
            net.cin_il.weight.normal_(0, 0.02)
            cache = FrameFeatureCache(movie, starts, 2, 6, net.encode_frames)
            for i in range(0, len(starts), 2):
                cache.advance()
                x = torch.stack([movie[s:s+6] for s in starts[i:i+2]])
                expected = torch.stack([net.encode_frames(win) for win in x]).flatten(1, 2)
                self.assertTrue(torch.equal(cache.windows(), expected))
                il = torch.rand_like(x).repeat(1, 2, 1, 1)
                nbr = torch.rand_like(x[:, :2])
                self.assertTrue(torch.equal(net.fuse_windows(cache.windows(), nbr, il), net.window_features(x, nbr, il)))
        for t, stride in [(6, 3), (3, 1)]:
            starts = list(range(0, 15, stride))
            cache = FrameFeatureCache(movie, starts, 3, t, lambda fr: fr[:, None])
            self.assertEqual(cache.capacity, 2 * stride + t)
            for i in range(0, len(starts), 3):
                cache.advance()
                self.assertTrue(torch.equal(cache.windows(), torch.stack([movie[s:s+t] for s in starts[i:i+3]])))

        # Plain centred windows stream their raw block and repeat the first/last physical frame.
        encoded_ids = []
        def encode(fr):
            encoded_ids.extend(fr.flatten().tolist())
            return fr[:, None]
        cache = FrameFeatureCache(None, range(-1, 6), 3, 3, encode, frame_count=7)
        for first in range(0, 7, 3):
            fr = torch.arange(first-1, min(first+3, 7)+1).clamp(0, 6)
            cache.advance(fr[:, None, None], first=first-1)
            self.assertTrue(torch.equal(cache.windows()[..., 0, 0], fr.unfold(0, 3, 1)))
        self.assertEqual(encoded_ids, list(range(7)))

    def test_frame_training_and_checkpoint(self):
        from simcode.emitter.train import load_for_training
        args = dict(emitter_arch='dense_frame', head_ch=16)
        net = EM.build_emitter(args, False).cuda()
        with torch.no_grad():
            net.out.weight.normal_(0, 0.02)
        calls = []
        hook = net.frame_in.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
        out = self.call_dense(net)
        hook.remove()
        self.assertEqual(calls, [12])  # two independent windows, all B*T frames in a single training call
        out['lsxy'].mean().backward()
        for layer in (net.frame_in, net.frame_blocks[-1].c2, net.frame_out, net.fuse, net.fusion_block.c2, net.condition):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory(dir='.') as tmp, torch.no_grad():
            path = Path(tmp) / 'frame.pt'
            torch.save(dict(model=net.state_dict(), args=args), path)
            expected = self.call_dense(net.eval())
            loaded = EM.load(path)
            self.assertIs(type(loaded), EM.EmitterNetDenseFrame)
            for other in (loaded, load_for_training(path, True, **args).eval()):
                actual = self.call_dense(other)
                self.assertEqual(expected.keys(), actual.keys())
                for k in expected:
                    self.assertTrue(torch.equal(expected[k], actual[k]), k)

    @torch.no_grad()
    def test_compact_signed_readout(self):
        net = EM.EmitterNetDense(ch=24, head_ch=8).cuda().eval()
        for layer in (net.wmap[-1], net.dmap[-1], net.out):
            layer.weight.normal_(0, 0.06)
        feat = net.gather(net.window_features(self.frames, self.nbr), self.b, self.iy, self.ix)
        pt = self.pt * 15 - 100
        for psf in (None, torch.rand_like(pt[:, 0]) / 200):
            args = feat, pt, self.off, self.pt[:, 0] / 50, psf
            full, compact = net(*args), net(*args, compact=True)
            self.assertEqual(compact.keys(), full.keys() - {'w', 'wt'})
            for k, value in compact.items():
                torch.testing.assert_close(value, full[k], atol=0.003, rtol=2e-5, msg=k)

    def check_old(self, path):
        ck = torch.load(path, weights_only=False)
        sd = ck['model']
        args = ck.get('args') or {}
        ref = EM.EmitterNet(ch=args.get('ch', 96), bf16=bool(args.get('bf16', 1)), illum=EM.is_pass2(sd)).cuda().eval()
        ref.load_state_dict(EM.pad_out(sd, ref))
        net = EM.load(path)
        self.assertIs(type(net), EM.EmitterNet)
        inputs = (self.pt, None, self.off, None, self.pt[:, :2], self.pt.repeat(1, 2, 1, 1) if ref.illum else None)
        with torch.no_grad():
            a, b = net(*inputs), ref(*inputs)
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_legacy_checkpoint(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path = Path(tmp) / 'legacy.pt'
            net = EM.EmitterNet(ch=16)
            with torch.no_grad():
                for layer in (net.out, net.wmap[-1], net.dmap[-1]):
                    layer.weight.normal_(0, 0.01)
            sd = net.state_dict()
            sd['out.weight'], sd['out.bias'] = sd['out.weight'][:-16], sd['out.bias'][:-16]
            torch.save(dict(model=sd, args=dict(ch=16)), path)
            self.check_old(path)

    def test_installed_checkpoint(self):
        paths = sorted(Path('models').rglob('*emitter_pass1.pt'))
        if not paths:
            self.skipTest('no installed emitter checkpoint in models/')
        self.check_old(paths[0])

    @torch.no_grad()
    def test_static_graphs(self):
        # Exercise graph capture on the Windows build without requiring an Inductor/Triton backend.
        net = EM.EmitterNetDense(ch=16, head_ch=8, illum=True).cuda().eval()
        net._diag_idx(self.frames.device)
        trunk = torch.compile(net.window_features, backend='eager', dynamic=False, fullgraph=True)
        head = torch.compile(net.forward, backend='eager', dynamic=False, fullgraph=True)
        il = self.frames.repeat(1, 2, 1, 1)
        features = trunk(self.frames, self.nbr, il)
        self.assertTrue(torch.equal(features, net.window_features(self.frames, self.nbr, il)))
        args = net.gather(features, self.b, self.iy, self.ix), self.pt, self.off, self.pt[:, 0]
        expected = net(*args)
        for k, v in head(*args).items():
            self.assertTrue(torch.equal(v, expected[k]), k)
        expected = net(*args, compact=True)
        for k, v in head(*args, compact=True).items():
            self.assertTrue(torch.equal(v, expected[k]), k)

    @torch.no_grad()
    def test_frame_static_graphs(self):
        net = EM.EmitterNetDenseFrame(illum=True).cuda().eval()
        enc = torch.compile(net.encode_batch, backend='eager', dynamic=False, fullgraph=True)
        fusion = torch.compile(net.fuse_windows, backend='eager', dynamic=False, fullgraph=True)
        frames = self.frames.flatten(0, 1)
        ordered = net.encode_frames(frames, batch_fn=enc).reshape(2, -1, *frames.shape[-2:])
        il = self.frames.repeat(1, 2, 1, 1)
        self.assertTrue(torch.equal(fusion(ordered, self.nbr, il), net.window_features(self.frames, self.nbr, il)))

    @torch.no_grad()
    def test_heldout_and_pass2_init(self):
        from simcode.emitter.heldout import _heldout_outputs
        from simcode.emitter.train import load_for_training
        args = dict(emitter_arch='dense', ch=16, head_ch=8)
        net = EM.build_emitter(args, False).cuda().eval()
        net.out.weight.normal_(0, 0.01)
        net.wmap[-1].weight.normal_(0, 0.01)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path = Path(tmp) / 'pass1.pt'
            torch.save(dict(args=args, model=net.state_dict()), path)
            p2 = load_for_training(path, True, **args).eval()
        fr, nb = self.frames.half().float(), self.nbr.half().float()
        feat = net.window_features(fr, nb)
        self.assertTrue(torch.equal(feat, p2.window_features(fr, nb, fr.repeat(1, 2, 1, 1))))
        group = dict(frames=fr.half().cpu(), nbr=nb.half().cpu(), b=self.b.cpu(), iy=self.iy.cpu(), ix=self.ix.cpu(),
                     p=nb[self.b, 1, self.iy, self.ix].cpu())
        D = dict(windows=[group], off=self.off.cpu(), psf=torch.full((3, 21, 21), 1/441), pt=self.pt.half().cpu())
        for sl, out in _heldout_outputs(net, D, chunk=2):
            b, iy, ix, off = self.b[sl], self.iy[sl], self.ix[sl], self.off[sl]
            psf = D['psf'][sl].cuda()
            ref = EM.apply_to_candidates(net, lambda _: psf, fr, None, b, iy, ix, ix + off[:, 0], iy + off[:, 1],
                                         nb, group['p'][sl].cuda(), features=feat)
            for k, value in out.items():
                torch.testing.assert_close(value, ref[k], rtol=2e-4, atol=2e-4)

    def test_pass1_crops_fill_fixed_heads_across_windows(self):
        self.check_pass1_heads(EM.EmitterNetDense)

    def test_frame_pass1_crops_fill_fixed_heads_across_windows(self):
        self.check_pass1_heads(EM.EmitterNetDenseFrame)

    @torch.no_grad()
    def check_pass1_heads(self, model):
        net = model(ch=16, head_ch=8, bf16=False).cuda().eval()
        net.out.weight.normal_(0, 0.01)
        net.dmap[-1].weight.normal_(0, 0.01)
        front = QueuedFront(PlainPeaks(), {'h': net}, None)
        starts = list(range(0, 24, 3))
        frames = torch.rand(27, 24, 24, device='cuda') * 50
        calls = []
        hook = net.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
        r = front.run(frames, starts, 8, det_batch=3, emitter_batch=7)
        hook.remove()
        self.assertEqual(calls, [7, 7, 7, 7])  # 9 + 9 + 6 candidates, one padded tail
        x = torch.stack([frames[t:t + 6] for t in starts])
        c, nbr, _ = EM.detect_candidates(front.detector, x, k=8)
        ref = EM.apply_to_candidates(net, None, x, None, *(c[k] for k in ('b', 'iy', 'ix', 'x', 'y')),
                                     nbr, c['logit'].sigmoid())
        for k, v in r['emitters']['h'].items():
            torch.testing.assert_close(v, ref[k], atol=3e-3, rtol=1e-4)

    def test_queue(self):
        self.check_queue(EM.EmitterNetDense)

    def test_frame_queue(self):
        self.check_queue(EM.EmitterNetDenseFrame)

    def test_unet_queue(self):
        for trunk, norm in product(('unet1', 'unet2'), ('pixel', 'batch')):
            net = EM.build_emitter(dict(trunk=trunk, unet_ch=(8, 16, 24), unet_norm=norm, frame_ch=5, head_ch=8, bf16=0), True)
            self.check_queue(net=net.cuda(), origin=(5, 7))
            self.assertFalse(any(m.training for m in net.modules()))

    @torch.no_grad()
    def check_queue(self, model=None, *, net=None, origin=(0, 0)):
        if net is None:
            net = model(ch=16, head_ch=8, illum=True, bf16=False).cuda().eval()
        for layer in (net.out, net.dmap[-1], net.cin_il):
            layer.weight.normal_(0, 0.01)
        q = QueuedFront(Peaks(), {'h': net}, None)
        starts = [0, 3, 6, 9, 12]
        frames = torch.rand(18, 24, 24, device='cuda') * 50
        pw = torch.rand(5, 6, 5, device='cuda')
        calls = []
        cached = isinstance(net, EM.EmitterNetDenseFrame)
        if cached:
            frames[:, 0, 0] = torch.arange(len(frames), device=frames.device)
            def encode(fr, **crop):
                calls.extend(fr[:, 0, 0].tolist())
                return net.encode_frames(fr, **crop)
            q._frame['h'] = encode
        else:
            conv = net.context.input if isinstance(net, EM.EmitterNetUNet1) else net.cin
            hook = conv.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
        r = q.run(frames, starts, 8, pw, det_batch=2, emitter_batch=4, origin=origin)
        if cached:
            self.assertEqual(calls, list(range(len(frames))))
        else:
            self.assertEqual(calls, [2, 2, 1])
            hook.remove()
        x = torch.stack([frames[s:s+6] for s in starts])
        il = illum_maps(pw, 24, 24)
        c, nbr, _ = EM.detect_candidates(q.detector, x, il, k=8)
        features = EM.shared_features(net, x, nbr, il, origin=origin)
        ref = EM.apply_to_candidates(net, None, x, il, *(c[k] for k in ('b','iy','ix','x','y')),
                                     nbr, c['logit'].sigmoid(), features=features)
        for k, v in r['emitters']['h'].items():
            torch.testing.assert_close(v, ref[k], atol=3e-3, rtol=1e-4)
        for pred in (lambda w,x,y: x > 5, lambda w,x,y: x < 0):
            calls.clear()
            pr = q.run(frames, starts, 8, pw, det_batch=2, emitter_batch=4, possible=pred, origin=origin)
            if cached:
                self.assertEqual(calls, list(range(len(frames))))
            ok = pred(r['w'], r['x'], r['y'])
            self.assertTrue(torch.equal(ok, pr['possible']))
            for k, v in r['emitters']['h'].items():
                self.assertTrue(torch.equal(v[ok], pr['emitters']['h'][k][ok]), k)


if __name__ == '__main__':
    unittest.main()
