"""
Fast versions of the per-chunk fronts (2026-11-10, throughput; the pipeline's code path). Same networks, same
candidate rules, same outputs and file formats as the reference implementations simcode/processing/pass1_inference.py (pass 1,
pattern solve) and simcode/processing/pass2_inference.py (pattern-aware pass 2), which are kept as the test oracle (tests/test_fast_paths.py).

Queued fixed-size batching (shared by pass 1 and pass 2):
  detector  on `det_batch` windows at a time (default 64) -> padded top-k -> neighbour maps from the padded list (no
            boolean compaction needed; invalid entries carry p = 0) -> the p >= CAND_PMIN candidates (one index compaction per
            detector batch) are appended to a GPU queue of (window index, pixel, sub-pixel point, logit); the chunk's frames
            and neighbour maps stay on the GPU (zero-padded once per chunk), so a queue entry needs no patch storage
  head      drains the queue in fixed batches of `emitter_batch` (default here 1024, pipeline default 4096 since 2026-11-20:
            the same outputs bit for bit on the RTX 3090, 4 % faster eager, 6 % compiled; the last one padded by repeating the last
            entry) -> static shapes; patches are gathered from the padded chunk buffers (identical values to layers.blocks.extract_patches);
            pass 2's illumination patches are evaluated analytically per candidate (= illumination.illum_maps + zero padding)
  streams   detector and head on two CUDA streams (the head of batch k overlaps the detector of batch k+1; the
            detector stream synchronizes once per batch for candidate compaction)
  pass 2    (2026-11-21) reject impossible crop / time rows after building the full neighbour map. A kept row stays in
            its original slot modulo emitter_batch: even at fixed batch shape some GPU kernels round differently in
            different slots. Fill each slot from successive windows and restore row order before the chunk-wide flags.
            Pass 1 stores every candidate, including the ones with out=False.
  dense     (2026-11-21) drain one detector batch at a time. The head stream builds and pads one projected feature map per
            window. Pass 1 queues gathered candidate crops across detector batches to fill each head call. The detector can
            prepare the next batch while these heads run. For dense_frame the head stream encodes the new physical
            frames into chunk-local slots before fusion. Encoder, window fusion and head can compile separately.
            dense_det hands the detector's classifier input to this stream, then releases it after the window
            projection and crop gather. At 64 windows of 128x128 this tap is 96 MiB per in-flight bf16 batch.
  outputs   collected on the GPU, post-processed (time centroid, central / inside / own flags) once per chunk,
            copied to the CPU once per chunk
  options   (QueuedFront arguments; simcode.run / run_uncalibrated --compile_emitter, --emitter_precision; 2026-11-20, speed-tune)
            compile_emitter 'off' | 'auto' | 'on' (pipeline default 'auto' = when torch.compile works here, i.e. Linux + Triton; the
            fronts' own default 'off'): three pieces compiled separately with static shapes (fixed emitter_batch): (1) the batch
            input assembly (patch gather, neighbour patches with the own stamp removed, pass-2 illumination patches) together with
            the PSF templates evaluated as PSFCol.fixed_z (the spline's z contraction done once; = the render up to fp32 round-off),
            (2) the fp32 network inputs (EmitterNet.inputs), the bf16 trunk (EmitterNet.trunk) and the fp32 read-out
            (EmitterNet.readout), each its own graph (no graph breaks; CUDA-graph modes clone the outputs). The pieces stay separate on purpose: torch.compile of the WHOLE forward changes the intensities far beyond the
            bf16 noise (real 0.5 nM batches: I up to 105 ph from the fp32 reference vs 4.4 ph for the eager bf16 network; the
            earlier finding 'I up to 275 ph'); compiled as separate graphs the compiled network is as close to the fp32 reference as the
            eager one (I rms 0.37 vs 0.42 ph, max 3.8 vs 4.4 ph; out/speed_v4/tune). Real 1809/2 chunk (6000 frames, RTX 3090,
            out/speed_v4/tune_table.md): emitter-network GPU time 23.1 -> 12.1 s (pass 1), 15.0 -> 7.9 s (pass 2), pass 1 + 2
            49.1 -> 31.5 s with emitter_batch 4096; vs the fp32 network the compiled one is as close as the eager bf16 one (I rms 0.35
            vs 0.40 ph, x 0.13 vs 0.16 nm, pass-2 solve x 0.15 vs 0.14 nm rms on the selected rows). Not faster there:
            reduce-overhead (CUDA graphs: the GPU is already busy, 35.3 s), max-autotune (-no-cudagraphs) (34.1 / 32.4 s, minutes of
            autotuning), cudnn.benchmark, channels_last; the compiled detector (31.3 s) changes the candidate list (bf16 rounding of
            the logits at the threshold), so it stays opt-in. compile_mode: torch.compile mode of the pieces.
            precision of the trunk: 'bf16' (autocast as trained, default), 'fp16' (autocast), 'tf32', 'fp32' (no autocast;
            tf32 / fp32 set the TF32 flags around the network call only). Same chunk, vs fp32: bf16 I rms 0.40 ph (max 11.6), x 0.16
            nm, solve x 0.14 nm; fp16 I 0.045 ph, x 0.019 nm, solve x 0.05 nm at the bf16 speed (compiled 33.0 s); tf32 0.036 ph,
            1.35 x slower; fp32 1.9 x slower. compile_detector: torch.compile of the detector (off).
Pattern solve (the explicit intensity-domain solve; not "pass 2"): simcode/solve/solve_fast.solve_emitters_fast over the whole chunk
in batches of `solve_batch` rows (default 16384).
Timing keys: read, detector, head, solve (GPU busy time per stage from CUDA events; with streams the stage sums can exceed
the wall time) + wall.
"""
import contextlib, functools, json, time
import numpy as np, torch
import torch.nn.functional as F
from simcode.psf import TiffMovie
from simcode.layers.blocks import gather_patches
from simcode.detector.model import crop_arguments
from simcode.emitter.frame_cache import FrameFeatureCache
from simcode.emitter.model import uses_psf, EmitterNetDense, EmitterNetDenseFrame, EmitterNetDenseDet, own_stamp, dense_patch_indices, gather_dense_pixels
from simcode.processing.common import region, pattern_frames, CAND_PMIN

T = 6
PP = 21
THR0 = 0.2
_HEAD_SHAPES = dict(I=(T,), L=(T, T), C=(T, 2), bg=(T,), lsxy=(2,), bz=(2,))
from simcode import config as _cfg
DETECTOR = _cfg.model(_cfg.DETECTOR)
DETECTOR_PASS2 = _cfg.model(_cfg.DETECTOR_PASS2)
EMITTER_PASS2 = _cfg.model(_cfg.EMITTER_PASS2)
EMITTER = _cfg.model(_cfg.EMITTER)


# ------------------------------------------------------------------------------------------------ helpers
def nbr_map_padded(logit, b, iy, ix, x, y, lg):
    """= simcode.emitter.model.nbr_map on the kept (finite-logit) entries, computed on the padded top-k list without a boolean
    compaction (invalid entries: p = sigmoid(-inf) = 0, out-of-range stamp pixels: weight 0 at a clamped index)"""
    from simcode.emitter.model import OFFS, SIG_SPLAT
    B, H, W = logit.shape
    p = torch.sigmoid(lg.float())
    o = OFFS.to(logit.device)
    py = iy[:, None, None] + o[None, :, None]; px = ix[:, None, None] + o[None, None, :]
    v = p[:, None, None] * torch.exp(-((px - x[:, None, None]) ** 2 + (py - y[:, None, None]) ** 2) / (2 * SIG_SPLAT ** 2))
    ok = (py >= 0) & (py < H) & (px >= 0) & (px < W)
    v = torch.where(ok, v, torch.zeros_like(v))
    bb = b[:, None, None].expand_as(py)
    idx = (bb * H + py.clamp(0, H - 1)) * W + px.clamp(0, W - 1)
    sp = torch.zeros(B * H * W, device=logit.device)
    sp.index_put_((idx.reshape(-1),), v.reshape(-1), accumulate=True)
    return torch.stack([sp.reshape(B, H, W), torch.sigmoid(logit.float())], 1)


def illum_patches(PWc, iy, ix, H, W, P=PP):
    """illumination patches [n, 2T, P, P] of the per-candidate window pattern PWc [n, T, 5] at the candidate pixels, as
    patches(illumination.illum_maps(PW, H, W), b, iy, ix) (zero outside the H x W region)"""
    h = P // 2
    o = torch.arange(P, device=PWc.device)
    yy = (iy[:, None] + o[None] - h).float()[:, None, :, None]                 # [n,1,P,1] region rows
    xx = (ix[:, None] + o[None] - h).float()[:, None, None, :]
    inside = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    q = PWc.float()[..., None, None]                                           # [n,T,5,1,1]
    a = q[:, :, 0] * xx + q[:, :, 1] * yy - q[:, :, 2]
    rel, m = q[:, :, 4], q[:, :, 3]
    il = torch.cat([rel * (1 + m * torch.cos(a)) - 1, rel * m * torch.sin(a)], 1)
    return torch.where(inside.expand_as(il[:, :1]).expand_as(il), il, torch.zeros_like(il))


class _Ev:
    """per-stage GPU time from CUDA events (no host sync until read)"""
    def __init__(self):
        self.ev = {}

    def rec(self, key, stream=None):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        s = stream or torch.cuda.current_stream()
        e0.record(s)
        return lambda: (e1.record(s), self.ev.setdefault(key, []).append((e0, e1)))

    def totals(self):
        torch.cuda.synchronize()
        return {k: sum(a.elapsed_time(b) for a, b in v) / 1e3 for k, v in self.ev.items()}


PRECISIONS = ('bf16', 'fp16', 'tf32', 'fp32')


@contextlib.contextmanager
def _precision_ctx(precision):
    """TF32 flags for the emitter-network call: 'tf32' = TF32 convolutions and matmuls (no autocast), 'fp32' = TF32 off (true
    fp32); bf16 / fp16 leave the process flags as they are (PyTorch defaults: cuDNN TF32 on, matmul TF32 off)"""
    if precision not in ('tf32', 'fp32'):
        yield; return
    old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = precision == 'tf32'
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


def _forward3(inputs, trunk, readout, pt, rn2p, off, psf=None, nbrp=None, illp=None):
    """EmitterNet.forward with its three pieces given (the compiled inputs, trunk and readout of QueuedFront)"""
    x, b0 = inputs(pt, off, nbrp)
    m1, d1, hm = trunk(x, b0, off, illp)
    return readout(pt, off, psf, b0, m1, d1, hm)


def _cloned(fn, step=False):
    """fn with its tensor outputs cloned (the outputs of a CUDA-graph replay are overwritten by the next replay); step: a new
    CUDA-graph step begins with this call (the first compiled call of a batch)"""
    import torch.utils._pytree as pytree
    def call(*a, **k):
        if step: torch.compiler.cudagraph_mark_step_begin()
        return pytree.tree_map(lambda t: t.clone() if isinstance(t, torch.Tensor) else t, fn(*a, **k))
    return call


def _batch_inputs(framesP, nbrP, st_t, w, iy, ix, xs, ys, lg, PWall, tmpl=None):
    """Emitter-network inputs of one queue batch plus the optional PSF templates tmpl(off)."""
    from simcode.emitter.model import own_stamp
    S = framesP.shape[-1] - (PP - 1)
    off = torch.stack([xs - ix.float(), ys - iy.float()], 1)
    rows = st_t[w][:, None] + torch.arange(T, device=framesP.device)[None]
    pt = gather_patches(framesP, rows, iy, ix)
    q = gather_patches(nbrP, w, iy, ix)
    p = torch.sigmoid(lg)
    stmp = own_stamp(off, p.float(), iy, ix, S, S)
    nbp = torch.stack([(q[:, 0] - stmp).clamp(min=0), q[:, 1]], 1)
    ilp = illum_patches(PWall[w], iy, ix, S, S) if PWall is not None else None
    return off, pt, nbp, ilp, (tmpl(off) if tmpl is not None else None)


# ------------------------------------------------------------------------------------------------ queued front-end
class _EmitterSlots:
    """Pack surviving rows down each column of the original [batch, slot] grid. Complete batches can run while the
    detector continues. The two index maps move queue metadata only; a candidate's network inputs keep their slot."""
    def __init__(self, capacity, batch):
        self.rows = np.zeros(((capacity + batch - 1) // batch, batch), np.int64)
        self.count = np.zeros(batch, np.int64)
        self.inverse = []
        self.size = self.sent = 0

    def append(self, possible):
        batch = len(self.count)
        first = self.size % batch
        mask = np.pad(possible, (first, -(first + len(possible)) % batch)).reshape(-1, batch)
        i, lane = np.nonzero(mask)
        row = i * batch + lane - first
        dest = mask.cumsum(axis=0)[i, lane] - 1 + self.count[lane]
        self.rows[dest, lane] = self.size + row
        inv = np.full(len(possible), -1, np.int64)
        inv[row] = dest * batch + lane
        self.inverse.append(inv)
        self.count += mask.sum(axis=0)
        self.size += len(possible)

    def ready(self, final=False):
        # A rarely occupied slot mustn't hold the entire head until chunk end. Allow eight batches to fill;
        # close older gaps with row zero (their outputs have no inverse index).
        high = int(self.count.max())
        end = high if final else max(int(self.count.min()), high - 8)
        np.maximum(self.count, end, out=self.count)
        batches = self.rows[self.sent:end]
        self.sent = end
        return batches


def _pass2_possible(starts, l0, own0, own1, crop, X0, Y0, dev):
    """Necessary conditions for _flags. Evaluate coordinate bounds in the same fp32 addition order as the final
    position. Use an inclusive upper time bound (fabs rounds) and allow an extra frame for centroid round-off."""
    ws = (torch.as_tensor(starts, device=dev) + l0).float()
    lo = ws + (T / 4 - 0.5); lo[0] = ws[0]
    hi = ws + (3 * T / 4 - 0.5); hi[-1] = ws[-1] + T
    window = (lo < own1) & (hi >= own0)
    x0, y0, size = crop

    def possible(w, x, y):
        return (window[w] & ((x + 0.5) + X0 >= x0) & ((x - 0.5) + X0 < x0 + size)
                & ((y + 0.5) + Y0 >= y0) & ((y - 0.5) + Y0 < y0 + size))
    return possible


class _DenseFIFO:
    """Carry at most one head batch of candidate crops across detector batches. Allocations and copies
    stay on the head stream. A full batch arriving at an empty FIFO bypasses its storage."""
    def __init__(self, batch, emit):
        self.batch, self.emit = batch, emit
        self.storage = {}
        self.count = 0

    def append(self, data):
        n = len(data['off'])
        if self.count == 0 and n == self.batch:
            self.emit(data, n)
            return
        if not self.storage:
            for k, v in data.items():
                layout = torch.channels_last if v.ndim == 4 else torch.contiguous_format
                self.storage[k] = torch.empty((self.batch, *v.shape[1:]), device=v.device, dtype=v.dtype,
                                              memory_format=layout)
        start = 0
        while start < n:
            take = min(self.batch - self.count, n - start)
            for k, v in data.items():
                self.storage[k][self.count:self.count + take].copy_(v[start:start + take])
            self.count += take
            start += take
            if self.count == self.batch:
                self.emit(self.storage, self.count)
                self.count = 0

    def finish(self):
        if self.count:
            for v in self.storage.values():
                v[self.count:].copy_(v[self.count - 1:self.count])
            self.emit(self.storage, self.count)
            self.count = 0


class QueuedFront:
    """detector -> GPU queue -> fixed-size emitter-network batches (see the module doc); emitters: dict name -> EmitterNet (a
    pass-2 network, net.illum, also gets the illumination patches; a pass-2 detector, det.illum, the illumination maps).
    Inference options (module doc 'options'): compile_emitter 'off' | 'auto' | 'on', compile_mode (torch.compile mode of the
    compiled pieces; None = 'default'), precision of the emitter-network trunk (None / 'bf16' = as trained, 'fp16', 'tf32',
    'fp32'), compile_detector 'off' | 'auto' | 'on'."""

    def __init__(self, detector, emitters, col, dev='cuda', compile_emitter='off', compile_mode=None, precision=None,
                 compile_detector='off'):
        from simcode.util import compile as UC
        self.detector, self.dev = detector, dev
        self.emitters = dict(emitters)
        self.col = col if any(uses_psf(net) for net in self.emitters.values()) else None
        self.precision = precision or 'bf16'
        if self.precision not in PRECISIONS:
            raise ValueError(f'emitter precision {precision!r}: one of {", ".join(PRECISIONS)}')
        for h in self.emitters.values():
            h.eval()
            h.bf16 = self.precision in ('bf16', 'fp16') and h.bf16
            h.amp_dtype = torch.float16 if self.precision == 'fp16' else torch.bfloat16
        self.compiled = UC.resolve(compile_emitter)
        kw = dict(dynamic=False, torch_mode=compile_mode)
        cmode = compile_emitter if self.compiled else 'off'
        self._fwd = {}
        self._window = {nm: h.window_features for nm, h in self.emitters.items() if isinstance(h, EmitterNetDense)}
        self._det_features = {nm for nm, h in self.emitters.items() if isinstance(h, EmitterNetDenseDet)}
        self._frame = {nm: h.encode_frames for nm, h in self.emitters.items() if isinstance(h, EmitterNetDenseFrame)}
        for nm in self._frame:
            self._window[nm] = self.emitters[nm].fuse_windows
        # CUDA-graph modes (reduce-overhead, max-autotune): the graphs' output buffers are reused by the next replay -> clone
        cg = _cloned if compile_mode in ('reduce-overhead', 'max-autotune') else (lambda f, step=False: f)
        self._inputs = _batch_inputs
        if self.compiled:
            for nm, h in self.emitters.items():
                h._diag_idx(next(h.parameters()).device)   # the device index cache exists before tracing (key = the tensors' device)
                if nm in self._window:
                    if nm in self._frame:
                        encoder = cg(UC.maybe_compile(h.encode_batch, cmode, **kw), step=True)
                        self._frame[nm] = functools.partial(h.encode_frames, batch_fn=encoder)
                    self._window[nm] = cg(UC.maybe_compile(self._window[nm], cmode, **kw), step=True)
                    self._fwd[nm] = cg(UC.maybe_compile(h.forward, cmode, **kw), step=True)
                    continue
                parts = [cg(UC.maybe_compile(f, cmode, **kw)) for f in (h.inputs, h.trunk, h.readout)]
                self._fwd[nm] = functools.partial(_forward3, *parts)
            if not self._window:
                tm = col.fixed_z() if col is not None else None
                self._inputs = cg(UC.maybe_compile(functools.partial(_batch_inputs, tmpl=tm or col), cmode, **kw), step=True)
        self.det_fn = self.detector
        if UC.resolve(compile_detector):
            self.det_fn = UC.maybe_compile(self.detector, compile_detector, **kw)
            if self._det_features:
                # The head stream may still be reading the last tap when the detector replays its graph.
                self.det_fn = cg(self.det_fn, step=True)

    def _head_call(self, nm, pt, off, nbp, ilp, psf=None):
        h = self.emitters[nm]
        if psf is None:
            psf = self.col(off) if self.col is not None else None
        fwd = self._fwd.get(nm, h)
        with _precision_ctx(self.precision):
            if h.illum:
                return fwd(pt, None, off, psf, nbp, ilp)
            return fwd(pt, None, off, psf, nbp)

    def _dense_call(self, nm, features, pt, off, stamp, psf, outs):
        if not uses_psf(self.emitters[nm]):
            psf = None  # A mixed diagnostic front may have rendered a template for another head.
        with _precision_ctx(self.precision):
            compact = 'wt' not in outs and 'w' not in outs and not torch.backends.cuda.matmul.allow_tf32
            return self._fwd.get(nm, self.emitters[nm])(features, pt, off, stamp, psf, compact=compact)

    def _dense_fifo(self, batch, outs, columns):
        def emit(data, take):
            off = data['off']
            psf = self.col(off) if self.col is not None else None
            for nm in self.emitters:
                o = self._dense_call(nm, data['features', nm], data['pt'], off, data['stamp'], psf, outs)
                o['x'], o['y'] = data['x'] + o['dxy'][:, 0], data['y'] + o['dxy'][:, 1]
                for k in outs:
                    columns[nm][k].append(o[k][:take].float())
        return _DenseFIFO(batch, emit)

    def _frame_caches(self, frames, starts, det_batch, origin=(0, 0)):
        return {nm: FrameFeatureCache(frames, starts, det_batch, self.emitters[nm].T,
                                      functools.partial(encode, **crop_arguments(self.emitters[nm], origin)))
                for nm, encode in self._frame.items()}

    def _dense_piece(self, frames, nbr, illum, piece, first, det_batch, batch, possible, outs, fifo=None, frame_caches=None, det_features=None, origin=(0, 0)):
        """Gather this detector batch before releasing its maps (2026-11-21). Queue pass-1 crops in fifo.
        For pass 2, run the fixed-size heads here to retain the slot within this piece when pruning."""
        if frame_caches:
            with _precision_ctx(self.precision):
                for cache in frame_caches.values():
                    cache.advance()
        n = len(piece['w'])
        if possible is None:
            batches = range(0, n, batch)
        else:
            slots = _EmitterSlots(n, batch)
            slots.append(possible)
            packed = slots.ready(final=True)
            batches = torch.from_numpy(packed).to(frames.device, non_blocking=True).unbind()
        columns = {nm: {k: [] for k in outs} for nm in self.emitters}
        if not len(batches):
            if fifo is not None:
                return
            return {nm: {k: frames.new_zeros((n, *_HEAD_SHAPES.get(k, ()))) for k in outs} for nm in self.emitters}

        def pad_batch(v):
            if self.compiled and len(v) < det_batch:
                return torch.cat([v, v[-1:].expand(det_batch - len(v), *v.shape[1:])])
            return v

        with _precision_ctx(self.precision):
            features = {}
            for nm, fn in self._window.items():
                inputs = frame_caches[nm].windows() if nm in self._frame else frames
                il = pad_batch(illum) if self.emitters[nm].illum else None
                if nm in self._det_features:
                    features[nm] = fn(pad_batch(inputs), pad_batch(nbr), il, pad_batch(det_features),
                                      **crop_arguments(self.emitters[nm], origin))
                else:
                    net = self.emitters[nm]
                    context = net.window_context(frames, nbr) if nm in self._frame else nbr
                    features[nm] = fn(pad_batch(inputs), pad_batch(context), il, **crop_arguments(net, origin))
        pad = (PP // 2,) * 4
        photons = F.pad(frames.contiguous(memory_format=torch.channels_last), pad)
        height, width = photons.shape[-2:]
        axis = torch.arange(PP, device=frames.device)
        offsets = axis[:, None] * width + axis
        mixed = len(features) < len(self.emitters)
        neighbors = F.pad(nbr, pad) if mixed else None
        il_pad = F.pad(illum, pad) if any(h.illum for nm, h in self.emitters.items() if nm not in features) else None
        for group in batches:
            if possible is None:
                take = min(batch, n - group)
                idx = slice(group, group + batch) if fifo is not None or take == batch else torch.arange(
                    group, group + batch, device=frames.device).clamp_max(n - 1)
            else:
                idx = group
                take = batch
            b, iy, ix, x, y, lg = (piece[k][idx] for k in ('w', 'iy', 'ix', 'x', 'y', 'lg'))
            b = b - first
            off = torch.stack([x - ix.float(), y - iy.float()], 1)
            st = own_stamp(off, lg.sigmoid(), iy, ix, *frames.shape[-2:])
            pixels = dense_patch_indices(b, iy, ix, height, width, offsets)
            pt = gather_dense_pixels(photons, pixels)
            if fifo is not None:
                data = dict(pt=pt, off=off, stamp=st, x=x, y=y)
                for nm, store in features.items():
                    data['features', nm] = gather_dense_pixels(store, pixels)
                fifo.append(data)
                continue
            psf = self.col(off) if self.col is not None else None
            for nm, net in self.emitters.items():
                if nm in features:
                    fp = gather_dense_pixels(features[nm], pixels)
                    o = self._dense_call(nm, fp, pt, off, st, psf, outs)
                else:
                    nbp = gather_patches(neighbors, b, iy, ix)
                    nbp[:, 0] = (nbp[:, 0] - st).clamp_min(0)
                    ilp = gather_patches(il_pad, b, iy, ix) if net.illum else None
                    o = self._head_call(nm, pt, off, nbp, ilp, psf)
                o['x'], o['y'] = x + o['dxy'][:, 0], y + o['dxy'][:, 1]
                for k in outs:
                    columns[nm][k].append(o[k][:take].float())
        if fifo is not None:
            return
        inv = None
        if possible is not None:
            inv = torch.from_numpy(slots.inverse[0]).to(frames.device, non_blocking=True).clamp_min(0)
        for d in columns.values():
            for k, parts in d.items():
                v = torch.cat(parts)
                d[k] = v if inv is None else v[inv]
        return columns

    @torch.no_grad()
    def run(self, frames, starts, k_cand, PWall=None, det_batch=64, emitter_batch=1024, streams=True, outs=('I', 'L', 'C', 'bg', 'x', 'y', 'lsxy', 'z', 'lsz', 'bz'),
            ev=None, *, possible=None, origin=(0, 0)):
        """frames [F,S,S] (photons, chunk), starts: window starts (relative frame index), PWall [nW,T,5] (pass 2) ->
        dict of per-candidate GPU tensors (queue order = window order, top-k order within a window, as the originals):
        w (window index), iy, ix, x_det, y_det, logit + per head {name: {out: tensor}}. With the pass-2 predicate
        possible(w, x, y), only the head outputs at out['possible'] are defined."""
        from simcode.detector.select import select_subpixel
        det_kwargs = crop_arguments(self.detector, origin)
        dev = self.dev; ev = ev or _Ev()
        _, S, _ = frames.shape; h = PP // 2
        nW = len(starts)
        st_t = torch.tensor(starts, device=dev, dtype=torch.long)
        dt = torch.arange(T, device=dev)
        framesP = None if self._window else F.pad(frames, (h, h, h, h))[:, None]                          # [F,1,S+20,S+20]
        nbrP = None if self._window else torch.zeros(nW, 2, S + 2 * h, S + 2 * h, device=dev)
        s_det = torch.cuda.Stream() if streams else torch.cuda.current_stream()
        s_head = torch.cuda.Stream() if streams else torch.cuda.current_stream()
        main = torch.cuda.current_stream()
        s_det.wait_stream(main); s_head.wait_stream(main)
        Q = {k: [] for k in ('w', 'iy', 'ix', 'x', 'y', 'lg')}
        res = {nm: {k: [] for k in outs} for nm in self.emitters}
        capacity = nW * min(k_cand, S * S)
        slots = _EmitterSlots(capacity, emitter_batch) if possible is not None and nW and not self._window else None
        storage = {}                   # pass 2: compact detector metadata, addressed by the slots across detector batches
        allocated = 0
        pend = []
        npend = 0; keep_alive = []

        def head(cur, take):
            done = ev.rec('head', s_head)
            w, iy, ix, xs, ys, lg = (cur[k] for k in ('w', 'iy', 'ix', 'x', 'y', 'lg'))
            off, pt, nbp, ilp, psf = self._inputs(framesP, nbrP, st_t, w, iy, ix, xs, ys, lg, PWall)
            template = () if psf is None else (psf,)
            for nm in self.emitters:
                o = self._head_call(nm, pt, off, nbp, ilp, *template)
                o['x'] = xs + o['dxy'][:, 0]; o['y'] = ys + o['dxy'][:, 1]
                for k in outs:
                    res[nm][k].append(o[k][:take].float())
            done()
            keep_alive.append(cur)

        def drain_slots(final=False):
            batches = slots.ready(final)
            if len(batches):
                with torch.cuda.stream(s_head):
                    s_head.wait_stream(s_det)
                    for idx in torch.from_numpy(batches).to(dev, non_blocking=True).unbind():
                        head({k: v[idx] for k, v in storage.items()}, emitter_batch)

        def drain_fifo():
            nonlocal npend
            with torch.cuda.stream(s_head):
                s_head.wait_stream(s_det)
                if npend < emitter_batch:
                    pend.append({k: v[-1:].expand(emitter_batch - npend) for k, v in pend[-1].items()})
                head({k: torch.cat([p[k] for p in pend]) for k in Q}, npend)
            pend.clear()
            npend = 0

        frame_caches = self._frame_caches(frames, starts, det_batch, origin)
        detector_cache = None
        if getattr(self.detector, 'shared_frame_ch', 0):
            encode = functools.partial(self.detector.encode_frames, origin=origin)
            detector_cache = FrameFeatureCache(frames, starts, det_batch, self.detector.T, encode)
        dense_masks = []
        previous_head = None
        # Pass 2 keeps the per-piece slot assignment used by its pruning oracle. Pass 1 stores all rows.
        fifo = None
        if self._window and len(self._window) == len(self.emitters) and PWall is None and possible is None:
            fifo = self._dense_fifo(emitter_batch, outs, res)
        for bi in range(0, nW, det_batch):
            end = min(bi + det_batch, nW)
            with torch.cuda.stream(s_det):
                done = ev.rec('detector', s_det)
                x = frames[st_t[bi:end, None] + dt]
                il = None
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if self.detector.illum or (self._window and any(h.illum for h in self.emitters.values())):
                        from simcode.pattern import illumination as IL
                        il = IL.illum_maps(PWall[bi:end], S, S)
                    if detector_cache is not None:
                        detector_cache.advance()
                        det_kwargs['encoded'] = detector_cache.windows()
                    if self._det_features:
                        dd = self.det_fn(x, il if self.detector.illum else None, return_features=True, **det_kwargs)
                    elif self.detector.illum:
                        dd = self.det_fn(x, il, **det_kwargs)
                    else:
                        dd = self.det_fn(x, **det_kwargs)
                lgm = dd['logit'].float(); lgm = lgm[:, 0] if lgm.dim() == 4 else lgm
                c = select_subpixel(lgm, dd['dxy'].float(), k_cand, p_min=THR0, radius=0.7, fixed_iterations=True)
                nb = nbr_map_padded(lgm, c['b'], c['iy'], c['ix'], c['x'], c['y'], c['logit'])
                if nbrP is not None:
                    nbrP[bi:end, :, h:h + S, h:h + S] = nb
                valid = torch.isfinite(c['logit']) & (torch.sigmoid(c['logit']) >= CAND_PMIN)
                if slots is None:
                    sel = torch.nonzero(valid)[:, 0]     # count sync, on the detector stream
                else:
                    # One host transfer supplies both the compact indices and the per-slot scheduling decisions.
                    ok = possible(c['b'] + bi, c['x'], c['y'])
                    status = (valid.to(torch.uint8) * (1 + ok.to(torch.uint8))).cpu().numpy()
                    selected = np.flatnonzero(status)
                    sel = torch.from_numpy(selected).to(dev, non_blocking=True)
                    start = slots.size
                    slots.append(status[selected] == 2)
                piece = dict(w=c['b'][sel] + bi, iy=c['iy'][sel], ix=c['ix'][sel], x=c['x'][sel], y=c['y'][sel], lg=c['logit'][sel])
                if slots is not None:
                    if not storage or slots.size > allocated:
                        # Size for the observed density; a later dense region grows the buffers geometrically.
                        # The old buffers can still be serving earlier gathers on the head stream.
                        allocated = min(capacity, max(2 * allocated, (slots.size * nW + end - 1) // end, slots.size))
                        for k, v in piece.items():
                            buf = v.new_empty(allocated)
                            if k in storage:
                                buf[:start].copy_(storage[k][:start])
                                storage[k].record_stream(s_head)
                            storage[k] = buf
                    for k, v in piece.items():
                        storage[k][start:slots.size] = v
                mask = None
                if self._window and possible is not None:
                    ok = possible(piece['w'], piece['x'], piece['y'])
                    dense_masks.append(ok)
                    mask = ok.cpu().numpy()
                done()
            if self._window:
                with torch.cuda.stream(s_head):
                    s_head.wait_stream(s_det)
                    done = ev.rec('head', s_head)
                    det_features = dd.get('features')
                    del dd
                    for v in (x, nb, il, det_features, *piece.values()):
                        if v is not None: v.record_stream(s_head)
                    cols = self._dense_piece(x, nb, il, piece, bi, det_batch, emitter_batch, mask, outs, fifo, frame_caches, det_features, origin)
                    del det_features
                    if fifo is None:
                        for nm, d in cols.items():
                            for k, v in d.items(): res[nm][k].append(v)
                    for k in Q: Q[k].append(piece[k])
                    done()
                    # Two batches in flight: the next detector overlaps this head, but cannot outrun it by a chunk.
                    if previous_head is not None: s_det.wait_event(previous_head)
                    previous_head = s_head.record_event()
            elif slots is not None:
                drain_slots()
            else:
                for k in Q: Q[k].append(piece[k])
                pos = 0
                while pos < len(sel):
                    take = min(emitter_batch - npend, len(sel) - pos)
                    pend.append({k: v[pos:pos + take] for k, v in piece.items()})
                    npend += take
                    pos += take
                    if npend == emitter_batch:
                        drain_fifo()
        if slots is not None:
            drain_slots(final=True)
        elif npend:
            drain_fifo()
        if fifo is not None and fifo.count:
            with torch.cuda.stream(s_head):
                done = ev.rec('head', s_head)
                fifo.finish()
                done()
        main.wait_stream(s_head); main.wait_stream(s_det)
        if slots is None:
            out = {k: torch.cat(v) if v else torch.zeros(0, device=dev) for k, v in Q.items()}
            if possible is not None:
                out['possible'] = torch.cat(dense_masks) if dense_masks else torch.empty(0, dtype=torch.bool, device=dev)
        else:
            out = {k: v[:slots.size] for k, v in storage.items()}
            inv = torch.from_numpy(np.concatenate(slots.inverse)).to(dev, non_blocking=True)
            out['possible'] = inv >= 0
            inv = inv.clamp_min(0)
        # Preserve the full chunk shape for the reductions and flags. Values at rejected indices are private to pass 2
        # and excluded by 'possible'. No dummy network call is needed when every candidate was ruled out.
        heads = {}
        for nm, columns in res.items():
            heads[nm] = {}
            for k, parts in columns.items():
                if parts:
                    v = torch.cat(parts)
                    heads[nm][k] = v if slots is None else v[inv]
                else:
                    heads[nm][k] = torch.zeros((len(out['w']), *_HEAD_SHAPES.get(k, ())), device=dev)
        out['emitters'] = heads
        # Q and res own allocations on the worker streams. Their final copies on main must finish before reuse there.
        s_head.wait_stream(main); s_det.wait_stream(main)
        out['_keep'] = keep_alive
        return out


def _flags(I, ws, gx, gy, l0, last_start, crop, own0, own1, dev):
    """time centroid + the `out` rule of pass1_inference.Pass1Front.run_chunk (central half, first / last loaded window ends, crop, own frames)"""
    Ip = I.clamp(min=0)
    tc = (Ip * torch.arange(T, device=dev).float()[None]).sum(1) / Ip.sum(1).clamp(min=1e-3)
    central = (tc >= T / 4 - 0.5) & (tc < 3 * T / 4 - 0.5)
    central |= (ws == l0) & (tc < T / 4 - 0.5)
    central |= (ws == l0 + last_start) & (tc >= 3 * T / 4 - 0.5)
    x0c, y0c, szc = crop
    inside = (gx >= x0c) & (gx < x0c + szc) & (gy >= y0c) & (gy < y0c + szc)
    fabs = ws.float() + tc
    return tc, fabs, central & inside & (fabs >= own0) & (fabs < own1)


def _np(r):
    """Queue the columns on their producing stream, then wait once before exposing the host arrays."""
    cpu = {k: (v.float() if v.is_floating_point() else v).to('cpu', non_blocking=True) for k, v in r.items()}
    for dev in {v.device for v in r.values() if v.is_cuda}:
        torch.cuda.current_stream(dev).synchronize()
    return {k: v.numpy() for k, v in cpu.items()}


# ------------------------------------------------------------------------------------------------ pass 1
class Pass1FrontFast:
    """= pass1_inference.Pass1Front (same constructor arguments) with the queued front-end"""

    def __init__(self, calib_path, emitter=EMITTER, detector=DETECTOR, dev='cuda', **opts):
        from simcode.emitter import model as EM
        from simcode.simulate.simulator import Simulator
        self.EM = EM
        self.detector, self.emitter = EM.load_pair(detector, emitter)
        self.col = EM.PSFCol(Simulator(calib_path, H=32, W=32, T=T, device=dev)) if EM.uses_psf(self.emitter) else None
        self.dev = dev
        self.front = QueuedFront(self.detector, {'h': self.emitter}, self.col, dev, **opts)     # opts: QueuedFront inference options

    @torch.no_grad()
    def run_chunk(self, movie: TiffMovie, cal, f0, f1, crop=(5, 5, 110), margin=5, pad=12, det_batch=64, emitter_batch=1024, streams=True,
                  timing=None, keep_gpu=False):
        dev = self.dev
        timing = timing if timing is not None else {}
        tw = time.time()
        X0, Y0, S = region(movie, crop, margin)
        own0, own1 = f0, min(f1, movie.n)
        l0 = max(f0 - pad, 0) // 6 * 6; l1 = min(own1 + pad, movie.n)
        t_ = time.time()
        mov = movie.read(l0, l1, Y0, X0, S)
        off = torch.tensor(cal['offset'][Y0:Y0 + S, X0:X0 + S], device=dev)
        frames = (torch.tensor(mov, device=dev) - off) * cal['gain']
        torch.cuda.synchronize(); timing['read'] = timing.get('read', 0) + time.time() - t_
        Fn = frames.shape[0]
        starts = list(range(0, Fn - T + 1, T // 2))
        k_cand = int(640 * S * S / 64 ** 2)
        ev = _Ev()
        q = self.front.run(frames, starts, k_cand, det_batch=det_batch, emitter_batch=emitter_batch, streams=streams, ev=ev, origin=(X0, Y0))
        oh = dict(q['emitters']['h']); oh.update(self.EM.emitter_z(self.emitter, oh))
        I = oh['I']
        ws = torch.tensor(starts, device=dev)[q['w']] + l0
        gx, gy = oh['x'] + X0, oh['y'] + Y0
        tc, fabs, out = _flags(I, ws, gx, gy, l0, starts[-1], crop, own0, own1, dev)
        sp = oh['lsxy'].exp()
        sI = (oh['L'] ** 2).sum(-1).sqrt()
        r = dict(wstart=ws, x=gx, y=gy, sx=sp[:, 0], sy=sp[:, 1], z=oh['z'], sz=oh['lsz'].exp(), bzx=oh['bz'][:, 0], bzy=oh['bz'][:, 1],
                 p=torch.sigmoid(q['lg'].float()),
                 phot=I.sum(1), phot_t=I, I=I, sI=sI, bg=oh['bg'], L=oh['L'], C=oh['C'], out=out, tc=tc, frame=fabs,
                 x_det=q['x'] + X0, y_det=q['y'] + Y0)
        R = r if keep_gpu else _np(r)
        if not keep_gpu: R['wstart'] = R['wstart'].astype(np.int64)
        for k, v in ev.totals().items(): timing[k] = timing.get(k, 0) + v
        timing['wall'] = timing.get('wall', 0) + time.time() - tw
        del q, oh, frames
        if not keep_gpu: torch.cuda.empty_cache()     # shared GPUs: return the chunk buffers to the driver
        return R, dict(X0=X0, Y0=Y0, S=S, own=(own0, own1), loaded=(l0, l1))


# ------------------------------------------------------------------------------------------------ pattern solve (pass-1 rows)
@torch.no_grad()
def run_chunk_pattern_solve_fast(R, info, pattern, solve_cal, dev='cuda', solve_batch=16384, timing=None, compile='auto'):
    """pattern solve (solve_fast.solve_emitters_fast) of the stored pass-1 head outputs of the `out` rows, results kept on the GPU until the
    end of the chunk"""
    from simcode.solve import solve_fast as MF
    timing = timing if timing is not None else {}
    t_ = time.time()
    cal = json.load(open(solve_cal)) if isinstance(solve_cal, str) else dict(solve_cal)
    keep = R['out'].astype(bool)
    X0, Y0 = info['X0'], info['Y0']
    ws = R['wstart'][keep]
    idx_all = np.flatnonzero(keep)
    n = len(idx_all)
    def tt(a):
        return torch.from_numpy(np.asarray(a)).to(dev, dtype=torch.float32, non_blocking=True)
    uw, inv = np.unique(ws, return_inverse=True)
    PW = pattern_frames(pattern, (uw[:, None] + np.arange(T)[None]).reshape(-1), X0, Y0, dev).reshape(len(uw), T, 5)
    G = {k: tt(R[k][idx_all]) for k in ('I', 'L', 'C', 'x', 'y', 'sx', 'sy', 'x_det', 'y_det')}
    from simcode.processing.pass1_inference import z_inputs
    from simcode.solve import z_conditioning as ZC
    G.update(z_inputs(R, idx_all, tt))
    if 'cov_xyz' in R:
        G['cov_xyz'] = tt(R['cov_xyz'][idx_all])
    binv = torch.tensor(inv, device=dev)
    from simcode.solve.pattern import relmap_factors
    RG = relmap_factors(pattern.get('relmap'), G['x'], G['y'])      # the pattern's per-orientation intensity map (2026-11-19; None: none)
    acc = {k: [] for k in ('r', 's_cal', 'kin', 'p', 'q', 'dnll', 'r_map', 'z_hy0', 'sz_cal', 'cov_xz', 'cov_yz', 'z_prior')}
    if 'cov_xyz' in G:
        acc['cov_xy'] = []
    for c0 in range(0, n, solve_batch):
        sl = slice(c0, c0 + solve_batch)
        o = dict(I=G['I'][sl], L=G['L'][sl], C=G['C'][sl], x=G['x'][sl] - X0, y=G['y'][sl] - Y0, lsxy=torch.log(torch.stack([G['sx'][sl], G['sy'][sl]], 1)),
                 x_det=G['x_det'][sl] - X0, y_det=G['y_det'][sl] - Y0, z=G['z'][sl], lsz=G['lsz'][sl], bz=G['bz'][sl])
        if 'cov_xyz' in G:
            o['cov_xyz'] = G['cov_xyz'][sl]
        if RG is not None: o['relg'] = RG[sl]
        so = MF.solve_emitters_fast(o, PW, binv[sl], cal, compile=compile)
        so.update(ZC.z_columns(o, so))
        if 'dnll' not in so: so['dnll'] = torch.full_like(so['q'], float('nan'))
        for k in acc: acc[k].append(so.get(k, so['r']))
    # the pass-1 emitter network's own result (table locs_p1_net): position with the calibration's prior_off removed (the solve's
    # prior centre), its sd, z = the network's 3D prior at that position (z_given_xy at r = r0: z prior, sd incl. b^2 s^2)
    r0 = torch.stack([G['x'], G['y']], 1) - torch.tensor(cal['prior_off'], device=dev, dtype=torch.float32)[None]
    sp = torch.stack([G['sx'], G['sy']], 1)
    zn, szn, cvn = ZC.z_given_xy(dict(z=G['z'], lsz=G['lsz'], bz=G['bz']), r0, r0, sp)
    if 'cov_xyz' in G:
        szn = G['cov_xyz'][:, 2, 2].sqrt()
        cvn[:, 1:] = G['cov_xyz'][:, 2, :2]
    net = dict(x_net=r0[:, 0], y_net=r0[:, 1], sx_net=sp[:, 0], sy_net=sp[:, 1], z_net=zn, sz_net=szn,
               cov_xz_net=cvn[:, 1], cov_yz_net=cvn[:, 2])
    if 'cov_xyz' in G:
        net['cov_xy_net'] = G['cov_xyz'][:, 0, 1]
    solved = {k: torch.cat(v).float() if v else torch.empty((0, 2) if k in ('r', 's_cal', 'r_map') else (0,), device=dev)
              for k, v in acc.items()}
    A = _np(dict(solved, **net))
    out = {}
    out['x_hy0'] = A['r'][:, 0] + X0; out['y_hy0'] = A['r'][:, 1] + Y0
    out['sig_hy0'] = A['s_cal'].mean(1) if n else np.zeros(0, np.float32)
    out['kin_hy'] = A['kin'].astype(np.float32)
    out['fringe_hy'] = np.full(n, np.nan, np.float32)
    out['pf_hy'] = A['p'].astype(np.float32)
    out['chi2_hy'] = A['q'].astype(np.float32)
    out['B_hy'] = np.full(n, np.nan, np.float32); out['Klin_hy'] = np.full(n, np.nan, np.float32)
    out['sx_cal'] = A['s_cal'][:, 0]; out['sy_cal'] = A['s_cal'][:, 1]
    out['q_dof'] = A['q'].astype(np.float32)
    out['phot'] = R['phot'][idx_all].astype(np.float32)
    out['x_prior'] = R['x'][idx_all].astype(np.float32); out['y_prior'] = R['y'][idx_all].astype(np.float32)
    out['dnll'] = A['dnll'].astype(np.float32)
    out['x_map'] = A['r_map'][:, 0] + X0; out['y_map'] = A['r_map'][:, 1] + Y0
    for k in ('z_hy0', 'sz_cal', 'cov_xz', 'cov_yz', 'z_prior'): out[k] = A[k]
    if 'cov_xy' in A:
        out['cov_xy'] = A['cov_xy']
    out.update({k: A[k] for k in net})
    out = {k: np.asarray(v, np.float32) for k, v in out.items()}
    if str(dev).startswith('cuda'):
        torch.cuda.synchronize()
    timing['solve'] = timing.get('solve', 0) + time.time() - t_
    out.update(wstart=ws, frame=R['frame'][keep], p=R['p'][keep], I_net=R['I'][keep])
    return out


# ------------------------------------------------------------------------------------------------ pattern-aware pass 2
class Pass2FrontFast:
    """= pass2_inference.Pass2Front (same constructor arguments) with the queued front-end and one chunk-wide pattern solve"""

    def __init__(self, calib_path, emitter=None, detector=None, dev='cuda', compile='auto', **opts):
        from simcode.emitter import model as EM
        from simcode.solve import z_conditioning as ZC
        from simcode.simulate.simulator import Simulator
        emitter = emitter or EMITTER_PASS2; detector = detector or DETECTOR_PASS2
        self.ZC = ZC
        self.detector, self.emitter = EM.load_pair(detector, emitter)
        self.col = EM.PSFCol(Simulator(calib_path, H=32, W=32, T=T, device=dev)) if EM.uses_psf(self.emitter) else None
        self.dev = dev
        self.front = QueuedFront(self.detector, dict(h=self.emitter), self.col, dev, **opts)    # opts: QueuedFront inference options
        self.compile = compile          # pattern solve LM step

    @torch.no_grad()
    def run_chunk(self, movie: TiffMovie, cal, f0, f1, pattern, solve_cal, p1, p1_cal, crop=(5, 5, 110), margin=5, pad=12, det_batch=64,
                  emitter_batch=1024, streams=True, solve_batch=16384, timing=None, return_head=False, *, prune_candidates=True):
        """p1 = the chunk's stored pass-1 rows (pass1_<f0>.npz), p1_cal = the pass-1 solve calibration: z from pass 1
        (= pass2_inference.Pass2Front.run_chunk; solve/z_conditioning.pass1_z_columns). prune_candidates=False runs
        the emitter on the full FIFO candidate list, for direct comparison with the slot-preserving queue."""
        from simcode.solve import solve_fast as MF
        dev = self.dev
        timing = timing if timing is not None else {}
        tw = time.time()
        scal = json.load(open(solve_cal)) if isinstance(solve_cal, str) else dict(solve_cal)
        front = self.front
        X0, Y0, S = region(movie, crop, margin)
        own0, own1 = f0, min(f1, movie.n)
        l0 = max(f0 - pad, 0) // 6 * 6; l1 = min(own1 + pad, movie.n)
        t_ = time.time()
        mov = movie.read(l0, l1, Y0, X0, S)
        off = torch.tensor(cal['offset'][Y0:Y0 + S, X0:X0 + S], device=dev)
        frames = (torch.tensor(mov, device=dev) - off) * cal['gain']
        torch.cuda.synchronize(); timing['read'] = timing.get('read', 0) + time.time() - t_
        Fn = frames.shape[0]
        starts = list(range(0, Fn - T + 1, T // 2))
        PF = pattern_frames(pattern, np.arange(l0, l1), X0, Y0, dev)
        PWall = PF.unfold(0, T, T // 2).transpose(1, 2).contiguous()                   # [nW,T,5]
        k_cand = int(640 * S * S / 64 ** 2)
        ev = _Ev()
        outs = ('I', 'L', 'C', 'x', 'y', 'lsxy') + (('bg',) if return_head else ())
        possible = _pass2_possible(starts, l0, own0, own1, crop, X0, Y0, dev) if prune_candidates else None
        q = front.run(frames, starts, k_cand, PWall=PWall, det_batch=det_batch, emitter_batch=emitter_batch, streams=streams, outs=outs, ev=ev, possible=possible, origin=(X0, Y0))
        oh = dict(q['emitters']['h']); oh['x_det'] = q['x']; oh['y_det'] = q['y']
        I = oh['I']
        ws = torch.tensor(starts, device=dev)[q['w']] + l0
        tc, fabs, keep = _flags(I, ws, oh['x'] + X0, oh['y'] + Y0, l0, starts[-1], crop, own0, own1, dev)
        if possible is not None: keep &= q['possible']
        k_ = torch.nonzero(keep)[:, 0]
        o = {kk: v[k_] for kk, v in oh.items()}
        if pattern.get('relmap') is not None:              # the pattern's per-orientation intensity map at each row (2026-11-19)
            from simcode.solve.pattern import relmap_factors
            o['relg'] = relmap_factors(pattern['relmap'], o['x'] + X0, o['y'] + Y0)
        bw = q['w'][k_]
        done = ev.rec('solve')
        acc = {k: [] for k in ('r', 's_cal', 'q', 'kin')}
        for c0 in range(0, len(k_), solve_batch):
            sl = slice(c0, c0 + solve_batch)
            oc = {kk: v[sl] for kk, v in o.items()}
            so = MF.solve_emitters_fast(oc, PWall, bw[sl], scal, compile=self.compile)
            for k in acc: acc[k].append(so[k])
        done()
        so = {k: torch.cat(v) if v else torch.zeros((0, 2) if k in ('r', 's_cal') else 0, device=dev) for k, v in acc.items()}
        sp = o['lsxy'].exp()
        ph = o['I'].sum(1)
        p = torch.sigmoid(q['lg'])
        r = dict(wstart=ws[k_], x_hy0=so['r'][:, 0] + X0, y_hy0=so['r'][:, 1] + Y0, sx_cal=so['s_cal'][:, 0], sy_cal=so['s_cal'][:, 1],
                 sig_hy0=so['s_cal'].mean(1), q_dof=so['q'], kin_hy=so['kin'].float(), phot=ph, p=p[k_],
                 x_prior=o['x'] + X0, y_prior=o['y'] + Y0, x_det=o['x_det'] + X0, y_det=o['y_det'] + Y0,
                 frame=fabs[k_], I_net=o['I'])
        r.update(self.ZC.pass2_columns(p1, p1_cal, scal, r['wstart'], r['x_det'], r['y_det'],
                                       torch.stack([r['x_hy0'], r['y_hy0']], 1), so['s_cal'], r['x_prior'], r['y_prior'], sp))
        R = _np(r); R['wstart'] = R['wstart'].astype(np.int64)
        for k, v in ev.totals().items(): timing[k] = timing.get(k, 0) + v
        timing['wall'] = timing.get('wall', 0) + time.time() - tw
        if return_head:
            return R, dict(o={kk: v for kk, v in o.items()}, PWall=PWall, bw=bw, scal=scal)
        del q, oh, o, frames
        torch.cuda.empty_cache()
        return R
