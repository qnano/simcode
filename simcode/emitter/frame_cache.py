"""Bounded frame-feature storage for overlapping inference windows (2026-11-21).

Window starts are known on the host. Assign a frame a GPU slot on its first use and recycle that slot
after its last detector batch. For the regular stride-three grid this is a ring of 3*batch+3 frames.
At 128x128, eight bf16 channels and batch 64, the 195 slots occupy 48.75 MiB per emitter.
The same schedule handles gaps, repeated starts and a partial tail without polling the GPU.
"""
from collections import deque

import numpy as np
import torch


def _indices(rows):
    if len(rows) and (len(rows) == 1 or np.all(np.diff(rows) == 1)):
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return torch.as_tensor(rows, dtype=torch.long)


class FrameFeatureCache:
    def __init__(self, frames, starts, batch, t, encode, *, frame_count=None):
        self.frames, self.encode = frames, encode
        if torch.is_tensor(starts):
            starts = starts.detach().cpu().numpy()
        windows = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(t)
        if frame_count is not None:
            # Plain SMLM repeats the end frames of the movie for centred windows.
            windows = windows.clip(0, frame_count - 1)
        batches = [windows[i:i + batch] for i in range(0, len(windows), batch)]
        used = [np.unique(rows) for rows in batches]
        last = {f: i for i, ids in enumerate(used) for f in ids}
        free, slots = deque(), {}
        self.capacity = 0
        self.steps = []
        for i, (rows, ids) in enumerate(zip(batches, used)):
            new = [f for f in ids if f not in slots]
            for f in new:
                if not free:
                    free.append(self.capacity)
                    self.capacity += 1
                slots[f] = free.popleft()
            read = torch.tensor([slots[f] for f in rows.flat], dtype=torch.long)
            self.steps.append((_indices(new), _indices([slots[f] for f in new]), read, len(rows)))
            for f in ids:
                if last[f] == i:
                    free.append(slots.pop(f))
        self.store = None
        self.step = -1

    def advance(self, frames=None, first=0):
        """Encode new physical frames. A streamed block may supply the pixels starting at first."""
        self.step += 1
        source, dest, _, _ = self.steps[self.step]
        if frames is None:
            frames = self.frames
        if isinstance(source, slice):
            frames = frames[source.start - first:source.stop - first]
        elif source.numel():
            frames = frames.index_select(0, (source - first).to(frames.device, non_blocking=True))
        else:
            return
        features = self.encode(frames)
        if self.store is None:
            self.store = features.new_empty((self.capacity, *features.shape[1:]))
        if isinstance(dest, slice):
            self.store[dest].copy_(features)
        else:
            self.store.index_copy_(0, dest.to(features.device, non_blocking=True), features)

    def windows(self):
        """Ordered [B,T*K,H,W] encoder outputs. Repeated frames share a slot until this gather."""
        _, _, read, batch = self.steps[self.step]
        rows = self.store.index_select(0, read.to(self.store.device, non_blocking=True))
        return rows.view(batch, -1, *rows.shape[-2:])
