"""Scene prefetch for the v1net trainers (train6, train, train_jlearn, train_jsolve4pi): worker processes simulate (and
prepare) the next training batches while the GPU trains on the current one.

Config keys (all trainers): prefetch_workers (default 0 = everything in the trainer process, the unchanged code path; N > 0: N
spawned worker processes), prefetch_threads (torch / OpenMP / MKL threads per worker, default 2: N workers x ranks x threads should
stay well below the cores of a shared machine), prefetch_depth (finished batches queued per worker, default 2: the memory bound, at
most N x (depth + 1) batches in flight per rank).

The stream is the in-process stream, bit for bit:
  * per-step seeded sources (Sim6 / Sim4Pi6.training_scenes: every absolute step owns its RNG stream): worker w of N simulates the
    steps start + w, start + w + N, ... (step_scenes keeps the step's RNG fork open while the batch is prepared, as the in-process loop
    does), the trainer takes them round robin, in step order;
  * sequential sources (the plain trainer's Live.packets: one RNG stream over the steps): one worker (sequential=True; N > 1 is
    reduced to 1) that runs the in-process generator unchanged.
The workers get the trainer's numerical backend settings (TF32, cuDNN, deterministic algorithms) and its CUDA device; batches come
back as CUDA tensors through the queues (CUDA IPC: no copies), so a worker stays alive until the trainer closes the stream.
Under torchrun every rank starts its own workers on its own GPU with its own seed (ddp.Context.seed: the rank stride) and batch.
Resume: the stream starts at the resume step (the source gets the absolute steps). Validation batches are built in the trainer, as
before (unaffected).

Shutdown: Stream.close (end of training), the stream's generator / finalizer (an exception unwinding the trainer), an atexit finalizer
(sys.exit, KeyboardInterrupt), SIGINT ignored in the workers (Ctrl-C reaches the trainer, which closes them), and PR_SET_PDEATHSIG
(SIGTERM / SIGKILL of the trainer, e.g. torchrun tearing down a failed rank: the kernel terminates the workers).
"""
import os
import queue
import signal
import threading
import time
import traceback
import weakref

import torch

DEFAULT_THREADS = 2
DEFAULT_DEPTH = 2
_THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def workers(cfg, default=0):
    """the configured number of prefetch workers ('prefetch_workers'; the 4Pi joint-solve trainer's older key 'prefetch' is accepted)."""
    n = cfg.get('prefetch_workers')
    if n is None:
        n = cfg.get('prefetch', default)
    return max(0, int(n or 0))


def step_scenes(S, steps, **kw):
    """the training scenes of the given absolute steps of a per-step seeded source (Sim6 / Sim4Pi6.training_scenes); the step's RNG
    fork stays open until the next scene is requested, so a batch prepared from the yielded scene draws the same random numbers as in
    the in-process loop (e.g. the pattern perturbation of the pass-2 scenes)."""
    for step in steps:
        g = S.training_scenes(1, step, **kw)
        sc = next(g)
        yield sc
        g.close()


def backend_flags():
    """the numerical settings of this process that the workers copy (bit-identical batches)."""
    return dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


def _apply_flags(f):
    torch.backends.cuda.matmul.allow_tf32 = f['matmul_tf32']; torch.backends.cudnn.allow_tf32 = f['cudnn_tf32']
    torch.backends.cudnn.benchmark = f['cudnn_benchmark']; torch.backends.cudnn.deterministic = f['cudnn_deterministic']
    if f['deterministic']:
        torch.use_deterministic_algorithms(True, warn_only=f['warn_only'])


def _pdeathsig():
    """Linux: SIGTERM to this process when the trainer dies (also on SIGKILL of the trainer)."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGTERM)       # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _put(q, item, stop):
    while not stop.is_set():
        try:
            q.put(item, timeout=1.0)
            return True
        except queue.Full:
            pass
    return False


def _worker(source, steps, q, stop, device, flags, threads, ppid, title=''):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _pdeathsig()
    if os.getppid() != ppid:            # the trainer is already gone
        return
    try:
        from simcode.util.proctitle import set_title
        set_title('sim', title)
    except Exception:
        pass
    torch.set_num_threads(threads)
    if device is not None:
        torch.cuda.set_device(device)
    _apply_flags(flags)
    try:
        it = iter(source(steps))
        for step in steps:
            if not _put(q, ('item', step, next(it)), stop):
                break
        else:
            _put(q, ('done', None, None), stop)
    except BaseException:
        _put(q, ('error', None, traceback.format_exc()), stop)
    # stay alive: the trainer may still hold CUDA tensors of the last batches (memory of this process); ended by SIGTERM from the
    # trainer's close() (no exit-time destructors: no 'producer terminated' warnings) or when the trainer is gone
    q.cancel_join_thread()
    while os.getppid() == ppid:
        time.sleep(1.0)


def _shutdown(procs, stop):
    stop.set()                  # a worker blocked in a full queue stops producing
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join(10.0)
        if p.is_alive():
            p.kill(); p.join(5.0)


class Prefetch:
    """n worker processes producing the batches of the steps range(start, stop). source: a picklable callable (a module-level
    function or functools.partial of one) called in the worker as source(steps) -> iterable of the batches of exactly those absolute
    steps, in order (it builds its own simulator / frozen networks). get(step) returns the batch of step (steps in increasing order)."""
    def __init__(self, source, start, stop, n=1, depth=DEFAULT_DEPTH, threads=DEFAULT_THREADS, sequential=False, device=None):
        import torch.multiprocessing as mp
        if sequential and n > 1:
            print(f'scene prefetch: a sequential scene stream, 1 worker (not {n})', flush=True)
            n = 1
        if device is None and torch.cuda.is_available():
            device = torch.cuda.current_device()
        mc = mp.get_context('spawn')
        self.start, self.stop, self.n = start, stop, max(1, n)
        self._stop = mc.Event()
        self.q = [mc.Queue(max(1, int(depth))) for _ in range(self.n)]
        flags = backend_flags()
        base_title = os.environ.get('SIMCODE_PROCTITLE', '')
        self.p = [mc.Process(target=_worker, daemon=True, name=f'prefetch{w}',
                             args=(source, range(start + w, stop, self.n), self.q[w], self._stop, device, flags, int(threads), os.getpid(),
                                   f'{base_title} w{w}'.strip()))
                  for w in range(self.n)]
        # the workers inherit the thread limits (set before their first import of torch / numpy) and an ignored SIGINT
        old_env = {k: os.environ.get(k) for k in _THREAD_ENV}
        main = threading.current_thread() is threading.main_thread()
        old_int = signal.signal(signal.SIGINT, signal.SIG_IGN) if main else None
        try:
            os.environ.update({k: str(int(threads)) for k in _THREAD_ENV})
            for p in self.p:
                p.start()
        finally:
            for k, v in old_env.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
            if main:
                signal.signal(signal.SIGINT, old_int)
        self._final = weakref.finalize(self, _shutdown, self.p, self._stop)
        self.wait_s = 0.0

    def get(self, step):
        w = (step - self.start) % self.n
        q, p = self.q[w], self.p[w]
        t0 = time.perf_counter()
        while True:
            try:
                kind, s, item = q.get(timeout=30)
                break
            except queue.Empty:
                if not p.is_alive():
                    raise RuntimeError(f'scene prefetch worker {w} died (exit code {p.exitcode})') from None
        self.wait_s += time.perf_counter() - t0
        if kind == 'error':
            raise RuntimeError(f'scene prefetch worker {w} failed:\n{item}')
        if kind != 'item' or s != step:
            raise RuntimeError(f'scene prefetch worker {w}: expected step {step}, got {kind} {s}')
        return item

    def close(self):
        self._final()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Stream:
    """(step, batch) for step in range(start, stop): from prefetch workers (cfg prefetch_workers > 0, started at construction, i.e.
    while the trainer still validates) or the in-process iterable local ((step, batch) pairs, the unchanged path). Iterate once;
    close() at the end (also run when the stream is garbage collected or at interpreter exit). wait_s: the trainer's time waiting
    for the workers (0 in process)."""
    def __init__(self, cfg, source, start, stop, local, sequential=False, default=0):
        self.n = workers(cfg, default)
        self.pf, self._last = None, 0.0
        if self.n > 0 and start < stop:
            self.pf = Prefetch(source, start, stop, self.n, depth=cfg.get('prefetch_depth', DEFAULT_DEPTH),
                               threads=cfg.get('prefetch_threads', DEFAULT_THREADS), sequential=sequential)
            self.n = self.pf.n
            self.it = ((s, self.pf.get(s)) for s in range(start, stop))
        else:
            self.it = iter(local)

    @property
    def wait_s(self):
        return self.pf.wait_s if self.pf is not None else 0.0

    def log(self, nsteps):
        """{'prefetch_wait_s': the mean wait per step since the last call} with prefetch workers, else {} (for the trainers' log lines)"""
        if self.pf is None:
            return {}
        w = self.wait_s
        d, self._last = w - self._last, w
        return {'prefetch_workers': self.n, 'prefetch_wait_s': d/max(nsteps, 1)}

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.it)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.pf is not None:
            self.pf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
