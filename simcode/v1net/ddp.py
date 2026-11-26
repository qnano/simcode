"""Optional data-parallel training of the v1net trainers (train6, train, train_pint, train_jlearn) on several GPUs.

Off by default: `python -m simcode.v1net.train6 --config run.json` is a single process and runs the unchanged code path (Context.on is
False, nothing below is called). Under torchrun the trainers run one process per GPU:

    torchrun --standalone --nproc_per_node 2 -m simcode.v1net.train6 --config run.json

(CUDA_VISIBLE_DEVICES selects the GPUs; rank r uses cuda:LOCAL_RANK.)

What changes under torchrun (world size W > 1):
  * scenes: every rank simulates its own live training scenes, Sim6 seed = seed + rank x RANK_SEED_STRIDE (rank 0 = the single-process
    stream); validation batches, the input-statistics calibration and the network init are rank 0's / the config seed (identical).
  * batch: cfg 'ddp_batch' = 'split' (default): per-rank batch = batch / W (batch must be divisible by W), so the global batch, the
    step count and the learning-rate schedule are those of the config; 'per_rank': every rank simulates the full config batch (global
    batch W x batch, same steps / lr schedule; more scenes per step). The validation batches keep the config batch (comparable numbers).
  * gradients: the detection network (train6, train) is wrapped in torch DistributedDataParallel (gradient all-reduce, mean over ranks)
    and its BatchNorm layers are SyncBatchNorm (batch statistics and running statistics over the global batch). The patch intensity
    network and the joint intensity solve are called through several of their methods (maps / gather / forward / bg_start), on a
    variable (possibly unequal) number of emitters per rank, so they are not wrapped; their gradients are summed over the ranks with
    allreduce_grads (one flat bucket) after backward, which is what DDP's reducer does. They contain no BatchNorm. The frozen detection
    network inside them stays an ordinary eval-mode copy on every rank.
  * loss normalisation: the detection loss is a mean over images, every rank has the same number of images, so the DDP mean of the
    rank gradients equals the full-batch gradient exactly. The patch / joint losses average over a variable number of matched emitters
    (and the slope term is a nonlinear function of sums over emitters): with a Reducer every such term is computed from GLOBAL sums
    (Reducer.sum / mean: the value is the all-reduced sum, the gradient flows through the local share only), so the loss value on every
    rank equals the single-process loss of the global batch and the sum over ranks of the local gradients is its gradient
    (allreduce_grads sums, it does not average). The per-pixel background term of the joint intensity solve (a mean over the fixed-size
    maps) is reduced the same way. A step is skipped (on all ranks) when the global matched count is < 2 (the single-process rule) or
    when some rank has no matched emitter.
  * validation, logging, TensorBoard, checkpoints, the process title: rank 0 only. Checkpoints hold the bare module state dict (no
    'module.' prefix): they load in the single-process trainers and the pipeline unchanged, and a DDP run resumes from them (any W).
"""
import datetime
import os

import torch
import torch.distributed as dist

RANK_SEED_STRIDE = 1000003      # rank r simulates with seed + r x RANK_SEED_STRIDE (prime; Sim6 step seeds use a stride of ~2.65e9)


class Context:
    """rank / world size / device of this process; on = launched by torchrun with WORLD_SIZE > 1."""
    def __init__(self):
        self.world = int(os.environ.get('WORLD_SIZE', '1'))
        self.on = self.world > 1
        self.rank = int(os.environ.get('RANK', '0')) if self.on else 0
        self.local_rank = int(os.environ.get('LOCAL_RANK', '0')) if self.on else 0
        self.main = self.rank == 0

    def init(self, backend=None):
        """init the process group (NCCL, or SIMCODE_DDP_BACKEND, e.g. gloo) and select cuda:LOCAL_RANK; no-op for a single process."""
        if not self.on:
            return self
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get('SIMCODE_DDP_DEVICE', self.local_rank)))
        backend = backend or os.environ.get('SIMCODE_DDP_BACKEND') or ('nccl' if torch.cuda.is_available() else 'gloo')
        if not dist.is_initialized():
            # long timeout: the other ranks wait in the next collective while rank 0 validates / writes TensorBoard
            dist.init_process_group(backend, timeout=datetime.timedelta(hours=2))
        return self

    def close(self):
        if self.on and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

    def seed(self, seed):
        """the rank's simulation seed (rank 0: the config seed)."""
        return seed + self.rank*RANK_SEED_STRIDE

    def batch(self, cfg):
        """the rank's training batch (cfg 'ddp_batch': 'split' = batch / W (default), 'per_rank' = batch)."""
        if not self.on:
            return cfg['batch']
        mode = cfg.get('ddp_batch', 'split')
        if mode == 'per_rank':
            return cfg['batch']
        if mode != 'split':
            raise ValueError(f"ddp_batch {mode!r}: 'split' or 'per_rank'")
        if cfg['batch'] % self.world:
            raise ValueError(f"ddp_batch 'split': batch {cfg['batch']} is not divisible by the world size {self.world}")
        return cfg['batch']//self.world

    def info(self, cfg):
        """the DDP block of config.resolved.json (None for a single process)."""
        if not self.on:
            return None
        return dict(world_size=self.world, ddp_batch=cfg.get('ddp_batch', 'split'), batch_per_rank=self.batch(cfg),
                    global_batch=self.batch(cfg)*self.world, rank_seed_stride=RANK_SEED_STRIDE, backend=dist.get_backend())

    def mean_scalar(self, x):
        """float mean of a python / tensor scalar over the ranks (all ranks must call it)."""
        if not self.on:
            return float(x)
        t = torch.tensor(float(x), dtype=torch.float64, device=_dev())
        dist.all_reduce(t)
        return float(t)/self.world

    def counts(self, n):
        """local count -> (global sum, min over ranks) (all ranks must call it)."""
        if not self.on:
            return n, n
        s = torch.tensor(float(n), dtype=torch.float64, device=_dev())
        m = s.clone()
        dist.all_reduce(s); dist.all_reduce(m, op=dist.ReduceOp.MIN)
        return int(s), int(m)


def _dev():
    """device of the small bookkeeping tensors (NCCL: the current GPU; gloo: CPU)."""
    return torch.device('cuda', torch.cuda.current_device()) if dist.get_backend() == 'nccl' else torch.device('cpu')


class Reducer:
    """global sums / means of loss terms over the ranks. sum(x): value = sum over all ranks' x (all elements), gradient = d(local
    sum) only; a loss built as F(global sums) therefore has the global value on every rank and its gradient is the sum over the ranks
    of the local gradients (exact for every F of sums of per-emitter / per-pixel quantities; summed by allreduce_grads). All ranks must
    make the same calls in the same order (the trainers make every branch depend on global counts only)."""
    def sum(self, x):
        s = x.sum()
        g = s.detach().clone()
        dist.all_reduce(g)
        return s + (g - s.detach())

    def count(self, n):
        t = torch.tensor(float(n), dtype=torch.float64, device=_dev())
        dist.all_reduce(t)
        return float(t)

    def mean(self, x):
        """global mean over all elements of x on all ranks (x may be empty on a rank)."""
        n = self.count(x.numel())
        return self.sum(x)/max(n, 1.)


def wrap_detection(net, ctx, find_unused=False):
    """the trained detection network under DDP: BatchNorm -> SyncBatchNorm, then DistributedDataParallel (bare module: wrapped.module).
    broadcast_buffers off: SyncBatchNorm keeps identical running statistics on all ranks (and rank 0 validates the bare module alone)."""
    net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)
    dev = next(net.parameters()).device
    ids = [dev.index] if dev.type == 'cuda' else None
    return net, torch.nn.parallel.DistributedDataParallel(net, device_ids=ids, broadcast_buffers=False,
                                                      find_unused_parameters=find_unused)


def broadcast_module(m, src=0):
    """parameters and buffers of m from rank src (after init / resume / input-statistics calibration)."""
    with torch.no_grad():
        for t in list(m.parameters()) + list(m.buffers()):
            dist.broadcast(t.data, src)


def allreduce_grads(params):
    """sum the gradients of params over the ranks (missing grads = 0), one flat buffer."""
    params = [p for p in params if p.requires_grad]
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    dist.all_reduce(flat)
    i = 0
    for p in params:
        n = p.numel(); p.grad.copy_(flat[i:i + n].view_as(p)); i += n
