"""Operations whose native CUDA versions are slow in PyTorch's deterministic mode."""
import torch
import torch.nn.functional as F


def upsample_bilinear2(x):
    """F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False).
    In deterministic mode PyTorch decomposes that into indexing, whose CUDA gradient made an emitter step three times as
    slow. There we use the same fixed weights (3/4, 1/4; edge pixels repeated) with slices and additions."""
    if not torch.are_deterministic_algorithms_enabled():
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
    last = x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous()
    out = x.float()
    for dim in (2, 3):
        n = out.shape[dim]
        before = torch.cat((out.narrow(dim, 0, 1), out.narrow(dim, 0, n - 1)), dim)
        after = torch.cat((out.narrow(dim, 1, n - 1), out.narrow(dim, n - 1, 1)), dim)
        out = torch.stack((.75 * out + .25 * before, .75 * out + .25 * after), dim + 1).flatten(dim, dim + 1)
    return out.to(x.dtype).contiguous(memory_format=torch.channels_last if last else torch.contiguous_format)


def _strict_cuda(x):
    return x.is_cuda and torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()


def cumsum(x, dim):
    """CUDA has no strict deterministic floating-point prefix sum on supported PyTorch versions."""
    return torch.cumsum(x.cpu(), dim).to(x.device) if x.is_floating_point() and _strict_cuda(x) else torch.cumsum(x, dim)


def multinomial(weights, n):
    """Sampling with replacement also uses a floating-point prefix sum on CUDA."""
    device_weights = weights.cpu() if _strict_cuda(weights) else weights
    return torch.multinomial(device_weights, n, replacement=True).to(weights.device)
