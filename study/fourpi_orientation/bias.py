"""Noise-free isotropic fits with calibrated or fitted 4Pi phase, including axial profiles."""
import argparse
from itertools import product
import time

import numpy as np
import pandas as pd
import torch
from torch_psf import orientation as ori
from torch_psf.fit import lm_poisson
from crlb import OUT, load_model

PHOTONS, BG = 3000, 10
POSE = ["x_fit", "y_fit", "z_fit", "phase_fit", "N_fit", "bg_fit"]


def image(model, pose):
    """Normalized native-channel ROI for poses [x, y, z, Phi]."""
    signal = model(pose[:, :3].float(), phi_extra=pose[:, 3].float()).flatten(1).double()
    return signal / signal.sum(1, keepdim=True)


def predictions(model, p, fixed):
    """Central differences of the direct isotropic model in the active optical coordinates."""
    active = [i for i in range(4) if i not in fixed]
    step = p.new_tensor([.001, .001, .00008, .0015])
    delta = torch.diag(step)[active]
    shifts = torch.cat([torch.zeros_like(delta[:1]), delta, -delta])
    poses = p[:, None, :4] + shifts
    renders = image(model, poses.flatten(0, 1)).reshape(len(p), len(shifts), -1)
    shape = renders[:, 0]
    plus, minus = renders[:, 1:].chunk(2, dim=1)
    jac = p.new_zeros(len(p), 6, shape.shape[-1])
    jac[:, active] = p[:, 4, None, None]*(plus-minus)/(2*step[active, None])
    jac[:, 4] = shape
    jac[:, 5] = 1
    return p[:, 4:5]*shape + p[:, 5:6], jac


def clamp(p):
    p[:, :2].clamp_(-3, 3)
    p[:, 2].clamp_(-.6, .6)
    p[:, 4].clamp_(min=1)
    p[:, 5].clamp_(min=0)
    return p


def scan(model, data, phase, mode):
    """Seed each axial slice at its best sampled phase, or directly at the supplied phase."""
    phases = [phase] if mode == "known" else phase + np.arange(8)*np.pi/4
    zs = np.linspace(-.6, .6, 81)
    poses = data.new_tensor([[0, 0, z, ph] for z, ph in product(zs, phases)])
    means = PHOTONS*torch.cat([image(model, p) for p in poses.split(16)]) + BG
    losses = means.sum(1)[None] - data @ means.log().T
    losses, idx = losses.reshape(len(data), len(zs), len(phases)).min(-1)
    best = poses[torch.arange(len(zs), device=idx.device)*len(phases) + idx]
    seeds = torch.cat([best, torch.full_like(best[:, :, :1], PHOTONS),
                       torch.full_like(best[:, :, :1], BG)], -1)
    return seeds, losses


def optimize(model, data, seeds, fixed, args):
    """Fit all seeds, retaining the optimum reached by each start."""
    targets = data[:, None].expand(-1, seeds.shape[1], -1).flatten(0, 1)
    params, losses = [], []
    for p, d in zip(seeds.flatten(0, 1).split(args.batch), targets.split(args.batch)):
        fit, nll = lm_poisson(lambda q: predictions(model, q, fixed), d, p, clamp=clamp,
                              fixed=fixed, iters=args.iters)
        if fixed:
            torch.testing.assert_close(fit[:, list(fixed)], p[:, list(fixed)], rtol=0, atol=0)
        params.append(fit)
        losses.append(nll)
    saturated = (data-data*data.log()).sum(1, keepdim=True)
    deviance = 2*(torch.cat(losses).reshape(seeds.shape[:2])-saturated)
    return torch.cat(params).reshape_as(seeds), deviance


def fit_targets(model, data, cases, mode, args, known_fit):
    bank, losses = scan(model, data, args.phase, mode)
    ids = torch.arange(len(cases), device=model.dev)
    # Retain the best seed in every ~150 nm interval across the entire allowed range.
    seeds = [block[ids, loss.argmin(1)] for block, loss in
             zip(bank.tensor_split(8, dim=1), losses.tensor_split(8, dim=1))]
    at_truth = bank[:, 0].clone()
    at_truth[:, :3] = bank.new_tensor(cases[["x", "y", "z_um"]].values)
    at_truth[:, 3] = args.phase
    seeds.append(at_truth)
    if known_fit is not None:
        seeds.append(known_fit)
    seeds = torch.stack(seeds, 1)
    fixed = (3,) if mode == "known" else ()
    fit, dev = optimize(model, data, seeds, fixed, args)
    idx = dev.argmin(1)
    best = fit[ids, idx]
    results = cases.copy()
    results["phase_mode"] = mode
    results[POSE] = best.cpu().numpy()
    results["bias_nm"] = 1000*(results.z_fit-results.z_um)
    results["deviance"] = dev[ids, idx].cpu().numpy()
    residuals = []
    for p, d in zip(best.split(args.batch), data.split(args.batch)):
        mean, jac = predictions(model, p, fixed)
        jac = jac[:, [i for i in range(6) if i not in fixed]]
        score = (jac*((d/mean)-1)[:, None]).sum(-1)
        fisher = (jac/mean[:, None]) @ jac.mT
        residuals.append((score[:, None] @ torch.linalg.solve(fisher, score[:, :, None])).flatten().clamp_min(0).sqrt())
    results["score_norm"] = torch.cat(residuals).cpu().numpy()
    candidates = cases.loc[cases.index.repeat(seeds.shape[1])].reset_index(drop=True)
    candidates["phase_mode"] = mode
    candidates["z_seed"] = seeds[:, :, 2].flatten().cpu().numpy()
    candidates["phase_seed"] = seeds[:, :, 3].flatten().cpu().numpy()
    candidates[POSE] = fit.flatten(0, 1).cpu().numpy()
    candidates["deviance"] = dev.flatten().cpu().numpy()
    candidates["delta_deviance"] = (dev-dev.min(1, keepdim=True).values).flatten().cpu().numpy()
    control = results.loc[results.g == 0, "bias_nm"].abs().max()
    print(f"{mode}: {len(results)} fits, max isotropic control error {control:.5f} nm, "
          f"max score norm {results.score_norm.max():.4f}", flush=True)
    if control > .2:
        raise RuntimeError("isotropic control failed")
    return results, candidates, best


def axial_profiles(model, data, cases, mode, args):
    # Refit the nuisance parameters at every fixed z. A free phase must be
    # reoptimized on every slice or an artificial periodic profile results.
    seeds, _ = scan(model, data, args.phase, mode)
    fixed = (2, 3) if mode == "known" else (2,)
    fit, dev = optimize(model, data, seeds, fixed, args)
    frame = cases.loc[cases.index.repeat(seeds.shape[1])].reset_index(drop=True)
    frame["phase_mode"] = mode
    frame[POSE] = fit.flatten(0, 1).cpu().numpy()
    frame["deviance"] = dev.flatten().cpu().numpy()
    return frame


@torch.no_grad()
def run(args, diagnostic_tilts=False):
    model = load_model(args.device)
    xy = np.random.default_rng(417).uniform(-.5, .5, (3, 2))
    angles = [(t, 1) for t in range(0, 91, 15)] + [(0, 0)]
    if diagnostic_tilts:
        xy = xy[:1]
        angles = [(t, 1) for t in np.arange(0, 30.1, 2.5)] + [(0, 0)]
    cases = pd.DataFrame([(i, x, y, z, theta, g) for (i, (x,y)), z, (theta,g) in
                          product(enumerate(xy), [-.2, 0, .2], angles)],
                         columns=["offset", "x", "y", "z_um", "theta", "g"])
    cases["phase_true"] = args.phase
    pos = torch.tensor(cases[["x", "y", "z_um"]].values, device=model.dev, dtype=torch.float32)
    theta = pos.new_tensor(cases.theta.values)
    mu = ori.from_angles(theta, torch.full_like(theta, 45.))
    M = ori.dipole_M(mu, pos.new_tensor(cases.g.values))
    signal = torch.cat([model(p, dipM=m, phi_extra=args.phase).flatten(1).double()
                        for p, m in zip(pos.split(12), M.split(12))])
    data = PHOTONS*signal/signal.sum(1, keepdim=True) + BG
    if args.part in ("all", "fits") or diagnostic_tilts:
        winners, candidates, best = [], [], None
        for mode in ("known", "fitted"):
            rows, starts, best = fit_targets(model, data, cases, mode, args, best)
            winners.append(rows)
            candidates.append(starts)
        if (winners[1].deviance > winners[0].deviance + 1e-5).any():
            raise RuntimeError("free phase fit worse than nested known phase fit")
        stem = "bias_tilts" if diagnostic_tilts else "bias"
        pd.concat(winners).to_csv(OUT / f"{stem}.csv", index=False)
        pd.concat(candidates).to_csv(OUT / f"{stem}_starts.csv", index=False)
    if not diagnostic_tilts and args.part in ("all", "profiles"):
        select = (cases.offset == 0) & cases.theta.isin([0, 30]) & (cases.g == 1)
        targets = data[torch.as_tensor(select.values, device=model.dev)]
        profiles = [axial_profiles(model, targets, cases[select], mode, args) for mode in ("known", "fitted")]
        pd.concat(profiles).to_csv(OUT / "bias_profiles.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--phase", type=float, default=0., help="true phase field at the emitter (rad)")
    parser.add_argument("--part", choices=["all", "fits", "profiles", "tilts"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    if args.part != "tilts":
        run(args)
    if args.part in ("all", "tilts"):
        run(args, diagnostic_tilts=True)
    print(f"{time.perf_counter()-start:.2f} s")
