"""Stage A. Calibrated PSFs, tangent-plane Fisher bounds and equal-photon sweeps."""
import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from simcode.simulate.fourpi_patches import DELTA_A, K_PAT
from torch_psf import orientation as ori
from torch_psf.fourpi import FourPiPSF
from torch_psf.psf import render_with_grad

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PHOTONS = (1000, 3000, 10000, 30000)
METRICS = ("x_nm", "y_nm", "z_nm", "theta_deg", "phi_deg", "inplane_deg", "g_sd",
           "fixed_x_nm", "fixed_y_nm", "fixed_z_nm")


@dataclass(frozen=True)
class Config:
    name: str
    optics: str = "coherent"
    sim: bool = False
    merged: bool = False
    selection: bool = False
    all_ports: bool = False

    @property
    def background_multiplier(self):
        return 4 if self.all_ports else (2 if self.merged else 1)


CONFIGS = (
    Config("single", "top"), Config("plain"), Config("sim", sim=True, selection=True),
    Config("plain_incoherent", "incoherent"), Config("plain_merged", merged=True),
    Config("shape", "incoherent", all_ports=True),
    Config("sim_incoherent", "incoherent", sim=True, selection=True),
    Config("sim_merged", sim=True, merged=True, selection=True),
    Config("sim_no_selection", sim=True),
)


def load_model(device, optics="coherent"):
    with (HERE / "data/NPC_f_dxy15.json").open() as f:
        model = FourPiPSF.from_state(json.load(f)["psf"], roisize=15, device=device)
    model.requires_grad_(False)
    if optics == "top":
        model.a_log.fill_(-torch.inf)
    if optics == "incoherent":
        model.gamma_logit.fill_(-torch.inf)
    return model


def optical_basis(model, xyz, phase):
    """Value and JVPs in x, y, z and global phase at both calibrated pattern offsets."""
    pos = torch.tensor(xyz, dtype=torch.float32, device=model.dev).repeat(2, 1)
    phi = pos.new_tensor(DELTA_A) + phase
    values = render_with_grad(model.dipole_basis, pos, True, phi=phi)
    # derivative, angle, dipole component, channel, pixels
    return torch.stack(values).transpose(2, 3).flatten(-2).double().cpu().numpy()


def orient_coeffs(grid, eps):
    """Moment and excitation coefficients, with derivatives along (e_theta, e_phi, g).
    generic: candidate for torch-psf
    """
    theta, phi, g = torch.tensor(grid, dtype=torch.float64).T
    theta, phi = theta.deg2rad(), phi.deg2rad()
    mu = torch.stack((theta.sin()*phi.cos(), theta.sin()*phi.sin(), theta.cos()), -1)
    mu = torch.where(mu.abs() < 1e-15, 0., mu)
    M = ori.dipole_M(mu, g)
    outer = mu[:, :, None] * mu[:, None, :]
    derivatives = []
    for e in ori.tangent_basis(mu):
        cross = e[:, :, None] * mu[:, None, :]
        derivatives.append(g[:, None, None] * (cross + cross.mT))
    matrices = torch.stack([M, *derivatives, outer - torch.eye(3, dtype=M.dtype)/3], 1)
    K = torch.stack([ori.excitation_tensor(e, eps, k) for e, k in
                     [([0, 1], [1, 0]), ([1, 0], [0, 1])]]).double()
    excitation = ori.excitation_factor(matrices[:, :, None], K)
    return ori.M_to_m6(matrices).numpy(), excitation.numpy()


def channel_basis(raw, cfg):
    basis = raw if cfg.sim else raw[:, :1]
    if cfg.all_ports:
        return basis.sum(axis=-2, keepdims=True)
    if cfg.optics == "top":
        # Coalesce the two identical phase outputs for each polarization.
        basis = basis[..., :2, :] + basis[..., 2:, :]
    if cfg.merged:
        # Adjacent Ex and Ey channels within each nominal output port.
        basis = basis[..., ::2, :] + basis[..., 1::2, :]
    return basis


def signal_jacobian(basis, coeff, excitation, xy, cfg):
    """Unit-sum expected window and its derivatives (x, y, z, Phi, a, b, g).
    The free scalar brightness absorbs orientation-dependent window throughput.
    """
    # Shape [emitter, derivative, angle, channel-pixel].
    images = np.einsum("nk,dakp->ndap", coeff[:, 0], basis.reshape(*basis.shape[:3], -1))
    orient = np.einsum("njk,akp->njap", coeff[:, 1:], basis[0].reshape(*basis.shape[1:3], -1))
    signal = images[:, 0]
    derivatives = np.concatenate((images[:, 1:], orient), axis=1)
    if cfg.sim:
        phase = np.asarray(K_PAT)[:, None]*np.asarray(xy)[:, None] - 2*np.pi*np.arange(3)/3
        modulation = (1 + .9*np.cos(phase))/6
        slope = -.9*np.asarray(K_PAT)[:, None]*np.sin(phase)/6
        ex = excitation[:, 0] if cfg.selection else np.ones_like(excitation[:, 0])
        weight = ex[:, :, None] * modulation
        deriv = derivatives[:, :, :, None] * weight[:, None, :, :, None]
        for a in range(2):
            deriv[:, a, a] += (ex[:, a, None]*slope[a])[:, :, None] * signal[:, a, None]
        if cfg.selection:
            deriv[:, 4:] += (excitation[:, 1:, :, None]*modulation)[..., None]*signal[:, None, :, None]
        derivatives = deriv
        signal = signal[:, :, None] * weight[..., None]
    signal = signal.reshape(len(coeff), -1)
    derivatives = derivatives.reshape(len(coeff), 7, -1)
    throughput = signal.sum(-1)
    scale = np.where(throughput > 0, throughput, 1.)
    signal = signal / scale[:, None]
    derivatives = (derivatives - signal[:, None]*derivatives.sum(-1, keepdims=True))/scale[:, None, None]
    return signal, derivatives, throughput


def poisson_fisher(mean, jacobian, variance=0.):
    """Sum independent pixel scores. Inputs [batch, pixel], [batch, parameter, pixel].
    Zero-variance pixels must be handled as boundary cases by the caller.
    generic: candidate for torch-psf
    """
    denom = mean + variance
    weights = np.divide(1., denom, out=np.zeros_like(mean), where=denom > 0)
    return (jacobian * weights[:, None]) @ jacobian.swapaxes(1, 2)


def marginal_sd(fisher):
    """Marginal standard deviations, with infinity for coordinates overlapping the null space.
    generic: candidate for torch-psf
    """
    scale = np.sqrt(fisher.diagonal(axis1=-2, axis2=-1).clip(0))
    scale = np.where(scale > 0, scale, 1.)
    eigen, vectors = np.linalg.eigh(fisher / scale[:, :, None] / scale[:, None, :])
    keep = eigen > 1e-10 * eigen[:, -1:]
    inverse = np.divide(1., eigen, out=np.zeros_like(eigen), where=keep)
    sd = np.sqrt(np.einsum("nij,nj->ni", vectors**2, inverse))/scale
    null = np.einsum("nij,nj->ni", vectors**2, ~keep) > 1e-9
    return np.where(null, np.inf, sd)


def bounds(signal, derivative, throughput, grid, photons, bg, rn, cfg, pixel_nm):
    # One bg per original readout, shared by all channels and times.
    mult = cfg.background_multiplier
    mean = photons*signal + mult*bg
    # Put Phi last so conditioning on the supplied field value removes one row
    # and column of the information matrix BEFORE any nuisance marginalization.
    jac = np.concatenate([derivative[:, :3]*photons, derivative[:, 4:]*photons,
                          signal[:, None], np.full_like(signal[:, None], mult),
                          derivative[:, 3:4]*photons], axis=1)
    fisher = poisson_fisher(mean, jac, mult*rn**2)
    distance = np.array([pixel_nm, pixel_nm, 1000.])
    sin_theta = np.sin(np.deg2rad(grid[:, 0]))
    dark = throughput == 0
    # At a partially dark exposure with bg=rn=0, even bg changes the support.
    boundary = (mean == 0).any(axis=1) & (rn == 0) & ~dark
    status = np.where(dark, "dark", np.where(boundary, "zero_mean_boundary", "ok"))
    variants = {"known": fisher[:, :-1, :-1], "fitted": fisher}
    if cfg.optics == "top":
        variants = {"none": fisher[:, :-1, :-1]}
    results = {}
    for mode, information in variants.items():
        sd = marginal_sd(information)
        fixed_indices = [0, 1, 2, *range(6, information.shape[-1])]
        fixed = marginal_sd(information[:, fixed_indices][:, :, fixed_indices])
        inplane = np.rad2deg(sd[:, 4])
        az = np.divide(inplane, sin_theta, out=np.full(len(sd), np.inf), where=sin_theta > 0)
        result = np.column_stack((sd[:, :3]*distance, np.rad2deg(sd[:, 3]), az, inplane,
                                  sd[:, 5], fixed[:, :3]*distance))
        result[dark | boundary] = np.nan
        results[mode] = result
    return results, status


def axes(full):
    if full:
        return np.linspace(-.3, .3, 13), np.linspace(0, 90, 13), np.linspace(0, 180, 13), 8
    return [-.3, 0., .3], [0, 15, 45, 75, 90], [0, 45, 90, 135, 180], 3


@torch.no_grad()
def sweep(args):
    zs, thetas, phis, repeats = axes(args.full)
    grid = np.array(list(product(thetas, phis, [0., .5, 1.])))
    coeff, ex = orient_coeffs(grid, args.eps)
    xy = np.random.default_rng(args.seed).uniform(-.5, .5, (repeats, 2))
    models = {key: load_model(args.device, key) for key in ("coherent", "top", "incoherent")}
    path = OUT / ("full.csv" if args.full else "coarse.csv")
    # Rows are medians over the SAME subpixel positions for each configuration.
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "phase_mode", "z_um", "theta", "phi", "g", "photons", "bg", "status", *METRICS])
        for z in zs:
            cache = [{key: optical_basis(model, [*p, z], args.phase) for key, model in models.items()} for p in xy]
            for cfg in CONFIGS:
                bases = [channel_basis(c[cfg.optics], cfg) for c in cache]
                for start in range(0, len(grid), 8):
                    sl = slice(start, start + 8)
                    signals = [signal_jacobian(b, coeff[sl], ex[sl], p, cfg) for b, p in zip(bases, xy)]
                    for n, bg in product(PHOTONS, (0, 10)):
                        runs = [bounds(*s, grid[sl], n, bg, args.read_noise, cfg, models["top"].pixel_um*1000)
                                for s in signals]
                        status = runs[0][1]
                        if any(np.any(r[1] != status) for r in runs):
                            raise RuntimeError("inconsistent support across offsets")
                        for mode in runs[0][0]:
                            median = np.median([r[0][mode] for r in runs], axis=0)
                            for point, state, values in zip(grid[sl], status, median):
                                writer.writerow([cfg.name, mode, z, *point, n, bg, state, *values])
            print(f"finished z={z:+.3f} um", flush=True)
    path.with_suffix(".tmp").replace(path)
    return path


def self_check():
    cfg = CONFIGS[2]
    model = load_model("cpu")
    xyz = [.12, -.24, .08]
    orientation = [47., 31., .65]
    phase = .34
    raw = optical_basis(model, xyz, phase)
    grid = np.array([orientation])
    coeff, ex = orient_coeffs(grid, .12)
    signal, derivative, _ = signal_jacobian(raw, coeff, ex, xyz[:2], cfg)

    def direct(step):
        # Independent forward path with per-emitter dipM and finite tangent displacements.
        pos = torch.tensor(xyz, dtype=torch.float32) + torch.tensor(step[:3], dtype=torch.float32)
        mu = ori.from_angles(*orientation[:2])
        a, b = ori.tangent_basis(mu)
        M = ori.dipole_M(mu + step[4]*a + step[5]*b, orientation[2] + step[6])
        stack = []
        for i, (e, k) in enumerate([([0, 1], [1, 0]), ([1, 0], [0, 1])]):
            image = model(pos[None], dipM=M, phi_extra=phase + step[3] + DELTA_A[i])[0]
            factor = ori.excitation_factor(M, ori.excitation_tensor(e, .12, k))
            for s in range(3):
                h = 1 + .9*torch.cos(K_PAT[i]*pos[i] - 2*np.pi*s/3)
                stack.append(image.double()*factor*h)
        flat = torch.stack(stack).flatten().detach().numpy()
        return flat/flat.sum()

    np.testing.assert_allclose(signal[0], direct(np.zeros(7)), atol=2e-8)
    scores = []
    for i, h in enumerate([.002, .002, .0001, .002, .002, .002, .002]):
        delta = h*np.eye(7)[i]
        jac = (direct(delta) - direct(-delta))/(2*h)
        scores.append(3000*jac)
        assert np.linalg.norm(jac-derivative[0, i])/np.linalg.norm(jac) < .003, i

    # Independent fixed-field Fisher from finite differences of the direct SIM
    # images at nonzero Phi. Recover the fitted case by adding its score back.
    variants, _ = bounds(signal, derivative, np.ones(1), grid, 3000, 10, 0, cfg, 128)
    scores.extend([signal[0], np.ones_like(signal[0])])
    for mode, indices in [("known", [0, 1, 2, 4, 5, 6, 7, 8]), ("fitted", list(range(9)))]:
        design = np.stack(scores)[indices] / np.sqrt(3000*signal[0] + 10)
        sd = np.sqrt(np.diag(np.linalg.inv(design @ design.T)))
        a, b, g = (sd[indices.index(k)] for k in (4, 5, 6))
        expected = [128*sd[0], 128*sd[1], 1000*sd[2], np.rad2deg(a),
                    np.rad2deg(b)/np.sin(np.deg2rad(orientation[0])), np.rad2deg(b), g]
        np.testing.assert_allclose(variants[mode][0, :7], expected, rtol=.004)
    assert variants["known"][0, 2] < variants["fitted"][0, 2]

    # Known answer for independent channel counts: Poisson thinning preserves N information.
    rate = np.array([[.2, .3, .5]])
    F = poisson_fisher(3000*rate, rate[:, None])
    np.testing.assert_allclose(marginal_sd(F), np.sqrt(3000))
    # Marginalizing brightness makes the orientation and position bounds invariant
    # to replacing the upstream intensity scale by detected window photons.
    arm = model.top
    upstream_basis = ori.basis_images(arm, torch.tensor([xyz]), grad=True)
    batch = torch.stack(upstream_basis).reshape(4, 1, 6, 1, -1).double().numpy()
    batch = np.concatenate([batch, np.zeros_like(batch[:1])])
    single = CONFIGS[0]
    signal, derivative, efficiency = signal_jacobian(batch, coeff, ex, xyz[:2], single)
    result, _ = bounds(signal, derivative, efficiency, grid, 3000, 10, 0, single, 128)
    direction = ori.from_angles(*orientation[:2]).tolist()
    params = torch.tensor([[*xyz, 3000/float(efficiency[0]), 10, *direction, orientation[2]]],
                          dtype=torch.float32)
    ref = ori.crlb_orientation(arm, params, basis=upstream_basis)
    columns = ("x", "y", "z", "theta", "phi", "inplane", "g")
    expected = np.array([ref[k].item() for k in columns])*[128, 128, 1000, 1, 1, 1, 1]
    np.testing.assert_allclose(result["none"][0, :7], expected, rtol=5e-4)
    # A duplicated score is confounded; an independent third parameter is estimable.
    np.testing.assert_allclose(marginal_sd(np.array([[[1., 1, 0], [1, 1, 0], [0, 0, 4]]])),
                               [[np.inf, np.inf, .5]])
    print("passed SIM image, 7 derivatives, known/fitted phase Fisher, upstream orientation CRLB, Poisson thinning and null-space checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--read-noise", type=float, default=0., help="rms electrons per native pixel")
    parser.add_argument("--eps", type=float, default=0., help="excitation p fraction")
    parser.add_argument("--phase", type=float, default=0., help="supplied true field value, radians (known and fitted comparisons)")
    parser.add_argument("--seed", type=int, default=417)
    args = parser.parse_args()
    if not 0 <= args.eps <= 1 or args.read_noise < 0:
        parser.error("eps must be in [0,1] and read noise nonnegative")
    torch.set_num_threads(2)
    start = time.perf_counter()
    with threadpool_limits(limits=1), torch.no_grad():
        if args.self_check:
            self_check()
        else:
            OUT.mkdir(exist_ok=True)
            path = sweep(args)
            path.with_suffix(".json").write_text(json.dumps(dict(vars(args), seconds=time.perf_counter()-start,
                                                               torch_version=torch.__version__), indent=2))
    print(f"{time.perf_counter()-start:.2f} s")
