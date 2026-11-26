"""Compare production WebGPU and CUDA gel stages using identical seeded scan inputs."""
import argparse
import ctypes
import struct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from benchmark import PIXEL, carriers, load_scan, simulated_pupil
from pattern import estimate, sphere_transfer

OPTICS = dict(pixel_um=PIXEL, NA=1.2, n_imm=1.33, n_med=1.33, wavelength_um=0.7)
RADIUS, STEP, HALF = 64.5, 0.1, 129


def cuda_adapter_luid():
    """Chromium needs the Windows adapter ID of the selected CUDA device."""
    if sys.platform != "win32":
        return ""
    driver = ctypes.WinDLL("nvcuda.dll")
    device, node_mask = ctypes.c_int(), ctypes.c_uint()
    luid = ctypes.create_string_buffer(8)
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), torch.cuda.current_device())
            or driver.cuDeviceGetLuid(luid, ctypes.byref(node_mask), device)):
        raise RuntimeError("Cannot identify the Windows adapter selected by CUDA.")
    low, high = struct.unpack("<Ii", luid.raw)
    return f"{high},{low}"


def gpu(array):
    return torch.as_tensor(array, dtype=torch.float32, device="cuda")


def relative(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-20))


@torch.no_grad()
def point_bank(coeff, integration="midpoint"):
    from torch_psf import VectorialPSF

    side = 129
    model = VectorialPSF(
        side,
        **OPTICS,
        zernike_indices=tuple(coeff),
        npupil=96,
        oversample=2,
        device="cuda",
        pixel_integration=integration,
    ).set_zernike(coeff)
    zs = gpu(np.arange(-128, 128) * STEP) + 5
    bank = torch.zeros((259, 260, 260), device="cuda")
    for dy, dx in np.ndindex(2, 2):
        for first in range(0, len(zs), 8):
            z = zs[first : first + 8]
            pos = gpu([[-dx / 2, -dy / 2, 5]]).expand(len(z), -1)
            bank[
                1 + first : 1 + first + len(z), 1 + dy : 257 : 2, 1 + dx : 257 : 2
            ] = model(pos, z)[:, :128, :128]
    return bank.detach()


def sphere(point, analytic):
    if analytic:
        z, y, x = [
            torch.fft.fftfreq(n, step, device="cuda")
            for n, step in zip(point.shape, [STEP, PIXEL / 2, PIXEL / 2])
        ]
        q = (
            np.pi
            * 0.1
            * (z[:, None, None] ** 2 + y[None, :, None] ** 2 + x**2).sqrt()
        )
        scale = torch.where(
            q < 0.05,
            1 - q * q / 10,
            3 * (q.sin() - q * q.cos()) / q.clamp_min(1e-8) ** 3,
        )
        return torch.fft.ifftn(torch.fft.fftn(point) * scale).real.clamp_min(0)
    out = torch.zeros_like(point)
    for axis, spacing in enumerate([STEP, PIXEL / 2, PIXEL / 2]):
        for sign in (-1, 1):
            shift = sign * 0.05 * np.sqrt(0.6) / spacing
            k = int(np.floor(shift))
            values = (1 - shift + k) * point.roll(-k, axis) + (shift - k) * point.roll(
                -k - 1, axis
            )
            valid = torch.arange(point.shape[axis], device="cuda") + k
            shape = [1, 1, 1]
            shape[axis] = -1
            out += (
                values
                * ((valid >= 0) & (valid + 1 < point.shape[axis])).reshape(shape)
                / 6
            )
    padded = torch.zeros_like(out)
    padded[1:257, 1:257, 1:257] = out[1:257, 1:257, 1:257]
    return padded


def stamps(bank, xyz, focus, drift):
    """Independent trilinear lookup with the camera model's half-open support."""
    yy, xx = torch.meshgrid(gpu(np.arange(64)), gpu(np.arange(64)), indexing="ij")
    xx = 2 * (xx - xyz[:, 0, None, None] - drift[0] + RADIUS)
    yy = 2 * (yy - xyz[:, 1, None, None] - drift[1] + RADIUS)
    zz = ((focus + drift[2] - xyz[:, 2]) / STEP + HALF)[:, None, None].expand_as(xx)
    mask = (
        (xx >= 0)
        & (xx < 4 * RADIUS)
        & (yy >= 0)
        & (yy < 4 * RADIUS)
        & (zz >= 0)
        & (zz < 2 * HALF)
    )
    grid = torch.stack(
        [2 * x / (n - 1) - 1 for x, n in zip([xx, yy, zz], bank.shape[::-1])], -1
    )
    return (
        F.grid_sample(bank[None, None], grid[None], align_corners=True)[0, 0] * mask
    ).flatten(1)


def fit_intensities(k, mu, photons, frames, active):
    weights = 1 / mu.clamp_min(2)
    prior = 1 / (0.8 * photons[active]).clamp_min(100).square()
    design = k[active]
    gram = (design * weights) @ design.T
    gram.diagonal().add_(prior)
    rhs = ((frames - mu) * weights) @ design.T
    flux = photons.repeat(6, 1)
    flux[:, active] = (photons[active] + torch.linalg.solve(gram, rhs.T).T).clamp_min(0)
    return flux


def power_depth(frames, axis, k, transfer):
    img = torch.from_numpy(frames[:, 3 * axis : 3 * axis + 3].astype(np.float64)).cuda()
    w = torch.hann_window(64, periodic=False, dtype=img.dtype, device="cuda")
    win = w[:, None] * w
    spec = torch.fft.fft2(
        (img - (img * win).sum((-1, -2), keepdim=True) / win.sum()) * win
    )
    dc = spec.mean(1)
    ph = torch.exp(-2j * np.pi * torch.arange(3, device="cuda", dtype=img.dtype) / 3)
    harmonic = 2 * (spec * ph[None, :, None, None]).mean(1)
    noise = (img * win.square()).sum((1, 2, 3))[:, None, None] / 9
    f = torch.fft.fftfreq(64, device="cuda")
    y, x = torch.meshgrid(f, f, indexing="ij")
    fold = lambda x: x - x.round()
    bins = (x.hypot(y) > 4 / 64) & (x.hypot(y) < min(0.5, 0.9 * 2 * 1.2 * PIXEL / 0.7))
    for sign in [-1, 1]:
        bins &= (
            fold(x + sign * k[0] * PIXEL).hypot(fold(y + sign * k[1] * PIXEL)) > 4 / 64
        )
    return float(
        (
            (harmonic.abs().square() - 4 * noise)[:, bins].sum()
            / (dc.abs().square() - noise)[:, bins].sum()
        ).sqrt()
        / abs(transfer)
    )


def run(args, tmp):
    sys.path.insert(0, str(args.torch_psf))
    gel = load_scan(args.torch_psf)
    pupil = load_scan(args.torch_psf, "pupil")
    with np.load(args.fit) as fit:
        data = dict(fit)
    stage, xyz, drift = (data[k] for k in ["nominal_focus_um", "xyz", "drift_um"])
    schedule = np.loadtxt(args.case / "scan.csv", delimiter=",", skiprows=1)[::6][
        : len(stage)
    ]
    np.testing.assert_allclose(schedule[:, 1], stage, atol=1e-5)
    raw = tifffile.memmap(args.case / "movie.tif").reshape(-1, 6, 64, 64)[: len(stage)]
    ordinary = np.flatnonzero(schedule[:, 3] >= 0)
    pick = ordinary[[len(ordinary) // 4, len(ordinary) // 2, 3 * len(ordinary) // 4]]
    frames = np.array(raw[pick], np.float32)
    means = np.asarray(raw).mean(1, dtype=np.float32)
    photons = np.maximum(
        100, np.median(data["flux"].reshape(len(stage), 6, -1).mean(1), axis=0)
    )
    drift_px = drift[pick] / [PIXEL, PIXEL, 1.0]
    coeff = simulated_pupil(args.seed)
    k = carriers(True)
    transfer = sphere_transfer(k, 0.1)
    bg = np.full(len(pick), float(data["background_plane"][0]))
    with torch.no_grad():
        point = point_bank(coeff)
        bank = sphere(point, False)
    fixture = dict(
        stage=stage[pick].tolist(),
        fullStage=stage.tolist(),
        indices=schedule[:, 3].tolist(),
        beads=[
            dict(x=float(x), y=float(y), z=float(z), photons=float(p))
            for (x, y, z), p in zip(xyz, photons)
        ],
        driftPx=drift_px.tolist(),
        fullDrift=drift.tolist(),
        bg=bg.tolist(),
        optics=OPTICS,
        coeff=list(coeff.values()),
        k=k.tolist(),
        transfer=transfer.tolist(),
    )
    (tmp / "fixture.json").write_text(json.dumps(fixture))
    for name, v in dict(
        frames=frames,
        means=means,
        observed=means[pick],
        bank=bank.cpu(),
        trace=data["flux"],
    ).items():
        np.asarray(v, dtype="<f4").tofile(tmp / (name + ".bin"))
    subprocess.run(
        [
            "node",
            str(HERE / "browser.cjs"),
            str(args.torch_psf),
            str(tmp),
            str(args.case),
            cuda_adapter_luid(),
        ],
        check=True,
    )
    web = json.loads((tmp / "web-result.json").read_text())

    def output(name, shape=None):
        a = np.fromfile(tmp / ("web-" + name + ".bin"), "<f4")
        return a if shape is None else a.reshape(shape)

    tests = {}

    def check(name, value, limit):
        tests[name] = dict(error=float(value), limit=limit, passed=bool(value <= limit))

    check(
        "scan_schedule_indices",
        int(
            np.count_nonzero(np.asarray(web["schedule"]["scanIndex"]) != schedule[:, 3])
        ),
        0,
    )
    check(
        "scan_focus_coordinates_um",
        np.max(np.abs(np.asarray(web["schedule"]["stage"]) - stage)),
        1e-6,
    )
    check(
        "tiff_decoding_max_count_error",
        float(np.max(np.abs(output("raw", raw.shape) - raw))),
        0,
    )
    check(
        "burst_means_relative_l2", relative(output("means", means.shape), means), 1e-6
    )
    check(
        "point_psf_relative_l2",
        relative(output("point", point.shape), point.cpu()),
        1e-4,
    )
    check(
        "six_node_bead_psf_relative_l2",
        relative(output("sphere", bank.shape), bank.cpu()),
        1e-4,
    )
    packed = output("scene")
    n = len(pick) * 64**2
    images = packed[:n].reshape(len(pick), -1)
    grads = packed[n:].reshape(len(pick), len(xyz), 8)
    flux = output("flux", (len(pick), 6, len(xyz)))
    native = gel.optical_bank(0.1, coeff)
    native_flux, _ = gel.photometry(
        native, frames, stage[pick], xyz, photons, drift[pick], np.array([bg[0], 0, 0])
    )
    flux_ref = []
    native_images = []
    cropped_images = []
    mus = []
    jac = []
    full_flux = []
    active_masks = []
    initial = gpu(photons)
    # Evaluate finite differences within the sampled cells, avoiding knots.
    for it, t in enumerate(pick):
        pose = gpu(drift_px[it])
        loc = gpu(xyz).requires_grad_()
        p = initial.clone().requires_grad_()
        design = stamps(bank, loc, float(stage[t]), pose)
        mu = p @ design + bg[it]
        obs = gpu(means[t].ravel())
        g = list(
            torch.autograd.grad((mu - obs * mu.clamp_min(1).log()).sum(), (loc, p))
        )
        rhs = -torch.column_stack([g[0], g[1]])
        design, mu = design.detach(), mu.detach()
        # CUDA grid_sample backward supplies exact per-pixel trilinear derivatives
        # via evaluating adjacent coordinates inside the same cell.
        ders = []
        for axis, spacing in enumerate([0.5, 0.5, STEP]):
            q = loc.detach().clone()
            if axis < 2:
                frac = (-(q[:, axis] + pose[axis]) / spacing).remainder(1)
            else:
                frac = ((stage[t] + pose[2] - q[:, 2]) / spacing).remainder(1)
            # Moving the bead forward decreases the lookup coordinate.
            q[:, axis] += (frac - 0.25) * spacing
            lo = stamps(bank, q, float(stage[t]), pose)
            q[:, axis] -= 0.5 * spacing
            hi = stamps(bank, q, float(stage[t]), pose)
            ders.append((lo - hi) * initial[:, None] / (0.5 * spacing))
        fisher = torch.stack(
            [(v.square() / mu.clamp_min(2)).sum(1) for v in [*ders, design]], 1
        )
        jac.append(torch.cat([rhs, fisher], 1).cpu().numpy())
        mus.append(mu.cpu().numpy())
        near = (stage[t] + pose[2] - loc[:, 2]).abs().detach() < 2.5
        active_masks.append(
            (stage[t] + pose[2] - loc[:, 2]).abs().detach().cpu().numpy() <= 0.55
        )
        obs6 = gpu(frames[it].reshape(6, -1))
        flux_ref.append(fit_intensities(design, mu, initial, obs6, near).cpu().numpy())
        full_flux.append(
            fit_intensities(design, mu, initial, obs6, torch.ones_like(near))
            .cpu()
            .numpy()
        )
        native_design = gel.kernels(
            native, 0.1, loc.detach(), stage[t] + drift[t, 2], pose[:2]
        )
        native_images.append((initial @ native_design + bg[it]).cpu().numpy())
        y, x = torch.meshgrid(gpu(np.arange(64)), gpu(np.arange(64)), indexing="ij")
        xx = x - loc.detach()[:, 0, None, None] - pose[0]
        yy = y - loc.detach()[:, 1, None, None] - pose[1]
        zz = stage[t] + pose[2] - loc.detach()[:, 2, None, None]
        mask = (
            (xx >= -RADIUS)
            & (xx < RADIUS)
            & (yy >= -RADIUS)
            & (yy < RADIUS)
            & (zz >= -HALF * STEP)
            & (zz < HALF * STEP)
        )
        cropped_images.append(
            (initial @ (native_design * mask.flatten(1)) + bg[it]).cpu().numpy()
        )
    check("shared_bank_camera_relative_l2", relative(images, mus), 1e-5)
    jac = np.array(jac)
    for i, name in enumerate(["x", "y", "z", "photons"]):
        for off, label in [(0, "gradient"), (4, "fisher")]:
            # Trilinear derivatives jump at interpolation knots. CUDA's normalized
            # grid can round a near-integer to the other side of the knot.
            g = grads[:, :, off + i]
            ref = jac[:, :, off + i]
            if i < 3 and off == 0:
                coord = (
                    (xyz[:, i] + drift_px[:, i, None]) * 2
                    if i < 2
                    else (stage[pick, None] + drift_px[:, 2, None] - xyz[:, 2]) / STEP
                )
                interior = np.abs(coord - np.round(coord)) > 5e-5
                check(
                    label + "_" + name + "_interior",
                    relative(g[interior], ref[interior]),
                    2e-4,
                )
                check(label + "_" + name + "_including_knots", relative(g, ref), 0.003)
            else:
                check(label + "_" + name, relative(g, ref), 2e-4)

    def usable(a):
        return np.concatenate([a[i][:, m].ravel() for i, m in enumerate(active_masks)])

    columns = []
    with torch.no_grad():
        for mode in coeff:
            pert = dict(coeff)
            pert[mode] += 0.002
            dbank = (sphere(point_bank(pert), False) - bank) / 0.002
            cols = [
                (initial @ stamps(dbank, gpu(xyz), float(stage[t]), gpu(drift_px[i])))
                .cpu()
                .numpy()
                for i, t in enumerate(pick)
            ]
            columns.append(np.ravel(cols))
    cols = np.array(columns)
    web_cols = output("pupil-jacobian", cols.shape)
    for i, mode in enumerate(coeff):
        check(f"pupil_derivative_noll_{mode}", relative(web_cols[i], cols[i]), 0.001)

    def pupil_step(J, mu):
        J = J.astype(np.float64)
        W = J / np.maximum(mu.ravel(), 2)
        A = W @ J.T
        A += np.eye(len(A)) * 0.01 * np.diag(A).mean()
        return np.linalg.solve(A, W @ (means[pick].ravel() - mu.ravel()))

    check(
        "unclipped_damped_pupil_step_relative_l2",
        relative(pupil_step(web_cols, images), pupil_step(cols, np.array(mus))),
        0.002,
    )
    drift_seed = np.asarray(web["referenceDrift"]) * [PIXEL, PIXEL, 1]
    gt = np.load(args.case / "truth.npz")["drift_um"][: len(stage)]
    native_init, _ = pupil.fit_pupil(args.case, gel)
    seeds = gel.detect(means[ordinary])

    def seedset(rows):
        return {tuple(v) for v in np.rint(np.asarray(rows) * 10000).astype(int)}

    check(
        "dog_candidate_symmetric_difference",
        len(seedset(seeds) ^ seedset(web["detected"])),
        0,
    )
    py = estimate(data, PIXEL, 0.1, "gel")
    for a, (wp, pp) in enumerate(zip(web["pattern"]["patterns"], py["patterns"])):
        check(
            f"carrier_{a}_max_cycles_um",
            np.max(abs(np.array(wp["k_cycles_um"]) - pp["k_cycles_um"])),
            0.015,
        )
        check(
            f"phase_{a}_rad",
            abs(np.angle(np.exp(1j * (wp["phase_rad"] - pp["phase_rad"])))),
            0.15,
        )
        check(f"bead_depth_{a}", abs(wp["depth"] - pp["depth"]), 0.002)
        check(
            f"image_depth_{a}",
            abs(web["power"][a] - power_depth(frames, a, k[a], transfer[a])),
            1e-7,
        )
    check(
        "intensity_ratio",
        abs(web["pattern"]["intensity_ratio"] - py["intensity_ratio"]),
        1e-4,
    )
    check(
        "photometry_same_system_near_focus_relative_l2",
        relative(usable(flux), usable(full_flux)),
        0.001,
    )
    browser_mu=output("native-scene",images.shape)
    browser_flux=output("native-flux",flux.shape)
    check("native_camera_relative_l2",relative(browser_mu,native_images),.002)
    check("native_near_focus_photometry_relative_l2",relative(usable(browser_flux),usable(native_flux)),.012)
    # Compare the fractional boundary voxels to the unpadded Python grid_sample path.
    edge_xyz=gpu([[-.7,-.7,0],[63.8,63.8,0]])
    edge_z=[-13,-12.85,-12.8,0,12.7,12.75,12.85]
    physical=bank[1:257,1:257,1:257].contiguous()
    expected=np.stack([(gpu([1200,1900]) @ gel.kernels(physical,STEP,edge_xyz,z,gpu([0,0]))).cpu().numpy() for z in edge_z])
    edges=output("edge",expected.shape)
    for i,z in enumerate(edge_z):
        check(f"edge_image_at_{z}_um",relative(edges[i],expected[i]),.0001)
    # Render an actual Python training objective with its native FFT splat,
    # using the same fitted drift expressed in that objective's anchored basis.
    scene = gel.Scene(native, stage)
    basis = scene.basis.cpu().numpy()
    knots = gpu(np.linalg.lstsq(basis, drift, rcond=None)[0])
    with torch.no_grad():
        fft_images, fft_drift = scene.render(
            gpu(xyz), initial, knots, gpu([bg[0], 0, 0])
        )
        direct_at_fft_drift = []
        for t in pick:
            kernel = gel.kernels(
                native,
                0.1,
                gpu(xyz),
                stage[t] + fft_drift[t, 2],
                fft_drift[t, :2] / PIXEL,
            )
            direct_at_fft_drift.append((initial @ kernel + bg[0]).cpu().numpy())
    with open(args.case / "movie.tif", "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        seed=args.seed,
        movie_sha256=sha,
        bursts=pick.tolist(),
        candidate_count=len(xyz),
        cuda=torch.cuda.get_device_name(),
        webgpu=web["info"],
        tests=tests,
        algorithm_differences=dict(
            midpoint_vs_exact_pixel_integration_relative_l2=relative(
                point.cpu(), point_bank(coeff, "exact").cpu()
            ),
            six_nodes_vs_analytic_sphere_relative_l2=relative(
                bank.cpu(), sphere(point, True).cpu()
            ),
            native_fft_vs_native_direct_at_same_drift=relative(
                fft_images[pick].flatten(1).cpu(), direct_at_fft_drift
            ),
            native_crop_only_vs_full_relative_l2=relative(
                cropped_images, native_images
            ),
            native_crop_after_fitting_scalar_background_relative_l2=relative(
                np.array(cropped_images)
                + (np.array(native_images) - cropped_images).mean(
                    axis=1, keepdims=True
                ),
                native_images,
            ),
            shared_bank_vs_cropped_native_relative_l2=relative(images, cropped_images),
            production_direct_camera_render_relative_l2=relative(browser_mu, native_images),
            former_2_5um_window_vs_all_beads_photometry_relative_l2=relative(
                usable(flux_ref), usable(full_flux)
            ),
            production_photometry_near_focus_relative_l2=relative(
                usable(browser_flux), usable(native_flux)
            ),
            sideband_proposals_given_shared_geometry=web["sidebandCount"],
            prominent_seeds=web["prominent"],
            dog_seeds=len(seeds),
            initial_pupil_web_waves=web["initialPupil"],
            initial_pupil_python_waves=list(native_init.values()),
            initial_pupil_rms_difference_waves=float(
                np.mean(
                    (np.array(web["initialPupil"]) - list(native_init.values())) ** 2
                )
                ** 0.5
            ),
            web_reference_drift_rms_nm=(
                1000 * np.mean((drift_seed - gt) ** 2, axis=0) ** 0.5
            ).tolist(),
            python_zero_initial_drift_rms_nm=(
                1000 * np.mean(gt**2, axis=0) ** 0.5
            ).tolist(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["case", "fit", "torch-psf", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA hardware required")
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as directory:
        result = run(args, Path(directory))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    failed = [k for k, v in result["tests"].items() if not v["passed"]]
    print("Failed checks:", failed)
    raise SystemExit(bool(failed))
