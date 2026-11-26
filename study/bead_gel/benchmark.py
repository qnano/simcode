"""Benchmark spatial illumination recovery from a TorchPSF bead-gel scan."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from pattern import estimate, sphere_transfer
MODES = list(range(5,12))

def simulated_pupil(seed):
    rng = np.random.default_rng(seed + 6103)
    amplitude = rng.uniform(0.02, 0.065, 7)
    amplitude[1] = rng.uniform(0.075, 0.11)
    return dict(zip(MODES, amplitude * rng.choice([-1, 1], 7)))

PIXEL = 0.10833
DIAMETER = 0.1
PHASE = np.array([0.52, -0.73])
DEPTH = np.array([0.78, 0.86])
POWER = np.array([1.16, 1.0])


def carriers(axial):
    angles = np.deg2rad([13, 104])
    lateral = 1 / np.array([0.40, 0.45])
    return np.column_stack(
        (
            lateral * np.cos(angles),
            lateral * np.sin(angles),
            [0.7, -0.9] if axial else [0.0, 0.0],
        )
    )


def illumination(k, diameter=DIAMETER):
    def photons(xyz, motion, stage, brightness):
        # XY sample translation moves beads through the illumination field.
        # Z motion here is detection focus drift; moving focus does not move the gel through the fringes.
        pos = xyz * [PIXEL, PIXEL, 1.0]
        phase = 2 * np.pi * (pos @ k.T + motion[:, None, :2] @ k[:, :2].T) + PHASE
        steps = 2 * np.pi * np.arange(3) / 3
        contrast = DEPTH * sphere_transfer(k, diameter)
        return (
            (
                brightness[None, :, None, None]
                * POWER[None, None, :, None]
                * (
                    1
                    + contrast[None, None, :, None]
                    * np.cos(phase[:, :, :, None] + steps)
                )
            )
            .transpose(0, 2, 3, 1)
            .reshape(len(stage), 6, -1)
        )

    return photons


def load_scan(root, name="scan"):
    path = root / "study/bead_gel" / (name + ".py")
    spec = importlib.util.spec_from_file_location("torchpsf_gel_"+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--torch-psf", type=Path, required=True, help="TorchPSF source checkout"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample", choices=["slide", "gel"], required=True)
    p.add_argument("--pattern", choices=["planar", "tilted"], default="tilted")
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--count", type=int, default=160)
    p.add_argument("--passes", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument(
        "--reuse-movie",
        action="store_true",
        help="Use a movie from the same benchmark configuration",
    )
    p.add_argument(
        "--controls",
        nargs="+",
        choices=["blind", "oracle", "flat"],
        default=["blind", "oracle"],
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    k = carriers(a.pattern == "tilted")
    actual = simulated_pupil(a.seed)
    gel = load_scan(a.torch_psf)
    optics = load_scan(a.torch_psf, "pupil")
    if not a.reuse_movie:
        gel.simulate(
            a.out,
            a.seed,
            a.count,
            True,
            illumination=illumination(k),
            sample=a.sample,
            pupil=actual,
        )
    report = dict(
        sample=a.sample,
        seed=a.seed,
        pattern=a.pattern,
        passes=a.passes,
        bead_count=a.count,
        truth=dict(
            k_cycles_um=k.tolist(),
            phase_rad=PHASE.tolist(),
            depth=DEPTH.tolist(),
            intensity_ratio=POWER[0] / POWER[1],
            pupil_waves=actual,
        ),
    )
    for mode in a.controls:
        n = None
        if mode == "blind":
            pupil, n = optics.fit_pupil(a.out, gel)
        elif mode == "oracle":
            pupil = actual
        else:
            pupil = {j: 0.0 for j in MODES}
        gel.recover(a.out, a.passes, a.steps, sample=a.sample, pupil=pupil)
        fitfile = a.out / f"fit_{a.passes}pass.npz"
        with np.load(fitfile) as data:
            fitted = estimate(data, PIXEL, DIAMETER, a.sample)
        # Match positions and intensities to truth only after geometry and modulation fitting.
        gel.evaluate(a.out, a.passes)
        metricsfile = a.out / f"metrics_{a.passes}pass.json"
        report[mode] = dict(
            modulation=fitted,
            pupil_waves=pupil,
            patch_count=n,
            point_psf_relative_error=optics.psf_error(actual, pupil, gel),
            coeff_rmse_mlambda=1000
            * np.sqrt(np.mean([(pupil[j] - actual[j]) ** 2 for j in MODES])),
            geometry=json.loads(metricsfile.read_text()),
        )
        fitfile.replace(a.out / f"fit_{a.passes}pass_{mode}.npz")
        metricsfile.replace(a.out / f"metrics_{a.passes}pass_{mode}.json")
        (a.out / "modulation.json").write_text(json.dumps(report, indent=2))
    with np.load(a.out / "truth.npz") as truth:
        bursts = fitted["bursts"]
        z = (
            np.loadtxt(a.out / "scan.csv", delimiter=",", skiprows=1)[::6, 1][:bursts]
            + truth["drift_um"][:bursts, 2]
        )
        ideal = {
            "xyz": truth["xyz"],
            "flux": truth["flux"][:bursts].reshape(6 * bursts, -1),
            "drift_um": truth["drift_um"][:bursts],
            "usable": np.repeat(abs(z[:, None] - truth["xyz"][:, 2]) < 0.55, 6, axis=0),
        }
        report["ideal"] = estimate(ideal, PIXEL, DIAMETER, a.sample)
    (a.out / "modulation.json").write_text(json.dumps(report, indent=2))
    print(a.out / "modulation.json", flush=True)


if __name__ == "__main__":
    main()
