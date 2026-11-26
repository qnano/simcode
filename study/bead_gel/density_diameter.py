"""Matched-geometry joint calibration for a small density and diameter sweep."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from benchmark import PIXEL, carriers, illumination, load_scan, simulated_pupil
from pattern import estimate
from slide_vs_gel import score


def run(root, out, sample, count, diameter_nm, seed=19):
    case = out / f"{sample}-{count}-{diameter_nm}-{seed}"
    case.mkdir(parents=True, exist_ok=True)
    result = case / "result.json"
    if result.exists():
        return
    scan = load_scan(root)
    diameter = diameter_nm / 1000
    scan.BEAD_DIAMETER = diameter
    optics = load_scan(root, "pupil")
    solver = load_scan(root, "joint")
    actual = simulated_pupil(seed)
    k = carriers(sample == "gel")
    try:
        scan.simulate(
            case,
            seed,
            count,
            True,
            illumination=illumination(k, diameter),
            sample=sample,
            pupil=actual,
        )
        pupil, _ = optics.fit_pupil(case, scan)
        scan.recover(case, 1, 400, sample=sample, pupil=pupil)
        with np.load(case / "fit_1pass.npz") as initial:
            stage = initial["nominal_focus_um"]
            raw = tifffile.memmap(case / "movie.tif").reshape(
                -1, 6, scan.SIZE, scan.SIZE
            )
            data, coeff, _ = solver.refine(
                scan, raw[: len(stage)], stage, initial, pupil, sample=sample
            )
        mod = estimate(data, PIXEL, diameter, sample)
        with np.load(case / "truth.npz") as truth:
            row = score(data, truth, mod)
        row["psf_error"] = optics.psf_error(actual, coeff, scan)
    except ValueError as error:
        row = {"failure": str(error)}
    result.write_text(json.dumps(row, indent=2))
    print(case, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--torch-psf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--cases", nargs="+", required=True, help="sample:count:diameter_nm[:seed]"
    )
    a = p.parse_args()
    for case in a.cases:
        sample, *numbers = case.split(":")
        run(a.torch_psf, a.out, sample, *map(int, numbers))
