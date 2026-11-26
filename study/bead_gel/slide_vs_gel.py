"""Paired constrained-slide and free-gel fits to the same simulated planar scan."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import tifffile
from scipy.optimize import linear_sum_assignment

from benchmark import (
    DIAMETER,
    PIXEL,
    carriers,
    illumination,
    load_scan,
    simulated_pupil,
)
from pattern import estimate


def match(a, b):
    dist = np.linalg.norm(a[:, None] - b[None, :], axis=-1)
    i, j = linear_sum_assignment(np.where(dist <= 0.25, dist, 1e4))
    good = dist[i, j] <= 0.25
    return i[good], j[good]


def score(data, truth, mod):
    xyz, est = truth["xyz"], data["xyz"]
    i, j = match(xyz[:, :2] * PIXEL, est[:, :2] * PIXEL)
    i3, _ = match(xyz * [PIXEL, PIXEL, 1], est * [PIXEL, PIXEL, 1])
    dz = (est[j, 2] - xyz[i, 2]) * 1000
    xy = np.linalg.norm((est[j, :2] - xyz[i, :2]) * PIXEL, axis=1)
    return dict(
        candidates=len(est),
        xy_recall=len(i) / len(xyz),
        xy_precision=len(i) / len(est),
        xyz_recall=len(i3) / len(xyz),
        xy_rmse_nm=float(1000 * np.sqrt(np.mean(xy**2))),
        z_bias_nm=float(np.median(dz)),
        z_spread_nm=float(np.std(dz)),
        modulation=mod,
    )


def run(a):
    g = load_scan(a.torch_psf)
    optics = load_scan(a.torch_psf, "pupil")
    solver = load_scan(a.torch_psf, "joint")
    a.out.mkdir(parents=True, exist_ok=True)
    source = a.source or a.out
    actual = simulated_pupil(a.seed)
    if a.source is None:
        g.simulate(
            source,
            a.seed,
            a.count,
            True,
            illumination=illumination(carriers(False)),
            sample="slide",
            pupil=actual,
        )
    pupil, _ = optics.fit_pupil(source, g)
    report = {}
    for sample in ["slide", "gel"]:
        # Use a separate output directory so the original scan and previous fits survive.
        d = a.out / sample
        d.mkdir(exist_ok=True)
        for name in ["movie.tif", "scan.csv"]:
            dest = d / name
            if not dest.exists():
                os.link(source / name, dest)
        g.recover(d, 1, 400, sample=sample, pupil=pupil)
        with np.load(d / "fit_1pass.npz") as initial:
            stage = initial["nominal_focus_um"]
            raw = tifffile.memmap(d / "movie.tif").reshape(-1, 6, g.SIZE, g.SIZE)[
                : len(stage)
            ]
            data, coeff, history = solver.refine(
                g, raw, stage, initial, pupil, sample=sample
            )
        np.savez_compressed(d / "joint.npz", **data)
        try:
            mod = estimate(data, PIXEL, DIAMETER, sample)
        except ValueError as e:
            mod = {"unavailable": str(e)}
        with np.load(source / "truth.npz") as truth:
            report[sample] = score(data, truth, mod)
        report[sample]["psf_error"] = optics.psf_error(actual, coeff, g)
        (a.out / "comparison.json").write_text(json.dumps(report, indent=2))
        print(sample, report[sample], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--torch-psf", type=Path, required=True)
    p.add_argument(
        "--source",
        type=Path,
        help="Existing slide scan generated with the specified seed and count",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--count", type=int, default=160)
    run(p.parse_args())
