"""Rerun the blind gel fit with matched geometry-only and joint refinement controls."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import tifffile
from benchmark import load_scan, PIXEL, DIAMETER, MODES, simulated_pupil
from pattern import estimate


def run(source, out, repo, cycles, steps, mode):
    if source.resolve() == out.resolve():
        raise ValueError("Choose an output directory separate from the source movie")
    if cycles < 1 or steps < 1:
        raise ValueError("cycles and steps must be positive")
    gel = load_scan(repo)
    optics = load_scan(repo, "pupil")
    solver = load_scan(repo, "joint")
    pupil, _ = optics.fit_pupil(source, gel)
    with np.load(source / "fit_1pass_blind.npz") as initial:
        stage = initial["nominal_focus_um"]
        raw = tifffile.memmap(source / "movie.tif").reshape(-1, 6, gel.SIZE, gel.SIZE)[
            : len(stage)
        ]
        data, coeff, history = solver.refine(
            gel, raw, stage, initial, pupil, cycles, steps, mode == "joint"
        )
    pattern = estimate(data, PIXEL, DIAMETER, "gel")
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "fit_1pass.npz", **data)
    # Scoring only: all estimated outputs are fixed before these files are read.
    shutil.copyfile(source / "truth.npz", out / "truth.npz")
    gel.evaluate(out, 1)
    base = json.loads((source / "modulation.json").read_text())
    actual = simulated_pupil(base["seed"])
    report = dict(
        mode=mode,
        seed=base["seed"],
        pupil=coeff,
        history=history,
        modulation=pattern,
        geometry=json.loads((out / "metrics_1pass.json").read_text()),
        point_psf_relative_error=optics.psf_error(actual, coeff, gel),
        coeff_rmse_mlambda=1000
        * np.sqrt(np.mean([(actual[j] - coeff[j]) ** 2 for j in MODES])),
    )
    (out / "result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--torch-psf", type=Path, required=True)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--mode", choices=["joint", "geometry-only"], default="joint")
    a = p.parse_args()
    run(a.source, a.out, a.torch_psf, a.cycles, a.steps, a.mode)
