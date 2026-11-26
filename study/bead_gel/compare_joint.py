"""Tabulate the saved baseline, geometry-iteration-matched control, and joint gel fits."""
import argparse
import json
from pathlib import Path
import numpy as np


def score(run, truth):
    depths = np.array([axis["depth"] for axis in run["modulation"]["patterns"]])
    geometry = run["geometry"]
    return dict(
        psf_error_pct=100 * run["point_psf_relative_error"],
        pupil_rmse_mlambda=run["coeff_rmse_mlambda"],
        matched=geometry["matched"],
        candidates=geometry["candidates"],
        recall_pct=100 * geometry["recall"],
        precision_pct=100 * geometry["precision"],
        depths=depths.tolist(),
        depth_absolute_errors=abs(depths - truth).tolist(),
        photon_error_pct=100 * geometry["usable_trace_relative_rms"],
        drift_rmse_nm=geometry["drift_rms_xyz_nm"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movies", type=Path, required=True)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {}
    for seed in [19, 42]:
        original = json.loads(
            (args.movies / f"blind-gel-1600-{seed}" / "modulation.json").read_text()
        )
        target = np.asarray(original["truth"]["depth"])
        rows = {"baseline": score(original["blind"], target)}
        for mode in ["geometry-only", "joint"]:
            fit = json.loads((args.fits / f"{mode}-{seed}" / "result.json").read_text())
            rows[mode] = score(fit, target)
            if mode == "joint":
                rows[mode]["pupil_blocks"] = fit["history"]
        result[seed] = rows
    args.output.write_text(
        json.dumps(dict(true_depths=target.tolist(), seeds=result), indent=2)
    )
