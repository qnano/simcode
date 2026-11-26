"""Compare independently fitted photon traces on the same ground-truth bead IDs."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import PIXEL
from slide_vs_gel import match


def photons_metrics(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return {
        "relative_rms": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        "mean_ratio": float(a.mean() / b.mean()),
        "correlation": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
    }


def compare(case, joint, web, seed):
    name = f"gel-1600-100-{seed}"
    fit = json.loads((web / f"{name}-gel-fit.json").read_text())
    mod = json.loads((web / f"{name}-modulation.json").read_text())
    ref = json.loads((joint / "result.json").read_text())
    scale = np.array([PIXEL, PIXEL, 1])
    with np.load(case / "truth.npz") as truth, np.load(joint / "fit_1pass.npz") as py:
        stage = np.array(fit["nominal_focus_um"])
        np.testing.assert_allclose(stage, py["nominal_focus_um"], atol=1e-5)
        xyz = truth["xyz"]
        gt_web, idx_web = match(xyz * scale, np.asarray(fit["xyz_px_px_um"]) * scale)
        gt_py, idx_py = match(xyz * scale, py["xyz"] * scale)
        shared, w, p = np.intersect1d(gt_web, gt_py, return_indices=True)
        count = len(stage)

        def samples(flux, indices):
            columns = flux.reshape(count, 6, -1)[:, :, indices]
            return columns.transpose(0, 2, 1)[visible]

        visible = (
            np.abs(stage[:, None] + truth["drift_um"][:count, 2, None] - xyz[shared, 2])
            <= 0.55
        )
        web_flux = samples(np.asarray(fit["flux"]), idx_web[w])
        py_flux = samples(py["flux"], idx_py[p])
        true_flux = samples(truth["flux"][:count], shared)

        def geo(matches, candidates):
            return dict(
                matched=len(matches),
                candidates=candidates,
                recall=len(matches) / len(xyz),
                precision=len(matches) / candidates,
            )

        return dict(
            seed=seed,
            true_beads=len(xyz),
            common_beads=len(shared),
            near_focus_bead_bursts=int(visible.sum()),
            paired_exposures=web_flux.size,
            web=geo(gt_web, len(fit["xyz_px_px_um"])),
            python=geo(gt_py, len(py["xyz"])),
            web_vs_python=photons_metrics(web_flux, py_flux),
            web_vs_truth=photons_metrics(web_flux, true_flux),
            python_vs_truth=photons_metrics(py_flux, true_flux),
            web_bead_depths=[a["bead_depth"] for a in mod["patterns"]],
            web_image_depths=[a["image_power_depth"] for a in mod["patterns"]],
            python_bead_depths=[a["depth"] for a in ref["modulation"]["patterns"]],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["cases", "joints", "web", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[19, 42])
    args = parser.parse_args()
    result = [
        compare(
            args.cases / f"blind-gel-1600-{s}", args.joints / f"joint-{s}", args.web, s
        )
        for s in args.seeds
    ]
    args.out.write_text(json.dumps(result, indent=2) + "\n")
