"""Score a browser gel-fit.json and modulation.json against the same Python case."""
import argparse
import json
from pathlib import Path

import numpy as np
from benchmark import PIXEL, load_scan, simulated_pupil
from slide_vs_gel import match


def score(browser, modulation, case, torch_psf, seed, reference=None):
    data = json.loads(browser.read_text())
    model = json.loads(modulation.read_text())
    python = json.loads((reference or case / "result.json").read_text())
    if "geometry" in python:
        python.update(
            xyz_recall=python["geometry"]["recall"],
            candidates=python["geometry"]["candidates"],
            psf_error=python["point_psf_relative_error"],
        )
    scan = load_scan(torch_psf)
    optics = load_scan(torch_psf, "pupil")
    with np.load(case / "truth.npz") as truth:
        xyz = np.asarray(data["xyz_px_px_um"]) * [PIXEL, PIXEL, 1]
        ref = truth["xyz"] * [PIXEL, PIXEL, 1]
        i, j = match(ref, xyz)
        drift = np.array(data["drift_um"])
        return dict(
            browser=dict(
                candidates=len(xyz),
                matched=len(i),
                recall=len(i) / len(ref),
                precision=len(j) / len(xyz),
                rms_xyz_nm=(
                    1000 * np.sqrt(np.mean((xyz[j] - ref[i]) ** 2, axis=0))
                ).tolist(),
                drift_rms_nm=(
                    1000
                    * np.sqrt(
                        np.mean((drift - truth["drift_um"][: len(drift)]) ** 2, axis=0)
                    )
                ).tolist(),
                psf_error=optics.psf_error(
                    simulated_pupil(seed),
                    dict(zip(data["noll"], data["pupil_waves"])),
                    scan,
                ),
                modulation=model,
            ),
            python=dict(
                recall=python["xyz_recall"],
                candidates=python["candidates"],
                matched=round(python["xyz_recall"] * len(ref)),
                precision=round(python["xyz_recall"] * len(ref)) / python["candidates"],
                psf_error=python["psf_error"],
                modulation=python["modulation"],
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["fit", "modulation", "case", "torch-psf", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    a.out.write_text(
        json.dumps(
            score(a.fit, a.modulation, a.case, a.torch_psf, a.seed, a.reference),
            indent=2,
        )
    )
