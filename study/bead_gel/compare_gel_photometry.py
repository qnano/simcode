"""Run Python photometry on the same gel scan with two fitted geometries."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from benchmark import DIAMETER, PIXEL, load_scan
from pattern import estimate


def compare(case, browser_fit, python_fit, torch_psf):
    browser = json.loads(browser_fit.read_text())
    stage = np.array(browser["nominal_focus_um"])
    scan = load_scan(torch_psf)
    movie = tifffile.memmap(case / "movie.tif")
    raw = movie.reshape(-1, 6, *movie.shape[-2:])[:len(stage)]
    pupil = dict(zip(browser["noll"], browser["pupil_waves"]))
    bank = scan.optical_bank(0.1, pupil)
    results = {}
    with np.load(python_fit) as reference:
        np.testing.assert_allclose(stage, reference["nominal_focus_um"], atol=1e-5)
        for name, xyz, drift, flux in (
            ("browser", np.array(browser["xyz_px_px_um"]), np.array(browser["drift_um"]),
             np.array(browser["flux"])),
            ("python", reference["xyz"], reference["drift_um"], reference["flux"]),
        ):
            prior = np.median(flux.reshape(len(stage), 6, -1).mean(1), axis=0)
            intensities, usable = scan.photometry(
                bank, raw, stage, xyz, np.maximum(prior, 100), drift, reference["background_plane"]
            )
            fit = dict(xyz=xyz, drift_um=drift, flux=intensities.reshape(6 * len(stage), -1),
                       usable=np.repeat(usable, 6, axis=0))
            result = estimate(fit, PIXEL, DIAMETER, "gel")
            results[name] = [p["depth"] for p in result["patterns"]]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in ("case", "browser-fit", "python-fit", "torch-psf"):
        parser.add_argument("--" + parameter, type=Path, required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))

