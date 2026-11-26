"""Compare reconstructions on the same XY-matched true beads and in-focus exposures."""
import argparse
import json
from pathlib import Path
import numpy as np

from slide_vs_gel import match, PIXEL


def summarize(folder, source):
    rows = json.loads((folder / "comparison.json").read_text())
    with np.load(source / "truth.npz") as t, np.load(
        folder / "slide/joint.npz"
    ) as slide, np.load(folder / "gel/joint.npz") as gel:
        xy = t["xyz"][:, :2] * PIXEL
        maps = {}
        for name, data in [("slide", slide), ("gel", gel)]:
            i, j = match(xy, data["xyz"][:, :2] * PIXEL)
            maps[name] = dict(zip(i, j))
        shared = np.array(sorted(maps["slide"].keys() & maps["gel"].keys()), dtype=int)
        n = len(slide["drift_um"])
        trueflux = t["flux"][:n].reshape(6 * n, -1)[:, shared]
        near = (
            np.abs(
                slide["nominal_focus_um"][:, None]
                + t["drift_um"][:n, 2, None]
                - t["xyz"][shared, 2]
            )
            <= 0.55
        )
        for name, data in [("slide", slide), ("gel", gel)]:
            cols = [maps[name][b] for b in shared]
            delta = (data["flux"][:, cols] - trueflux) / trueflux.mean(0)
            valid = np.repeat(near, 6, axis=0)
            rows[name]["shared_matches"] = len(shared)
            rows[name]["shared_photon_rmse_pct"] = (
                100 * float(np.sqrt(np.mean(delta[valid] ** 2)))
                if valid.any()
                else None
            )
            mod = rows[name]["modulation"]
            if "patterns" in mod:
                rows[name]["depth_mae"] = float(
                    np.mean(
                        abs(
                            np.array([q["depth"] for q in mod["patterns"]])
                            - [0.78, 0.86]
                        )
                    )
                )
                rows[name]["pitch_mae_nm"] = float(
                    np.mean(
                        abs(
                            np.array([q["lateral_pitch_nm"] for q in mod["patterns"]])
                            - [400, 450]
                        )
                    )
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--seed19-slide", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = {}
    for case in ["160-19", "160-42", "1600-19"]:
        d = a.runs / case
        result[case] = summarize(d, a.seed19_slide if case == "160-19" else d)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False))
