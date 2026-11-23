"""Compare PSF, localization, photometry and illumination errors from matched runs."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(report, mode):
    r = report[mode]
    truth = report["truth"]
    k = np.array(truth["k_cycles_um"])
    fit = r["modulation"]
    khat = np.array([p["k_cycles_um"] for p in fit["patterns"]])
    pitches = 1000 / np.linalg.norm(k[:, :2], axis=1)
    depth = np.array([p["depth"] for p in fit["patterns"]])
    return dict(
        sample=report["sample"],
        beads=report["bead_count"],
        seed=report["seed"],
        pupil=mode,
        psf_error_pct=100 * r["point_psf_relative_error"],
        coeff_rmse_mlambda=r["coeff_rmse_mlambda"],
        recall_pct=100 * r["geometry"]["recall"],
        precision_pct=100 * r["geometry"]["precision"],
        photon_error_pct=(100 * r["geometry"]["usable_trace_relative_rms"] if r["geometry"]["usable_trace_relative_rms"] is not None else None),
        lateral_pitch_error_nm=max(
            abs(1000 / np.linalg.norm(khat[:, :2], axis=1) - pitches)
        ),
        axial_frequency_error_cycles_um=max(abs(khat[:, 2] - k[:, 2]))
        if report["sample"] == "gel"
        else None,
        depth_error=max(abs(depth - truth["depth"])),
        ratio_error=abs(fit["intensity_ratio"] - truth["intensity_ratio"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    data = [json.loads((d / "modulation.json").read_text()) for d in a.runs]
    rows = [summarize(r, mode) for r in data for mode in ["blind", "oracle"]]
    (a.out / "summary.json").write_text(json.dumps(rows, indent=2))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
    labels = [
        f"{r['sample'].capitalize()}\n{r['bead_count']:,} beads\nseed {r['seed']}"
        for r in data
    ]
    fields = [
        ("psf_error_pct", "Point PSF error (%)"),
        ("recall_pct", "Matched beads (%)"),
        ("photon_error_pct", "Near-focus photon error (%)"),
        ("lateral_pitch_error_nm", "Lateral pitch error (nm)"),
        ("depth_error", "Modulation depth error"),
        ("ratio_error", "Intensity ratio error"),
    ]
    for ax, (key, title) in zip(axes.flat, fields):
        for j, (mode, label, color) in enumerate(
            [
                ("blind", "Estimated pupil", "#1b7775"),
                ("oracle", "True pupil supplied", "#ce7b34"),
            ]
        ):
            v = [r[key] if r[key] is not None else np.nan for r in rows if r["pupil"] == mode]
            ax.bar(
                np.arange(len(v)) + (j - 0.5) * 0.36, v, 0.35, color=color, label=label
            )
        ax.set_title(title, fontsize=11)
        ax.set_xticks(np.arange(len(labels)), labels, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Effect of pupil calibration on SIMCODE bead scans", fontsize=15)
    fig.savefig(a.out / "pupil-modulation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
