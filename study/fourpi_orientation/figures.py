"""Plot the subpixel-median Fisher sweep and the noise-free fit results."""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crlb import OUT

LABELS = {"single": "Single objective", "plain": "Plain 4Pi", "sim": "4Pi-SIMFLUX"}
COLORS = {"single": "#596779", "plain": "#19716c", "sim": "#ad4628"}


def orientation_plot(df, suffix, mode):
    selection = df[(df.bg == 10) & (df.theta > 0) & (df.theta < 90) & (df.phi < 180)]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6), sharex=True, layout="constrained")
    for row, order in enumerate((1., .5)):
        for cfg, label in LABELS.items():
            med = selection[(selection.config == cfg) & (selection.g == order)].groupby("photons").median(numeric_only=True)
            for ax, key in zip(axes[row], ("theta_deg", "phi_deg", "g_sd")):
                ax.loglog(med.index, med[key], "o-", color=COLORS[cfg], label=label, markersize=4)
        for col, title in enumerate(("Polar SD (deg)", "Azimuth SD (deg)", "Order parameter SD")):
            ax = axes[row, col]
            if col < 2:
                ax.axhline(5, color="#888888", ls=":", lw=1)
            if col == 0:
                ax.set_ylabel(f"g = {order:g}")
            if row == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Detected photons per window")
            ax.set_xticks([1000, 3000, 10000, 30000], ["1k", "3k", "10k", "30k"])
            ax.grid(axis="y", which="major", alpha=.18)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Orientation bounds with 4Pi phase {mode}, background 10 photons/pixel/frame")
    fig.savefig(OUT / f"orientation_{suffix}{'_fitted' if mode == 'fitted' else ''}.png", dpi=160)
    plt.close(fig)


def angle_plot(df, suffix, mode):
    selection = df[(df.bg == 10) & (df.photons == 3000) & (df.phi < 180) & (df.g == 1)]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.25), layout="constrained")
    for cfg, label in LABELS.items():
        med = selection[selection.config == cfg].groupby("theta").median(numeric_only=True)
        for ax, key in zip(axes, ("theta_deg", "phi_deg", "inplane_deg")):
            ax.plot(med.index, med[key].replace(np.inf, np.nan), "o-", color=COLORS[cfg], label=label)
    for ax, title in zip(axes, ("Meridional tangent", "Azimuth", "Azimuthal tangent")):
        ax.set(title=title, xlabel="True polar angle (deg)", ylabel="Bound (deg)", xticks=[0, 30, 60, 90])
        ax.grid(axis="y", alpha=.18)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Fixed dipoles with 4Pi phase {mode}, 3,000 photons and background 10")
    fig.savefig(OUT / f"angles_{suffix}{'_fitted' if mode == 'fitted' else ''}.png", dpi=160)
    plt.close(fig)


def bias_plot(df, tilts):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharex=True, sharey=True, layout="constrained")
    for row, mode in enumerate(("known", "fitted")):
        for ax, (z, group) in zip(axes[row], df[(df.phase_mode == mode) & (df.g == 1)].groupby("z_um")):
            scan = tilts[(tilts.phase_mode == mode) & (tilts.z_um == z) & (tilts.g == 1)]
            # Keep separate fringe branches visibly disconnected.
            for _, branch in scan.groupby((scan.z_fit.diff().abs() > .1285).cumsum()):
                ax.plot(branch.theta, 1000*branch.z_fit, color="#444444", marker=".", lw=.7, ms=3)
            for offset, replicate in group.groupby("offset"):
                ax.scatter(replicate.theta + (offset-1)*1.4, 1000*replicate.z_fit, s=18,
                           alpha=.8, color=list(COLORS.values())[offset])
            ax.axhline(1000*z, color="black", lw=1)
            for shift in (-257, 257):
                ax.axhline(1000*z + shift, color="gray", ls=":", lw=.9)
            ax.set(xticks=range(0, 91, 15), ylim=(-600, 600))
            if row == 0:
                ax.set_title(f"True z = {z*1000:+.0f} nm")
            else:
                ax.set_xlabel("Polar angle (deg)")
        axes[row, 0].set_ylabel(f"Phase {mode}\nFitted z (nm)")
    fig.suptitle("Isotropic fits at three subpixel positions per angle (dotted lines at one fringe)")
    fig.savefig(OUT / "bias.png", dpi=160)
    plt.close(fig)


def profile_plot(df):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), sharex=True, sharey=True, layout="constrained")
    for row, mode in enumerate(("known", "fitted")):
        for ax, (z, group) in zip(axes[row], df[df.phase_mode == mode].groupby("z_um")):
            for (angle, line), color in zip(group.groupby("theta"), ("#19716c", "#ad4628")):
                ax.plot(line.z_fit*1000, line.deviance-line.deviance.min(), color=color, label=f"{angle:g} deg")
            ax.axvline(z*1000, color="#777777", ls=":", lw=1)
            ax.set_yscale("symlog", linthresh=3)
            if row == 0:
                ax.set_title(f"True z = {z*1000:+.0f} nm")
            else:
                ax.set_xlabel("Trial z (nm)")
        axes[row, 0].set_ylabel(f"Phase {mode}\nExcess deviance")
    axes[0, -1].legend(frameon=False)
    fig.suptitle("Profiled isotropic fits at one subpixel position, relative to each grid minimum")
    fig.savefig(OUT / "bias_profiles.png", dpi=160)
    plt.close(fig)


def axial_plot(df, suffix):
    grid = df[(df.bg == 10) & (df.g == 1) & (df.theta > 0) & (df.theta < 90) & (df.phi < 180)]
    fig, ax = plt.subplots(figsize=(6.7, 4.2), layout="constrained")
    for mode in ("known", "fitted"):
        for cfg, label in LABELS.items():
            if cfg == "single" and mode == "fitted":
                continue
            group = grid[(grid.config == cfg) & grid.phase_mode.isin([mode, "none"])]
            med = group.groupby("photons").z_nm.median()
            line = "-" if mode == "known" else "--"
            ax.loglog(med.index, med, line, color=COLORS[cfg], marker="o", markersize=4,
                      label=label if cfg == "single" else f"{label}, phase {mode}")
    ax.set(xticks=[1000, 3000, 10000, 30000], xticklabels=["1k", "3k", "10k", "30k"],
           xlabel="Detected photons per window", ylabel="Axial SD (nm)", title="Axial precision with orientation free")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / f"axial_{suffix}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    suffix = "full" if args.full else "coarse"
    data = pd.read_csv(OUT / f"{suffix}.csv")
    for mode in ("known", "fitted"):
        subset = data[data.phase_mode.isin([mode, "none"])]
        orientation_plot(subset, suffix, mode)
        angle_plot(subset, suffix, mode)
    axial_plot(data, suffix)
    bias_plot(pd.read_csv(OUT / "bias.csv"), pd.read_csv(OUT / "bias_tilts.csv"))
    profile_plot(pd.read_csv(OUT / "bias_profiles.csv"))
    print(f"7 figures in {OUT}, {time.perf_counter()-start:.2f} s")
