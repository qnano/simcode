"""Fit illumination from six-state bead photometry with slide or gel geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import fft, optimize


def sphere_transfer(k, diameter):
    q = np.pi * diameter * np.linalg.norm(k, axis=-1)
    return np.array(
        [1.0 if abs(x) < 1e-5 else 3 * (np.sin(x) - x * np.cos(x)) / x**3 for x in q]
    )


def carrier(pos, phasor, weights, dimensions):
    """Blind 2D or 3D periodogram on irregular bead coordinates, then continuous refinement."""
    pos = pos[:, :dimensions]
    origin = np.average(pos, axis=0, weights=weights)
    pos = pos - origin
    # Fixed sampling resolves lateral periods >= 0.18 um and axial periods >= 0.5 um.
    spacing = np.array([0.0625, 0.0625, 0.125])[:dimensions]
    gridpos = (pos - pos.min(0)) / spacing + 1
    cell = np.floor(gridpos).astype(int)
    shape = tuple(fft.next_fast_len(max(128, int(n) * 2 + 4)) for n in gridpos.max(0))
    volume = np.zeros(shape, np.complex64)
    for offset in np.ndindex(*(2,) * dimensions):
        index = cell + offset
        fraction = gridpos - cell
        weight = np.prod(np.where(np.array(offset), fraction, 1 - fraction), axis=1)
        np.add.at(volume, tuple(index.T), weights * phasor * weight)
    spectrum = abs(fft.fftn(volume))
    axes = [fft.fftfreq(n, step) for n, step in zip(shape, spacing)]
    lateral = np.hypot(axes[0][:, None], axes[1][None, :])
    valid = (lateral >= 0.2) & (lateral <= 1 / 0.18)
    if dimensions == 3:
        valid = valid[:, :, None] & (abs(axes[2]) <= 2.0)
    idx = np.unravel_index(np.argmax(np.where(valid, spectrum, -1)), shape)
    k = np.array([ax[i] for ax, i in zip(axes, idx)])

    def coherent(k):
        return (
            np.sum(weights * phasor * np.exp(-2j * np.pi * (pos @ k))) / weights.sum()
        )

    limits = 2 / (spacing * np.array(shape))
    sol = optimize.minimize(
        lambda x: -abs(coherent(x)),
        k,
        method="L-BFGS-B",
        bounds=list(zip(k - limits, k + limits)),
        options={"ftol": 1e-13},
    )
    k = sol.x
    c = coherent(k)
    phase = np.angle(c * np.exp(-2j * np.pi * np.dot(origin, k)))
    return np.pad(k, (0, 3 - dimensions)), float(phase), float(abs(c))


def estimate(data, pixel, diameter, sample="gel"):
    if sample not in ("slide", "gel"):
        raise ValueError("Select slide or gel")
    xyz = np.asarray(data["xyz"]) * [pixel, pixel, 1.0]
    drift = np.asarray(data["drift_um"])
    flux = np.asarray(data["flux"]).reshape(-1, 2, 3, len(xyz))
    usable = np.asarray(data["usable"]).reshape(flux.shape).all(axis=(1, 2))
    means = flux.mean(axis=2)
    harmonics = (
        flux * np.exp(-2j * np.pi * np.arange(3)[None, None, :, None] / 3)
    ).mean(axis=2) * 2
    positive = usable & (means.min(axis=1) > 0)
    xyz_burst = np.broadcast_to(xyz, (len(flux), len(xyz), 3)).copy()
    xyz_burst[:, :, :2] += drift[:, None, :2]
    result = []
    for axis in range(2):
        dc = means[:, axis]
        h = harmonics[:, axis]
        ids, beads = np.nonzero(positive & (abs(h) > 0.05 * dc))
        if len(np.unique(beads)) < 8:
            raise ValueError("Too few usable bead traces")
        loc = xyz_burst[ids, beads]
        if sample == "gel" and np.ptp(loc[:, 2]) < 0.1:
            raise ValueError("Insufficient axial coverage for a gel fit")
        amp = abs(h[ids, beads])
        # Equal aggregate influence per bead despite repeated visits to the reference slab.
        weights = 1 / np.bincount(beads)[beads]
        signal = h[ids, beads] / amp
        k, phase, coherence = carrier(loc, signal, weights, 3 if sample == "gel" else 2)
        transfer = sphere_transfer(k[None], diameter)[0]
        per_bead = [
            np.median((amp / dc[ids, beads])[beads == j]) for j in np.unique(beads)
        ]
        result.append(
            dict(
                k_cycles_um=k.tolist(),
                phase_rad=phase,
                coherence=coherence,
                lateral_pitch_nm=1000 / np.linalg.norm(k[:2]),
                depth=float(np.median(per_bead) / transfer),
                beads=len(per_bead),
            )
        )
    ratios = np.divide(
        means[:, 0], means[:, 1], out=np.zeros_like(means[:, 0]), where=positive
    )
    per_bead = [
        np.median(ratios[positive[:, j], j]) for j in np.flatnonzero(positive.any(0))
    ]
    return dict(
        sample=sample,
        patterns=result,
        intensity_ratio=float(np.median(per_bead)),
        bursts=len(flux),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--sample", choices=["slide", "gel"], required=True)
    parser.add_argument("--pixel-um", type=float, required=True)
    parser.add_argument("--diameter-um", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    with np.load(a.fit) as data:
        result = estimate(data, a.pixel_um, a.diameter_um, a.sample)
    a.output.write_text(json.dumps(result, indent=2))
