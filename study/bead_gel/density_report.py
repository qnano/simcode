"""Render a short report from the density/diameter sweep and paired slide fits."""
import argparse
import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def read(path):
    return json.loads(path.read_text())


def assess(sample, count, diameter, seed, result):
    base = dict(
        sample=sample,
        count=count,
        diameter_nm=diameter,
        seed=seed,
        density=count / (64 * 0.10833) ** 2 / (10 if sample == "gel" else 1),
    )
    if "failure" in result:
        return dict(base, passed=False, failure=result["failure"])
    p = result["modulation"]["patterns"]
    errors = dict(
        pitch_pct=max(
            abs(v["lateral_pitch_nm"] / t - 1) * 100 for v, t in zip(p, [400, 450])
        ),
        angle_deg=max(
            abs(
                (
                    math.degrees(math.atan2(v["k_cycles_um"][1], v["k_cycles_um"][0]))
                    - t
                    + 180
                )
                % 360
                - 180
            )
            for v, t in zip(p, [13, 104])
        ),
        depth=max(abs(v["depth"] - t) for v, t in zip(p, [0.78, 0.86])),
        kz=max(abs(v["k_cycles_um"][2] - t) for v, t in zip(p, [0.7, -0.9]))
        if sample == "gel"
        else 0,
    )
    passed = all(
        errors[k] <= limit
        for k, limit in dict(pitch_pct=2, angle_deg=2, depth=0.05, kz=0.05).items()
    )
    return dict(
        base,
        passed=passed,
        errors=errors,
        depths=[v["depth"] for v in p],
        ratio=result["modulation"]["intensity_ratio"],
        modulation=result["modulation"],
        psf_error=result["psf_error"],
        xyz_recall=result["xyz_recall"],
    )


def build(raw, paired_path, out):
    paired = read(paired_path)
    rows = []
    for n, seed in [(160, 19), (160, 42), (1600, 19)]:
        rows.append(assess("slide", n, 100, seed, paired[f"{n}-{seed}"]["slide"]))
    for seed in [19, 42]:
        r = read(raw / "gel-joint" / f"joint-{seed}" / "result.json")
        rows.append(
            assess(
                "gel",
                1600,
                100,
                seed,
                dict(
                    modulation=r["modulation"],
                    psf_error=r["point_psf_relative_error"],
                    xyz_recall=r["geometry"]["recall"],
                ),
            )
        )
    for f in sorted((raw / "diameter").glob("*/result.json")):
        sample, n, d, seed = f.parent.name.split("-")
        rows.append(assess(sample, int(n), int(d), int(seed), read(f)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    story = []
    teal = "#126364"

    def para(s, size=10, color="#233744", leading=None):
        story.append(
            Paragraph(
                s,
                ParagraphStyle(
                    "body",
                    fontName="Helvetica",
                    fontSize=size,
                    leading=leading or size * 1.35,
                    textColor=HexColor(color),
                    spaceAfter=7,
                ),
            )
        )

    def title(s):
        para(s, 23, teal)

    def table(data, widths):
        t = Table(data, colWidths=[v * mm for v in widths], repeatRows=1, hAlign="LEFT")
        styles = [
            ("BACKGROUND", (0, 0), (-1, 0), HexColor("#214854")),
            ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [HexColor("#EDF4F3"), HexColor("#FAFBFB")],
            ),
        ]
        t.setStyle(TableStyle(styles))
        story.extend([t, Spacer(1, 8)])

    def draw_set(key, fixed, heading, units):
        title(heading)
        para(units, 10)
        for s, label in [("slide", "2D bead slide"), ("gel", "3D bead gel")]:
            selected = sorted(
                (
                    r
                    for r in rows
                    if r["sample"] == s
                    and r[fixed] == (100 if fixed == "diameter_nm" else 160)
                ),
                key=lambda r: (r[key], r["seed"]),
            )
            para(label, 15, teal)
            data = [
                [
                    "Beads" if key == "count" else "Size (nm)",
                    "Seed",
                    "Density",
                    "Depth A / B",
                    "Pitch err.",
                    "Angle err.",
                    "kz err.",
                    "Fit",
                ]
            ]
            for r in selected:
                if "failure" in r:
                    data.append(
                        [
                            r[key],
                            r["seed"],
                            f'{r["density"]:.2f}',
                            "fit failed",
                            "-",
                            "-",
                            "-",
                            "Fail",
                        ]
                    )
                    continue
                a, b = r["depths"]
                e = r["errors"]
                data.append(
                    [
                        r[key],
                        r["seed"],
                        f'{r["density"]:.2f}',
                        f"{a:.3f} / {b:.3f}",
                        f'{e["pitch_pct"]:.2f}%',
                        f'{e["angle_deg"]:.2f}°',
                        f'{e["kz"]:.3f}' if s == "gel" else "-",
                        "Pass" if r["passed"] else "Fail",
                    ]
                )
            table(data, [21, 13, 20, 35, 22, 24, 20, 18])
            values = sorted({r[key] for r in selected})
            groups = {v: [r for r in selected if r[key] == v] for v in values}
            passes = [v for v, rr in groups.items() if all(r["passed"] for r in rr)]
            if passes:
                best = max(passes)
                unit = "beads" if key == "count" else "nm"
                failed_above = [
                    v
                    for v in values
                    if v > best and not all(r["passed"] for r in groups[v])
                ]
                desc = f"Highest tested value passing for every available seed: {best:,} {unit}"
                if key == "count":
                    desc += (
                        f' ({groups[best][0]["density"]:.2f} beads/µm'
                        + ("³" if s == "gel" else "²")
                        + ")"
                    )
                desc += (
                    f". Next tested value with a failure: {min(failed_above):,} {unit}."
                    if failed_above
                    else ". The upper boundary remains open."
                )
                para(desc)
            else:
                para("Every tested value failed at least one tolerance.")

    draw_set(
        "count",
        "diameter_nm",
        "How dense can the sample be?",
        "Density sweep with 100 nm fluorescent beads. The density column is beads/µm² for slides and beads/µm³ for gels, calculated over the nominal camera area and 10 µm gel thickness.",
    )
    para("Definition of modulation recovery", 14, teal)
    para(
        "Both illumination axes must recover lateral pitch within 2%, wavevector direction within 2°, and modulation depth within 0.05 absolute. The gel must also recover each signed axial frequency within 0.05 cycles/µm. The tables show the larger error across the two axes. True depths are 0.78 and 0.86. These tolerances score pattern recovery independently of localization recall."
    )
    story.append(PageBreak())
    draw_set(
        "diameter_nm",
        "count",
        "How large can the beads be?",
        "Diameter sweep at 160 beads in the same field. Each size uses the same bead coordinates, pupil and underlying brightness distribution for a given geometry and seed. Only bead diameter and the resulting image formation and shot noise change.",
    )
    para("Why the pattern fades", 14, teal)
    para(
        "A uniformly fluorescent sphere averages the fringe over its volume. In this simulator the bead PSF is sphere-blurred and its total brightness modulation is attenuated by the sphere transfer function. The estimator receives the diameter and corrects for that attenuation. As the transfer approaches zero, the correction amplifies photometric error. The first zero occurs at a diameter of about 1.43 times the full fringe period. For a planar 200 nm fringe, that is 286 nm. This is a theoretical zero, and the diameter limits measured here use 400 and 450 nm lateral pitches."
    )
    para("Scope", 14, teal)
    para(
        "The tests hold total photons per bead fixed across diameters (4,500 to 7,500 before illumination scaling). They use separable excitation and detection, a spatially constant pattern and pupil, index-matched NA 1.2 optics, 700 nm emission, Poisson noise, stage drift and a 64 × 64 pixel field at 108.33 nm/pixel. A single 10 µm upward scan with repeated reference planes supplies 128 six-exposure bursts. Only the available seeds were tested. Interactions between diameter and density outside these two sweeps remain unmeasured."
    )
    story.append(PageBreak())
    title("What if a flat slide is fitted as a gel?")
    para(
        "Each pair uses exactly the same camera frames and initial blind pupil. The slide fit estimates a shared bead height and restricts candidate seeds to a slab around the plane. The gel fit lets each bead move in Z and admits off-plane candidates. Both jointly refine the seven pupil coefficients and overlapping bead scene."
    )
    data = [
        [
            "Beads / seed",
            "Fit",
            "XY recall",
            "XY precision",
            "PSF error",
            "Z spread",
            "Depth A / B",
        ]
    ]
    for key in ["160-19", "160-42", "1600-19"]:
        for s in ["slide", "gel"]:
            r = paired[key][s]
            a, b = [p["depth"] for p in r["modulation"]["patterns"]]
            data.append(
                [
                    key.replace("-", " / "),
                    s,
                    f'{100*r["xy_recall"]:.1f}%',
                    f'{100*r["xy_precision"]:.1f}%',
                    f'{100*r["psf_error"]:.1f}%',
                    f'{r["z_spread_nm"]:.0f} nm',
                    f"{a:.3f} / {b:.3f}",
                ]
            )
    table(data, [26, 15, 23, 27, 24, 26, 32])
    para(
        "On both sparse slides the gel fit recovered the two modulation depths to within 0.009. Freeing bead height increased the PSF error slightly. At 1,600 beads the gel fit recovered many more projected positions and gave depth estimates closer to truth. Its 1.01 µm spread in fitted heights is spurious. A single physical bead plane cannot determine the axial illumination frequency."
    )
    para("Reading the measurements", 14, teal)
    para(
        "XY recall and precision use one-to-one matches within 250 nm. At high projected density even a chance neighbor can fall inside this radius. Z spread is the standard deviation of heights among the XY matches. PSF error is the relative L2 image error against the true point-emitter PSF across 23 focal planes. On the dense slide, 3D recall within 250 nm is 13.8% with the slide fit and 17.8% with the gel fit."
    )

    def footer(c, doc):
        c.setFillColor(HexColor(teal))
        c.setFont("Helvetica", 9)
        c.drawString(
            18 * mm, 11 * mm, "SIMCODE  /  TorchPSF     •     Scanned bead calibration"
        )
        c.drawRightString(192 * mm, 11 * mm, str(doc.page))

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=18 * mm,
        bottomMargin=19 * mm,
        title="Modulation recovery on bead slides and gels",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["raw", "paired", "out"]:
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    build(a.raw, a.paired, a.out)
