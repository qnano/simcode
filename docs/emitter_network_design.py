"""Generate the A4 SIMCODE emitter design note for head-capacity at faba180.

Run this file with the smlm environment's Python. Pass --preview to render the
completed PDF to out/emitter_pdf/page-*.png with PyMuPDF.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.textpath import TextToPath


HERE = Path(__file__).resolve().parent
PDF = HERE / "emitter_network_design.pdf"
W, H = (mm / 25.4 * 72 for mm in (210, 297))
M = 42
WIDTH = W - 2 * M
INK, MUTED, TEAL = "#152f3a", "#485e68", "#006d6a"
PALE, LINE, PAPER = "#e7f4f1", "#c3d5d6", "#ffffff"
BLUE = "#eaf0f6"
SANS, SERIF = "DejaVu Sans", "DejaVu Serif"
MEASURE = TextToPath()
matplotlib.rcParams.update({"font.family": SANS, "mathtext.fontset": "dejavusans",
                            "pdf.fonttype": 42, "pdf.compression": 9})


@lru_cache(maxsize=4096)
def width(string, size, weight="normal"):
    font = FontProperties(family=SANS, size=size, weight=weight)
    return MEASURE.get_text_width_height_descent(string, font, ismath=False)[0]


class Page:
    """Draw in typographic points with the origin at the upper left."""

    def __init__(self, num, section, title, source):
        self.fig = plt.figure(figsize=(W / 72, H / 72), facecolor=PAPER)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()
        self.label(M, 30, "SIMCODE   /   EMITTER NETWORK", 8, TEAL, "bold")
        self.label(W - M, 30, section.upper(), 8, MUTED, ha="right")
        self.rule(48)
        self.label(M, 63, title, 25, family=SERIF)
        self.rule(791)
        self.label(M, 801, source, 7.2, MUTED)
        self.label(W - M, 801, f"{num} / 8", 8, TEAL, "bold", ha="right")

    def label(self, x, y, string, size=10.5, color=INK, weight="normal",
              *, ha="left", family=SANS):
        return self.ax.text(x, y, string, fontsize=size, color=color, weight=weight,
                            ha=ha, va="top", family=family, linespacing=1.25)

    def rect(self, x, y, w, h, fill, edge="none"):
        self.ax.add_patch(Rectangle((x, y), w, h, linewidth=.7,
                                    facecolor=fill, edgecolor=edge))

    def rule(self, y):
        self.ax.plot([M, W - M], [y, y], color=LINE, lw=.8)

    def para(self, y, string, *, x=M, w=WIDTH, size=11, color=INK, leading=None):
        step = leading or size * 1.48
        line = ""
        for word in string.split():
            candidate = (line + " " + word).strip()
            if line and width(candidate, size) > w:
                self.label(x, y, line, size, color)
                y += step
                line = word
            else:
                line = candidate
        self.label(x, y, line, size, color)
        return y + step

    def heading(self, y, string):
        self.label(M, y, string, 14, TEAL, "bold")
        return y + 23

    def eq(self, y, tex, size=16, height=47):
        self.rect(M, y, WIDTH, height, PALE)
        self.ax.text(M + 14, y + height / 2, "$" + tex + "$", fontsize=size,
                     va="center", color=INK)
        return y + height + 10

    def node(self, x, y, w, h, title, subtitle="", fill=PALE):
        self.rect(x, y, w, h, fill, LINE)
        self.label(x + w / 2, y + 9, title, 10.4, INK, "bold", ha="center")
        if subtitle:
            self.label(x + w / 2, y + 26, subtitle, 9.1, MUTED, ha="center")

    def arrow(self, x, y, x2, y2):
        self.ax.add_patch(FancyArrowPatch((x, y), (x2, y2), arrowstyle="-|>",
                                          mutation_scale=10, color=TEAL, lw=1.1))

    def table(self, y, headers, rows, widths, *, size=10.2, row_h=29):
        x = M
        self.rect(M, y, sum(widths), row_h, TEAL)
        for head, col in zip(headers, widths):
            self.label(x + 7, y + 7, head, size, PAPER, "bold")
            x += col
        y += row_h
        for i, row in enumerate(rows):
            self.rect(M, y, sum(widths), row_h, "#f2f6f6" if i % 2 == 0 else PAPER)
            x = M
            for value, col in zip(row, widths):
                if width(value, size) > col - 12:
                    raise ValueError(f"Table cell too wide: {value}")
                self.label(x + 7, y + 7, value, size)
                x += col
            y += row_h
        self.rule(y)
        return y


def pipeline():
    p = Page(1, "Inference", "The emitter in the SIMCODE pipeline",
             "head-capacity · faba180 · 22 Nov 2026     |     detector/{model,select} · processing/inference_fast · plain/run")
    y = p.para(109, "For each detector candidate, the emitter estimates a photon count in every frame, a position prior and their uncertainty. The structured-illumination pattern solve uses these measurements to refine the lateral position.", size=12.1)
    y += 13
    gap, cell = 19, (WIDTH - 38) / 3
    xs = [M + i * (cell + gap) for i in range(3)]
    for i, (h, sub) in enumerate([("Movie windows", "6 frames · stride 3"), ("Detector U-Net", "logit + offset per pixel"), ("Point NMS", "sub-pixel proposals")]):
        p.node(xs[i], y, cell, 50, h, sub)
    for i, (h, sub) in enumerate([("Emitter outputs", "photons, bg, prior, L, C"), ("Emitter network", "one head per candidate"), ("Neighbour maps", "stamp sum + probability")]):
        p.node(xs[i], y + 72, cell, 50, h, sub, BLUE)
    for i in range(2):
        p.arrow(xs[i] + cell, y + 25, xs[i+1], y + 25)
        p.arrow(xs[i+1], y + 97, xs[i] + cell, y + 97)
    p.arrow(xs[2] + cell/2, y + 50, xs[2] + cell/2, y + 72)
    p.arrow(xs[0] + cell/2, y + 122, xs[0] + cell/2, y + 144)
    p.rect(M, y + 144, WIDTH, 31, PALE, LINE)
    p.label(M + 11, y + 152, "SIM   →   estimate pattern from pass 1   →   pattern solve   →   localization tables", 10, TEAL, "bold")
    y = p.heading(y + 198, "From detector pixels to emitter patches")
    y = p.para(y, "The three-level U-Net (48 / 96 / 160 channels) fuses a shared 16-channel per-frame stem with the window mean. Each pixel proposes its centre plus a learned offset bounded by ±1.5 px per axis. A fourth output gives the detector log uncertainty.")
    y = p.para(y + 8, "Point NMS compares proposals above p = 0.2 within a 0.7 px radius, then keeps the top k per window. All surviving points contribute to the neighbour maps. QueuedFront sends candidates with p ≥ 0.3 to the emitter.", size=10.9)
    y = p.heading(y + 16, "Two SIM passes")
    y = p.para(y, "Pass 1 stores candidate measurements for pattern estimation and a subsequent intensity-domain solve. Pass 2 runs the detector and emitter again with the estimated illumination, then solves using the new measurements. The pipeline retains network and solved coordinates.")
    y = p.para(y + 7, "QueuedFront overlaps detector and emitter work on two GPU streams. The usual pipeline batches 64 windows for detection and 4,096 candidates for the emitter. Crop and time-ownership flags select output rows.")
    y = p.heading(y + 16, "Plain SMLM")
    p.para(y, "A three-frame window advances one frame at a time. Missing end neighbours repeat the edge frame. The centre-frame table uses the network position, covariance and centre-frame photons directly.")
    return p


def architecture():
    p = Page(2, "Production architecture", "Inside a 21 × 21 candidate patch",
             "emitter/model · EmitterNet.inputs, trunk, nbr_map, own_stamp     |     layers/blocks · pattern/illumination")
    y = p.para(108, "Production EmitterNet (“patch”) centres a zero-padded crop on the integer NMS pixel. The detector’s sub-pixel point sets the coordinate origin. Let Pₜ be frame t and b₀ₜ its perimeter median. The linear channels use the time-average of these medians.", size=11)
    y = p.table(y + 8, ("Input to the patch stem", "Channels", "Definition"), [
        ("Photon frames and mean", "T + 1", "N(Pₜ) and N(meanₜ Pₜ)"),
        ("Linear frames and mean", "T + 1", "Uₜ = (Pₜ − meanₜ b₀ₜ)/100 and meanₜ Uₜ"),
        ("Coordinates", "2", "Pixel displacement from detector point / 10"),
        ("Detector context", "2", "Other-candidate splat and full probability map"),
        ("Pass 2 illumination", "2T extra", "Relative-power cosine and sine maps per frame"),
    ], (151, 65, WIDTH - 216), size=9.35, row_h=23)
    y = p.para(y + 9, "N(u) = sign(u) log(1 + |u|/30). Each splat is p times a Gaussian (σ = 0.5 px) on 7 × 7 pixels. Subtract the candidate’s own in-bounds stamp from the cropped sum, clamp at zero, and keep the probability channel intact.", size=10.2)
    y = p.para(y + 5, "For estimated phase a = k·r − φ, depth m and relative power R, pass 2 adds R(1 + m cos a) − 1 and Rm sin a. A separate zero-initialized convolution adds these maps to the stem before GELU.", size=10.2)
    y = p.heading(y + 11, "Layer shapes for T = 6")
    p.node(M, y, WIDTH, 45, "18 × 21 × 21  →  3 × 3 conv + GELU  →  96 × 21 × 21", "Pass 2 adds a parallel 12 → 96 convolution (3 × 3, no bias).")
    p.arrow(W/2, y + 45, W/2, y + 57)
    p.node(M, y + 57, WIDTH, 45, "4 residual blocks  →  96 × 21 × 21", "GELU → 3 × 3 (d = 1, 2, 1, 2 by block) → GroupNorm(8) → GELU → 3 × 3 (d = 1) + skip")
    split = M + WIDTH * .48
    p.ax.plot([M + 115, W - M - 125], [y + 109] * 2, color=TEAL, lw=1)
    p.ax.plot([W/2]*2, [y + 102, y + 109], color=TEAL, lw=1)
    for mid in [M + 115, W - M - 125]:
        p.arrow(mid, y+109, mid, y+121)
    p.rect(M, y + 121, split - M - 5, 90, BLUE, LINE)
    p.label(M + 9, y + 130, "Spatial maps · wmap and dmap", 10.4, INK, "bold")
    p.label(M + 9, y + 149, "Each: 3 × 3 conv 96 → 32, GELU\nthen 1 × 1 conv to 1 or 6 channels.\nOutputs: 1 × 21 × 21 and 6 × 21 × 21.", 9.55)
    p.rect(split + 5, y + 121, W - M - split - 5, 90, BLUE, LINE)
    p.label(split + 14, y + 130, "Down path and scalar head", 10.4, INK, "bold")
    p.label(split + 14, y + 149, "Two 3 × 3 stride-2 convs + GELU, 96 ch:\n21 → 11 → 6. Average-pool to 4 × 4.\n1,536 features + 14 scalars → 256 → 256\n(both GELU) → 53 linear outputs.", 9.5)
    y = p.para(y + 219, "The 14 scalars are N(b₀ₜ), the two detector offsets and six zeros. The CNN and MLP use bf16 autocast by default. The final three projections and photon readout use fp32.", size=10)
    y = p.heading(y + 7, "Receptive field and cost")
    p.para(y, "Counting convolutions alone gives a 23 × 23 trunk field and 25 × 25 for a map pixel. The real photon input stops at 21 × 21. GroupNorm mixes spatial statistics over the patch, and detector maps can carry wider context. Pass 1 costs 337.47 M convolution and linear MACs per candidate.", size=10.45)
    return p


def photons():
    p = Page(3, "Photon readout", "How a patch becomes a photon count",
             "emitter/model · PSFCol, EmitterNet.readout, _emitter_outputs     |     plain/train · Template")
    y = p.para(110, "A DECODE-style photon head predicts intensity directly. SIMCODE integrates the measured pixels separately in each frame so the pattern solve can use their modulation. The CNN supplies the weights, background and a correction.", size=12)
    y = p.heading(y + 16, "A reference PSF at the detector point")
    y = p.para(y, "PSFCol renders the calibrated, angle-averaged PSF g at the detector’s sub-pixel offset and a fixed SIM height of 0.05 µm, preserving its amplitude on the patch. Plain training uses the midpoint of its training z range. If no template is passed, the readout uses a Gaussian with σ = 1.3 px scaled to sum to 0.7.")
    y = p.heading(y + 16, "One shared map and a signed residual per frame")
    y = p.para(y, "Let ⟨·,·⟩ sum products over the patch. Starting from a PSF-shaped map, wmap predicts m, a spatial log-gain shared by all frames.")
    y = p.eq(y + 5, r"w_0=\frac{g}{\langle g,g\rangle},\qquad u=w_0\,e^{\mathrm{clip}(m,-5,5)},\qquad w=\frac{u}{\langle u,g\rangle}", 15, 53)
    y = p.para(y, "dmap predicts dₜ for each frame. Removing its component along g lets a residual downweight neighbouring signal while preserving unit template response.")
    y = p.eq(y + 5, r"v_t=d_t\,\max(w_0),\qquad w_t=w+v_t-\frac{\langle v_t,g\rangle}{\langle g,g\rangle}g,\qquad \langle w_t,g\rangle=1", 14, 53)
    y = p.heading(y + 3, "Background subtraction and intensity correction")
    y = p.para(y, "The scalar head q first corrects the per-frame border median in photon units per pixel. For a background-subtracted image equal to A·g, the weighted sum returns A.")
    y = p.eq(y + 3, r"B_t=b_{0t}+q_{B,t}\sqrt{|b_{0t}|+1},\qquad I_{\mathrm{lin},t}=\langle w_t,P_t-B_t\rangle", 14.7, 42)
    y = p.eq(y - 5, r"I_t=I_{\mathrm{lin},t}+c\,q_{\Delta I,t},\qquad c=\max\!\left(3,\sqrt{\overline{[I_{\mathrm{lin}}]_+}+9\,\overline{[B]_+}}\right)", 15, 45)
    p.para(y, "Bars denote frame means and [·]₊ clips at zero. The same scale c sets the covariance units. The two final map convolutions and q projection start at zero, so the initial weights are w₀, the background is the border median, and I = Ilin.")
    return p


def uncertainty():
    p = Page(4, "Probabilistic readout", "What the uncertainties describe",
             "emitter/model · _emitter_outputs, prior_cov, nll_joint, nll_z     |     solve/z_conditioning · pass2_columns")
    y = p.para(110, "Lateral position error links the axial estimate and the frame intensities. Each has a learned conditional mean and uncertainty.", size=12)
    y = p.heading(y + 15, "Lateral prior")
    y = p.eq(y, r"\hat{r}=r_{\mathrm{det}}+0.5\,\tanh(q_{xy}),\qquad \log s_i=-4.5+5\,\mathrm{sigmoid}(q_{s_i})", 14)
    y = p.para(y, "The correction is bounded by half a pixel per axis. With S = diag(sₓ, sᵧ), the lateral covariance is S². At the true position r*, the standardized error is u = S⁻¹(r* − r̂).")
    y = p.heading(y + 15, "Axial prior conditional on lateral position")
    y = p.eq(y, r"z\,|\,r\ \sim\ \mathcal{N}\!\left(\hat{z}+b^\mathsf{T}(r-\hat{r}),\,s_{z|xy}^2\right)", 16)
    y = p.para(y, "ẑ is in lateral pixels relative to focus. Slopes b are clipped to [−5, 5]. The conditional log-SD is −4 + 5.5 sigmoid(q). Lateral uncertainty adds bₓ²sₓ² + bᵧ²sᵧ² to the marginal axial variance.")
    y = p.para(y + 5, "Pass 2 takes the axial prior of a pass-1 partner in the same window (within 1 px), conditioned on the solved x,y with its calibrated uncertainty. Unmatched rows have missing z.", size=10.7)
    y = p.heading(y + 14, "Correlated errors across frames and with position")
    y = p.para(y, "L has diagonal entries 1.5c exp(clip(q, −4, 4)) and strict lower entries c q. The T × 2 block C also has entries c q. Each q is a separate head output.")
    y = p.eq(y + 4, r"I_{\mathrm{true}}\mid u\ \sim\ \mathcal{N}(\hat{I}+C u,\,L L^\mathsf{T})", 16, 44)
    # Draw the block matrix explicitly so its two rows remain aligned in the PDF.
    p.rect(M, y - 6, WIDTH, 44, PALE)
    p.label(M + 14, y + 4, r"$L_J=$", 15)
    for x, sign in [(M + 57, 1), (M + 116, -1)]:
        p.ax.plot([x + 4 * sign, x, x, x + 4 * sign],
                  [y - 1, y - 1, y + 32, y + 32], color=INK, lw=1)
    for x, top, bottom in [(M + 72, "S", "C"), (M + 100, "0", "L")]:
        p.label(x, y, f"${top}$", 12.5, ha="center")
        p.label(x, y + 15, f"${bottom}$", 12.5, ha="center")
    p.label(M + 136, y + 5, r"$\Sigma_J=L_J L_J^\mathsf{T},\qquad \Sigma_{II}=C C^\mathsf{T}+L L^\mathsf{T}$", 14)
    y = p.para(y + 45, "In the ordering (x, y, I₁, …, Iₜ), the photon–position cross covariance is CS. The lateral contribution to marginal photon covariance is CCᵀ. Legacy heads load with C = 0 if those rows are absent.", size=10.7)
    y = p.heading(y + 14, "Scalar output layout")
    p.para(y, "For six frames the 53 rows encode 6 intensity corrections, 21 entries of L, 2 offsets, 2 lateral log-SD parameters, 6 backgrounds, 4 axial parameters and 12 entries of C. The three-frame plain head uses 26 rows, with a 3 × 3 L and a 3 × 2 C.", size=10.7)
    return p


def training():
    p = Page(5, "Simulation and supervision", "What the emitter learns from",
             "emitter/train · DEFAULTS, train_pass1, train_pass2     |     simulate/targets · models/m1809/model.json · models/README")
    y = p.para(110, "A frozen detector runs on freshly simulated movies. The emitter therefore learns to refine the same kind of noisy, displaced proposals it will receive on real data.", size=12)
    y = p.heading(y + 14, "Draw windows, detect candidates, assign truth")
    y = p.para(y, "Pass 1 draws calibrated PSF and camera data with blinking, close pairs and a bright photon tail. Default ON density spans 0.0005–0.04 per pixel², mean on-time 15–80 frames and the per-window median-photon setting 40–2,500. The pair fraction is 0.25.")
    y = p.para(y + 6, "Pass 2 renders with the true pattern and supplies a perturbed estimate to the networks. Half the fields use the SIMCODE pattern and half use generic patterns. A compatible pass-1 emitter can warm-start the model with zero illumination weights.")
    y = p.para(y + 6, "Neighbour maps include proposals above p = 0.2. For supervision, keep p ≥ 0.5 and use a one-to-one minimum-cost assignment per window, gated at lateral distance < 1 px. Eligible truth has positive on-time and ≥ 50 photons across the window.")
    y = p.para(y + 6, "Each match supplies true x,y, axial position relative to focus, the emitter’s own photons in every frame, and per-frame background at the rounded true pixel. Plain SMLM matches centre-frame truth and still trains all three intensity outputs.")
    y = p.heading(y + 14, "Field size and context halo")
    y = p.para(y, "The default batch holds 16 windows with a 64 × 64 supervised core and halo h = 0. With a halo the simulator renders (64 + 2h)² at the same density. The detector and shared trunks see the whole field. Only matched detector points in the core enter the loss. Halo emitters count as neighbours, and the candidate budget scales with field area.")
    y = p.heading(y + 14, "Training schedules")
    y = p.table(y, ("Emitter schedule", "Steps", "Peak learning rate"), [
        ("Trainer default · pass 1", "100,000", "5 × 10⁻⁴"),
        ("Trainer default · pass 2", "40,000", "1.5 × 10⁻⁴"),
        ("Shipped m1809 · pass 1¹", "18,000 + 12,000", "1.5 × 10⁻⁴ → 1 × 10⁻⁴"),
        ("Shipped m1809 · pass 2¹", "24k + 50k + 50k + 20k", "1.5 × 10⁻⁴ → 1 × 10⁻⁴ thereafter"),
    ], (154, 146, WIDTH - 300), size=9.6, row_h=24)
    y = p.para(y + 8, "¹ m1809 starts from a pretrained patch emitter. The final 12k and 20k stages fine-tune the joint covariance. The shipped v4 PSF training heights span 0–0.4 µm.", size=9.7)
    p.para(y + 5, "AdamW (weight decay 10⁻⁴) with OneCycleLR is the default. Gradients are clipped to norm 1. The default warm-up fractions are 0.05 and 0.10 for passes 1 and 2.", size=9.7)
    return p


def objective():
    p = Page(6, "Objective and validation", "The loss and the held-out checks",
             "emitter/model · nll_full, nll_joint, nll_z     |     emitter/train · loss_terms, eval_pattern_hold     |     emitter/heldout · plain/train")
    y = p.para(109, "Three Gaussian terms train the estimated means and uncertainties together. The remaining terms constrain background and preserve frame-to-frame modulation, which the pattern solve uses.", size=12)
    y = p.eq(y + 9, r"\mathcal{L}=\ell_{I|xy}/6+\ell_{xy}+\ell_{z|xy}+0.1\,\ell_B+2\,\ell_{\mathrm{MR}}+50(1-a)^2", 15.5, 47)
    y = p.heading(y + 4, "Likelihood for one matched SIM candidate")
    y = p.eq(y, r"e=L^{-1}(I^*-\hat I-Cu),\qquad \ell_{I|xy}=\frac{1}{2}\Vert e\Vert^2+\sum_t\log L_{tt}-6\log n", 14.4, 48)
    y = p.para(y, "Here * denotes truth and n = √(Σₜ [I*ₜ]₊ / 6 + 30) depends only on the target. nll_joint whitens by triangular solve. nll_full uses C = 0. Plain training divides the intensity NLL by T = 3. The shared helper retains its six-frame target-only additive constant.", size=10.6)
    y = p.eq(y + 4, r"\ell_{xy}=\frac{1}{2}\Vert u\Vert^2+\log(s_xs_y),\qquad \ell_{z|xy}=\frac{1}{2}\left(\frac{z^*-\mu_{z|r^*}}{s_{z|xy}}\right)^2+\log s_{z|xy}", 14, 52)
    y = p.para(y, "nll_z evaluates the conditional axial mean at true x,y. It detaches the predicted x,y in that term. The lateral likelihood and conditional intensity term both use the standardized lateral residual u from page 4.", size=10.6)
    y = p.heading(y + 12, "Modulation, background and crowding")
    y = p.para(y, "The background penalty averages (B − B*)²/(B* + 1). The modulation term applies Huber loss (δ = 3) to the difference between predicted and true temporal profiles after each has its own mean removed and the difference is divided by n. The slope a regresses these centred predictions on truth for matches with nearest neighbour ≥ 2 px.", size=10.6)
    y = p.para(y + 5, "Within each field, nearest-neighbour bins <1.5, 1.5–2.5, 2.5–4 and ≥4 px receive 15%, 25%, 25% and 35% of target weight. Empty bins are renormalized. These weights apply to the NLLs, background and Huber terms. The slope uses its own isolation mask.", size=10.6)
    y = p.heading(y + 12, "Held-out measurements")
    y = p.para(y, "Pass 1 uses stored simulated scenes with fixed matches (full windows for dense). It reports intensity NLL, modulation slope, linear-readout fraction and correction, lateral RMSE and standardized errors. On-emitter projections test modulation efficiency and covariance calibration by scene, separation and photon band.", size=10.4)
    p.para(y + 5, "Pass 2 uses fixed seeded simulated windows. By photon and separation bin it reports intensity NLL, median Σ|I − I*|/ΣI*, lateral prior RMSE and lateral standardized RMS. The training log separately tracks axial RMSE and axial uncertainty calibration. Page 8 reports the isolated-emitter CRLB pilot.", size=10.4)
    return p


def variants():
    p = Page(7, "Opt-in architectures", "Sharing work across candidates",
             "emitter/model · dense architectures     |     commits 03844d3, def7663, 38653dd, 4366a98")
    y = p.para(109, "At roughly 300 candidates per 120 × 120 real-data window, the patch CNN processes 300 overlapping 21 × 21 crops. The dense variants compute features over a window or frame once, then gather a small feature patch for each candidate.", size=12)
    y = p.heading(y + 13, "dense  ·  share the window trunk")
    y = p.para(y, "A 3 × 3 stem takes normalized frames, their normalized time-mean, per-frame linear photons above local background, and both detector maps. Local background uses 3 × 3 mean → 5 × 5 minimum → 3 × 3 mean. Pass 2 adds an illumination convolution.")
    y = p.para(y + 5, "Four 96-channel residual blocks use dilations 1, 2, 1, 2 and channel LayerNorm at each pixel. A 1 × 1 projection reduces the stored width to head_ch. Given the same input maps, an interior feature depends only on its local context.")
    y = p.heading(y + 13, "dense_frame  ·  reuse frames across windows")
    y = p.para(y, "A 16-channel encoder takes normalized and local-background-subtracted photons from one frame. Three residual blocks (d = 1, 2, 2) feed eight cached channels. A 1 × 1 conv, 32-channel residual block and projection fuse ordered frame features, detector maps and optional illumination. Stride 3 adds three new frames per window.")
    y = p.heading(y + 13, "dense_det  ·  reuse the detector activation")
    y = p.para(y, "A 1 × 1 conv mixes the frozen detector’s 48-channel classifier input with the dense photon and neighbour maps. One 16-channel residual block and projection follow. Detector GroupNorm and the downsampling grid can make the features crop-dependent.")
    y = p.heading(y + 13, "Candidate head shared by all three variants")
    y = p.para(y, "Gather 21 × 21 projected features and the full splat. Append the candidate’s stamp, centred coordinates and border-referenced photons. A 3 × 3 conv maps to head_ch. Then head_blocks residual blocks apply per-pixel LayerNorm and alternating dilations. The map branches, down path, MLP and PSF readout follow the patch design.")
    y = p.heading(y + 13, "Pass-1 emitter MACs for the thin head (16 / 0)")
    y = p.table(y, ("Variant", "Shared cost at 128 × 128", "Per candidate"), [
        ("dense", "11.1 G / window (2.78 G at 64 × 64)", "6.32 M"),
        ("dense_frame", "233.31 M / new frame + 336.59 M / window", "6.32 M"),
        ("dense_det", "96.21 M / window after the detector", "6.32 M"),
    ], (98, 293, WIDTH - 391), size=9.5, row_h=24)
    p.para(y + 7, "MACs count multiply-accumulates in convolutions and linear layers. The default 16-channel candidate head has zero residual blocks after conditioning.", size=9.8)
    return p


def pilot():
    p = Page(8, "Speed and accuracy", "What the pilots establish",
             "Timing · commits 4366a98, 38653dd     |     P1 · supplied qnano1 results     |     follow-up · examples/head_pilot_queue.py")
    y = p.heading(112, "Whole-front latency at 300 candidates per window")
    y = p.para(y, "Laptop RTX 4060, 128 × 128 windows, detector batch 64. Timings include detector and emitter. The MAC column counts only the emitter, amortizing its shared trunk across 300 candidates.", size=10.8)
    y = p.table(y + 5, ("Emitter", "Head width / blocks", "ms / window", "M MAC / candidate"), [
        ("Patch", "—", "36.8", "337"),
        ("Dense · thin", "16 / 0", "10.8", "43"),
        ("Dense", "32 / 2", "14.9", "69"),
        ("Dense", "64 / 2", "18.0", "144"),
        ("Dense", "64 / 3", "19.8", "176"),
    ], (113, 141, 106, WIDTH - 360), size=10, row_h=24)
    y = p.para(y + 8, "An earlier whole-front run at the same density measured 36.6 ms for patch, 10.3 for dense, 9.7 for dense_frame and 8.3 for dense_det (commit 38653dd).", size=10)
    y = p.heading(y + 14, "P1 accuracy on isolated emitters")
    y = p.para(y, "qnano1, 2D SIM m1809, pass 1, 8,000 steps from scratch. Each cell gives the reported RMSE / CRLB ratio for x followed by z. Columns group emitters by window photons.", size=10.8)
    y = p.table(y + 5, ("Emitter", "<1,000 ph", "1,000–2,500 ph", ">2,500 ph"), [
        ("Patch", "1.03 / 0.59", "1.12 / 1.36", "1.15 / 2.29"),
        ("Dense · thin", "1.05 / 0.62", "1.12 / 1.83", "1.26 / 5.73"),
        ("Dense_det", "1.04 / 0.67", "1.15 / 2.02", "1.82 / 6.44"),
    ], (137, 110, 137, WIDTH - 384), row_h=26)
    y = p.para(y + 11, "The thin dense head largely preserves x. Its bright-bin z ratio rises from 2.29 to 5.73. Dense_det also loses bright-bin x accuracy (1.82 versus 1.15). These comparisons are for the short pass-1 pilot.", size=11)
    y = p.heading(y + 16, "Open decisions")
    for item in [
        "Which head width and depth recover bright-emitter z at acceptable latency? The running 32/2, 64/2 and 64/3 pilot uses a 64 px core, 16 px halo and 8,000 steps per arm.",
        "How does the preferred head perform on close pairs, intensity calibration and the final pass-2 pattern solve?",
        "For dense_det, how much do a context halo and a grid-aligned, pixel-normalized detector improve transfer to real-size crops?",
    ]:
        p.label(M, y, "•", 12, TEAL)
        y = p.para(y, item, x=M + 15, w=WIDTH - 15, size=10.6) + 6
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="also rasterize each finished PDF page")
    args = parser.parse_args()
    builders = (pipeline, architecture, photons, uncertainty, training, objective, variants, pilot)
    with PdfPages(PDF, metadata={"Title": "The SIMCODE emitter network",
                                 "Subject": "Design and pilot results at head-capacity faba180"}) as pdf:
        for build in builders:
            page = build()
            pdf.savefig(page.fig)
            plt.close(page.fig)
    if args.preview:
        import pymupdf

        preview = HERE.parent / "out" / "emitter_pdf"
        preview.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(PDF) as document:
            for i, page in enumerate(document, start=1):
                page.get_pixmap(matrix=pymupdf.Matrix(1.45, 1.45), alpha=False).save(
                    preview / f"page-{i:02}.png")


if __name__ == "__main__":
    main()
