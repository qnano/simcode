"""Generate the proposed SIMCODE design note. Use --preview to render the PDF pages."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath


DOCS = Path(__file__).resolve().parent
OUTPUT = DOCS / "network_design_new.pdf"
PREVIEW = DOCS.parent / "out" / "network_new_pdf"
W, H = (mm * 72 / 25.4 for mm in (210, 297))
M = 42
BODY = W - 2 * M
INK, MUTED, TEAL = "#152f3a", "#485e68", "#006d6a"
PALE, BLUE, LINE = "#e7f4f1", "#eaf0f6", "#c3d5d6"
MEASURE = TextToPath()
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "pdf.fonttype": 42, "pdf.compression": 9})


class Page:
    """A4 page with positions measured in points from the top-left corner."""

    def __init__(self, number, section, title, source):
        self.fig = plt.figure(figsize=(W / 72, H / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()
        self.text(M, 30, "SIMCODE   /   NETWORK DESIGN", 8, TEAL, "bold")
        self.text(W - M, 30, section.upper(), 8, MUTED, ha="right")
        self.rule(48)
        self.text(M, 63, title, 25, family="DejaVu Serif")
        self.rule(791)
        self.text(M, 802, source, 7.5, MUTED)
        self.text(W - M, 802, f"{number} / 4", 8, TEAL, "bold", ha="right")

    def text(self, x, y, value, size=11, color=INK, weight="normal", **kwargs):
        self.ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                     va="top", linespacing=1.32, **kwargs)

    def para(self, y, value, *, x=M, span=BODY, size=11, leading=None):
        font = FontProperties(family="DejaVu Sans", size=size)
        line = ""
        for word in value.split():
            candidate = (line + " " + word).strip()
            if line and MEASURE.get_text_width_height_descent(candidate, font, False)[0] > span:
                self.text(x, y, line, size)
                y += leading or size * 1.45
                line = word
            else:
                line = candidate
        self.text(x, y, line, size)
        return y + (leading or size * 1.45)

    def rule(self, y):
        self.ax.plot([M, W - M], [y, y], color=LINE, lw=.8)

    def rect(self, x, y, w, h, fill, edge="none"):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=.75))

    def heading(self, y, value):
        self.text(M, y, value, 14, TEAL, "bold")
        return y + 24

    def node(self, x, y, w, title, detail, fill=PALE):
        self.rect(x, y, w, 44, fill, LINE)
        self.text(x + w / 2, y + 6, title, 11, weight="bold", ha="center")
        self.text(x + w / 2, y + 25, detail, 9.4, MUTED, ha="center")

    def arrow(self, x, y, x2, y2):
        self.ax.annotate("", xy=(x2, y2), xytext=(x, y),
                         arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1,
                                         shrinkA=1, shrinkB=1, mutation_scale=9))

    def equation(self, y, tex, size=14, height=39):
        self.rect(M, y, BODY, height, PALE)
        self.ax.text(M + 13, y + height / 2, f"${tex}$", fontsize=size, va="center", color=INK)
        return y + height


def detector():
    p = Page(1, "Proposed architecture", "From a movie window to emitters",
             "head-capacity · faba180   |   simcode/detector/{model,select}.py · simcode/emitter/model.py")
    p.para(106, "The detector locates candidate emitters. A dense emitter network computes features once across the window, then uses a small head to measure each candidate.", size=12)

    gap = 68
    col = (BODY - gap) / 2
    right = M + col + gap
    left_mid, right_mid = M + col / 2, right + col / 2
    p.node(M, 162, BODY, "Photon window", "T frames on the camera pixel grid")
    p.arrow(left_mid, 206, left_mid, 228)
    p.arrow(right_mid, 206, right_mid, 298)
    p.node(M, 228, col, "Detector U-Net", "native-grid predictions")
    p.arrow(left_mid, 272, left_mid, 298)
    p.node(M, 298, col, "Point selection", "sub-pixel candidates and maps")
    p.arrow(M + col, 320, right, 320)
    p.text((M + col + right) / 2, 305, "maps", 8.5, MUTED, ha="center")
    p.node(right, 298, col, "Shared emitter trunk", "all pixels, once per window")
    p.arrow(right_mid, 342, right_mid, 363)
    p.node(right, 363, col, "Window feature map", "projected features + stamp sum")
    p.arrow(left_mid, 342, left_mid, 431)
    p.text(left_mid + 6, 376, "candidate locations", 8.5, MUTED)
    p.arrow(right_mid, 407, right_mid, 431)
    p.node(M, 431, BODY, "Gather 21 × 21 features and apply the candidate head",
           "One neighbourhood per selected point", BLUE)
    p.arrow(left_mid, 475, left_mid, 499)
    p.node(M, 499, col, "Photon readout", "PSF weights × measured photons", BLUE)
    p.arrow(M + col, 521, right, 521)
    p.node(right, 499, col, "Emitter outputs", "position, photons, background, covariance", BLUE)

    y = p.heading(568, "Detection on the native pixel grid")
    y = p.para(y, "A shared 16-channel stem encodes each frame. The U-Net fuses these features with the window mean, steps down through 48, 96 and 160 channels, then upsamples with skip connections. Each native pixel yields a detection logit, an (x, y) offset and log σ for that offset. Point non-maximum suppression selects the candidate locations.")
    y = p.para(y + 7, "With norm='pixel', each pixel normalises its own channels in place of GroupNorm. Aligning crops to the sensor’s 4-pixel grid keeps both stride-2 layers in phase. Interior outputs agree across crop sizes wherever the same input context is present.")
    p.para(y + 7, "The detector pilot matched the released detector’s recall in every nearest-neighbour bin. False positives fell from 0.96 to 0.79 per window.")
    return p


def emitter():
    p = Page(2, "Dense emitter", "What is shared, what is per candidate?",
             "simcode/emitter/model.py · EmitterNetDense, DenseResBlock, local_background, own_stamp")
    y = p.heading(111, "Window inputs")
    y = p.para(y, "For T photon frames, the trunk receives 2T + 3 channels at native resolution. Pass 2 adds a parallel 3 × 3 convolution of the 2T illumination maps to the stem.")
    rows = [
        ("T + 1", "Photon frames and time mean", "Apply N(u) = sign(u) log(1 + |u| / 30) to each frame and to the mean."),
        ("T", "Photons above local background", "Subtract a per-frame background image and divide by 100. The filter\nuses a 3 × 3 mean, a 5 × 5 minimum, then a 3 × 3 mean, all at stride 1."),
        ("2", "Detector context", "Detection probability at every pixel and the sum of all candidate stamps.\nEach stamp is a probability-weighted Gaussian at the sub-pixel point."),
    ]
    y += 10
    for channels, title, detail in rows:
        height = 38 + 13 * detail.count("\n")
        p.rect(M, y, 49, height, PALE)
        p.text(M + 24.5, y + 10, channels, 12, TEAL, "bold", ha="center")
        p.text(M + 62, y + 2, title, 10.7, weight="bold")
        p.text(M + 62, y + 17, detail, 9.8, MUTED)
        y += height + 8
    y = p.heading(y + 8, "Shared trunk at full resolution")
    p.node(M, y, BODY, "3 × 3 stem to 96 channels  →  four residual blocks  →  1 × 1 projection",
           "First convolution dilation by block   1, 2, 1, 2     ·     Projected width   head_ch")
    y = p.para(y + 55, "Each block applies GELU, a dilated 3 × 3 convolution, per-pixel channel LayerNorm, GELU and a regular 3 × 3 convolution, then adds the skip. Each projected pixel sees 23 × 23 trunk-input pixels. The background filter extends the raw-photon radius from 11 to 15 px. The full gather reaches 25 px from its centre on this path.")
    y = p.heading(y + 17, "Candidate head on a 21 × 21 gather")
    y = p.para(y, "At the selected integer pixel, gather head_ch features and the full stamp sum. Append the candidate’s own stamp, x and y coordinates centred on its sub-pixel location and divided by 10, and T photon channels. For these channels, subtract the time-mean of the candidate’s per-frame border medians and divide by 100.")
    y += 10
    p.node(M, y, BODY, "3 × 3 conditioning convolution  →  GELU  →  head_blocks residual blocks",
           "Width stays at head_ch. Blocks use per-pixel LayerNorm and alternate dilation 1, 2.", BLUE)
    y = p.heading(y + 61, "Head size under test")
    p.para(y, "The running pilot varies (head_ch, head_blocks) across (32, 2), (64, 2) and (64, 3). All three feed the same readout.")
    return p


def readout():
    p = Page(3, "Candidate readout", "From features to photons and position",
             "simcode/emitter/model.py · PSFCol, EmitterNet.readout, _emitter_outputs, prior_cov")
    y = p.para(108, "The dense design keeps the established photon readout. Two spatial branches decide how to weight measured pixels. A scalar branch predicts backgrounds, corrections, position and uncertainty.", size=12)
    half = (BODY - 12) / 2
    for x, title, detail in [
        (M, "Spatial branches", "Each uses a 3 × 3 convolution to 32\nchannels, GELU and a 1 × 1 projection.\nOne emits a shared log-gain m, the\nother a residual map dₜ for each frame."),
        (M + half + 12, "Downsampling and MLP", "Two 3 × 3 stride-2 layers at head_ch\nreduce 21 → 11 → 6. Pool to 4 × 4 and\nflatten. Add border and offset scalars,\nthen use two 256-unit GELU layers."),
    ]:
        p.rect(x, y + 10, half, 94, BLUE, LINE)
        p.text(x + 11, y + 19, title, 11.2, weight="bold")
        p.text(x + 11, y + 39, detail, 9.9)
    y = p.heading(y + 123, "Weight each pixel using the PSF")
    y = p.para(y, "Render the calibrated point-spread function (PSF) g at the candidate’s sub-pixel offset and a fixed reference height. Angle brackets sum pixelwise products over the gather. The shared log-gain reshapes the PSF weight map.")
    y = p.equation(y + 6, r"w_0=g/\langle g,g\rangle,\qquad a=w_0\,e^{\mathrm{clip}(m,-5,5)},\qquad w=a/\langle a,g\rangle")
    y = p.para(y + 9, "Scale the frame residual as vₜ = dₜ max(w₀). Remove its component along the PSF so a unit-amplitude template still integrates to one photon.")
    y = p.equation(y + 5, r"w_t=w+v_t-g\,\langle v_t,g\rangle/\langle g,g\rangle,\qquad \langle w_t,g\rangle=1")
    y = p.heading(y + 17, "Integrate each frame")
    y = p.para(y, "The scalar head adjusts each border median b₀ₜ to estimate background Bₜ. It also corrects the weighted sum of the measured photons Pₜ.")
    y = p.equation(y + 5, r"B_t=b_{0t}+q_{B,t}\sqrt{|b_{0t}|+1},\quad I_{\rm lin,t}=\langle w_t,P_t-B_t\rangle,\quad \hat I_t=I_{\rm lin,t}+c\,q_{I,t}", 12.8)
    y = p.para(y + 7, "Here q denotes learned scalar outputs. The scale c uses the frame means of positive intensity and background to express the correction in photon units.", size=10)
    y = p.heading(y + 14, "Position and covariance")
    y = p.para(y, "The head refines detector x and y by up to half a pixel per axis and estimates z with a conditional uncertainty and slopes in x and y. L describes photon noise at fixed position. C couples frame intensities to lateral error, with S = diag(σₓ, σᵧ).")
    p.equation(y + 5, r"\Sigma_{xy}=S^2,\qquad \Sigma_{I,xy}=CS,\qquad \Sigma_{II}=LL^\mathsf{T}+CC^\mathsf{T}", 14)
    return p


def training():
    p = Page(4, "Training and pilot results", "Training plan and the open head choice",
             "simcode/{detector,emitter}/train.py · examples/head_pilot_queue.py   |   RTX 4060 timings and P1 results")
    y = p.heading(110, "One recipe for the final detector and emitter")
    side = 118
    p.rect(M, y, side, side, BLUE, LINE)
    p.rect(M + side / 4, y + side / 4, side / 2, side / 2, TEAL)
    p.text(M + side / 2, y + 8, "16 px halo", 9.4, MUTED, ha="center")
    p.text(M + side / 2, y + 44, "32 × 32\ncore", 10, "white", "bold", ha="center")
    p.text(M + side / 2, y + 99, "64 × 64 field", 9.4, MUTED, ha="center")
    x = M + side + 17
    p.para(y, "Simulate the full 64 × 64 field. The detector and trunk see real PSF tails and neighbours in the 16 px halo on each side. Only the central 32 × 32 core contributes to the loss. The halo follows the PSF extent, about 15 px for m1809.", x=x, span=W-M-x)
    p.para(y + 82, "Train both models from scratch in one recipe pinned to one commit. Train the emitter on the resulting detector’s candidates and package both checkpoints together.", x=x, span=W-M-x)
    y = p.para(y + 147, "Keep the simulator, targets and losses. The detector uses focal binary cross-entropy plus Gaussian offset negative log-likelihood. The emitter learns from matched positions, per-frame photons and background, with likelihood terms for x, y, conditional z and photons, plus background and modulation penalties.")
    y = p.heading(y + 16, "Measured detector + emitter latency")
    y = p.para(y, "Laptop RTX 4060, 300 candidates per 128 × 128 window. Each bar includes both networks. Head settings are given as channels / residual blocks.", size=10.6)
    y += 10
    for label, ms in [("16 / 0   ·   P1", 10.8), ("32 / 2", 14.9), ("64 / 2", 18.0), ("64 / 3", 19.8)]:
        p.text(M, y, label, 10.3)
        length = ms * 14.5
        p.rect(M + 96, y + 1, length, 10, "#83a7af" if ms == 10.8 else TEAL)
        p.text(M + 103 + length, y - 1, f"{ms:.1f} ms", 10.3)
        y += 21
    y = p.para(y + 6, "The dense trunk replaces the reference patch network, which took 36.8 ms/window because it repeated convolutions on overlapping candidates.", size=10.6)
    y = p.para(y + 6, "Real 2D SIM data has about 300 candidates per 120 × 120 window. Plain SMLM has about 250 candidates per frame and a smaller speed gain with one window per frame.", size=10.6)
    y = p.heading(y + 15, "Does a wider head recover axial precision?")
    y = p.para(y, "P1’s thin head matched the reference in x. Above 2,500 photons, its z RMSE was 5.7 times the Cramér–Rao bound, versus 2.3 for the reference. The running head-capacity pilot tests whether a wider head recovers z.")
    y = p.para(y + 7, "Full training is pending. Closing the precision gap to DECODE for dim emitters and for z is a separate next step.")
    p.text(M, y + 8, "Tests ruled out dense_frame (no speed gain at equal width) and dense_det (largest loss of z precision).", 9.2, MUTED)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="render page PNGs under out/network_new_pdf")
    args = parser.parse_args()
    with PdfPages(OUTPUT, metadata={"Title": "Proposed SIMCODE network design",
                                    "Subject": "Pixel-normalised detector and dense emitter"}) as pdf:
        for build in (detector, emitter, readout, training):
            page = build()
            pdf.savefig(page.fig)
            plt.close(page.fig)
    if args.preview:
        import pymupdf

        PREVIEW.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(OUTPUT) as doc:
            for i, page in enumerate(doc, 1):
                page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).save(
                    PREVIEW / f"page-{i:02}.png")


if __name__ == "__main__":
    main()
