# Detector loss ablation: results (run 2026-11-19, qnano1 GPU 0)

Nine pass-1 detectors, 40k steps each (the recipe otherwise), scored with `eval_ablation.py` on 960 held-out simulated
64 x 64 windows (pass-1 training mix, seed 4242, 44,583 labelled emitters). Recall: labelled emitters >= 200 photons,
matched one-to-one within 1 px. Matched FP: 90.7 false positives per window, the recipe's count at p >= 0.3.

| detector | recall @ p >= 0.3 | FP/win @ 0.3 | recall @ matched FP | nn < 1 px | nn 1-1.5 px | 700-2000 ph | ECE of p |
|---|---|---|---|---|---|---|---|
| recipe, seed 0 | 0.884 | 94.9 | 0.881 | 0.773 | 0.885 | 0.925 | 0.153 |
| recipe, seed 1 | 0.888 | 86.5 | 0.890 | 0.791 | 0.891 | 0.933 | 0.151 |
| shipped m1809 | 0.873 | 60.6 | 0.896 | 0.816 | 0.907 | 0.940 | 0.120 |
| alpha 0.5 | 0.802 | 21.6 | 0.881 | 0.775 | 0.880 | 0.925 | 0.108 |
| gamma 0 | 0.788 | 11.7 | 0.892 | 0.793 | 0.892 | 0.935 | 0.020 |
| / valid pixels (not / N_pos) | 0.879 | 98.7 | 0.873 | 0.762 | 0.873 | 0.923 | 0.165 |
| dim emitters = negatives | 0.883 | 93.4 | 0.881 | 0.773 | 0.882 | 0.925 | 0.153 |
| dim emitters = positives | 0.895 | 136.1 | 0.871 | 0.757 | 0.871 | 0.921 | 0.180 |
| no nn weights | 0.919 | 94.2 | **0.917** | **0.883** | 0.929 | 0.964 | 0.150 |
| plain BCE (alpha .5, gamma 0, no nn w, / pixels) | 0.719 | 1.6 | **0.915** | **0.885** | 0.928 | 0.964 | 0.076 |

Recall at other FP levels (5 / 20 / 90 per window): recipe 0.73-0.75 / 0.80-0.81 / 0.88-0.89; no nn weights 0.77 / 0.84 / 0.92;
plain BCE 0.77 / 0.84 / 0.92. Seed spread of the recipe: 0.009 overall, 0.018 at nn < 1 px.

## Per component

- **alpha (0.75) and focal gamma (2).** No effect at equal false positives (0.881 / 0.892 vs 0.881-0.890). Both only
  rescale p: focal pushes the many easy-negative pixels' p down and leaves a sea of low-p proposals (700 FP/window at
  p >= 0.02 vs 278 with gamma 0); alpha shifts the logit. Focal makes p unreliable (p 0.3-0.4 -> 11 % true; ECE 0.15 vs
  0.02 with gamma 0). The class imbalance (~100:1) that focal/alpha are meant to fix does not hurt this detector: plain
  BCE ranks candidates as well.
- **/ N_pos.** Dividing by the number of positives instead of the number of pixels: -0.008 recall, within ~1 seed spread.
  With Adam the global scale is irrelevant; the choice only reweights dense vs sparse batches, which barely matters.
- **Don't-care mask.** Dim emitters (< 1 frame on or < 60 photons) as negatives: identical to the mask (0.881, all bins,
  also the 60-200 photon bin 0.400 vs 0.396). As positives: slightly worse (0.871) and more FPs at 0.3. The mask can go.
- **Close-pair (nn) weights.** The one part with a real effect, and it is negative: +0.035 recall without them, +0.10 at
  nn < 1 px, +0.04 at 1-1.5 px, +0.045 in dense windows, unchanged > 2.5 px; (err/sigma)^2 1.71 -> 1.57. Cause: each nn
  bin gets a fixed share of a window's positive weight (< 1.5 px: 15 %), but the training mix (pairs 0.3-3 px injected)
  has ~38 % of its emitters there, so each close-pair emitter weighed ~2.5x less than an isolated one.
- **Plain BCE** (alpha, gamma, nn weights and N_pos all removed, mask kept): as good as the best variant (0.915) with a
  more meaningful p (ECE 0.076, under-confident: p 0.35 -> 53 % true). Its threshold for the recipe's FP count is ~0.04.

## Not covered

- One seed per variant (recipe: two).
- Plain BCE without the mask was not trained as one run (each removal was null separately).
- Pass 2 and the full pipeline (emitter network, final localisations) were not retrained; the processing threshold 0.3 is
  tuned for the focal recipe and must be re-chosen for plain BCE.
