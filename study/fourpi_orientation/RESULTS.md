# Known 4Pi phase restores axial precision

At **3,000 detected photons** and **10 background photons per native pixel per frame**, the plain-4Pi axial bound with calibrated Φ is **4.17 nm**. That is **2.83× finer** than the single objective (11.79 nm) and **3.20× finer** than fitting Φ per emitter (13.34 nm). For an isotropic emitter of known M, the single-objective to known-phase plain-4Pi ratio is 12.51 / 4.09 = **3.06×**.

| Configuration | Phase Φ | x / y / z SD (nm) | Polar SD (°) | Azimuth SD (°) | SD of g |
|---|---|---:|---:|---:|---:|
| Plain 4Pi | **Known** | **5.19 / 5.16 / 4.17** | 1.85 | 3.14 | .031 |
| 4Pi-SIMFLUX | **Known** | **2.66 / 2.64 / 5.43** | 2.30 | 1.56 | .035 |
| Single objective, polarization split | — | 4.81 / 4.81 / 11.79 | 1.85 | 2.64 | .034 |
| Plain 4Pi | Fitted | 5.37 / 5.38 / 13.34 | 1.86 | 3.14 | .032 |
| 4Pi-SIMFLUX | Fitted | 2.66 / 2.65 / 17.65 | 2.30 | 1.56 | .035 |

These are marginal one-standard-deviation bounds for fixed dipoles (true g = 1), with orientation and g estimated. Giving the fit Φ restores axial interference information. The median angular bounds change by at most 0.02° between phase treatments in these two complete 4Pi configurations.

## Model and grid

The bead-fitted NPC model uses 15 × 15 pixels per channel, 128 nm pixels, NA 1.35, 600 nm emission and fitted coherence γ = 0.587. The single objective uses the top arm and two polarization readouts. Plain 4Pi uses four channels in one frame. SIM records the four channels in six frames with K_PAT = (3.839, 3.851) rad/px and per-angle 4Pi offsets (0°, −12°), depth 0.9, pure s polarization and excitation factor 3 tr(M K). We contract the six emission basis images with M = (1 − g)I/3 + gμμᵀ, normalize the entire signal window to N detected photons and fit one shared native-pixel background. Merging channels sums their backgrounds.

For the main calculation we supply the local phase field value Φ₀ just as the SIMCODE solver does with `fit_phi=False`. Both phase treatments use the same true Φ₀ = 0 and the same known pattern-dependent offsets. The known case removes the Φ score before Fisher inversion. The fitted variant adds one scalar Φ per emitter, shared across all its channels and frames. Both fit x, y, z, N, bg, two orientation tangents and g. The Fisher uses optical autodiff and analytic derivatives of modulation, orientation, excitation and normalization. All tables use Poisson noise. [Solver](../../simcode/solve/fourpi.py) · [Fisher implementation](crlb.py)

The coarse sweep crosses z = −300, 0, +300 nm, θ = 0°, 15°, 45°, 75°, 90°, φ = 0°, 45°, 90°, 135°, 180°, g = 0, 0.5, 1, four photon budgets and bg = 0, 10. Each CSV row is the median over three paired uniform subpixel positions (seed 417). Headline and photon tables then take componentwise medians over 36 equally weighted interior cells (θ = 15°, 45°, 75°, φ < 180°, all three z). These grid medians depend on the sampled geometry.

## Angular precision and information sources

Entries give **polar SD (°) / azimuth SD (°) / SD of g** at bg = 10. For a fixed dipole, all three configurations reach both median targets of 5° at 3,000 photons. The joint target holds in 32/36 cells for single and plain 4Pi and 28/36 for SIM, under either phase treatment. At g = 0.5, 10,000 photons is the first tested budget that meets both median targets for all three configurations.

| g | Photons | Plain, known Φ | SIM, known Φ | Single | Plain, fitted Φ | SIM, fitted Φ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,000 | 4.44 / 7.95 / 0.079 | 5.85 / 4.16 / 0.096 | 4.24 / 6.48 / 0.079 | 4.48 / 7.96 / 0.084 | 5.88 / 4.16 / 0.096 |
| 1 | 3,000 | 1.85 / 3.14 / 0.031 | 2.30 / 1.56 / 0.035 | 1.85 / 2.64 / 0.034 | 1.86 / 3.14 / 0.032 | 2.30 / 1.56 / 0.035 |
| 1 | 10,000 | 0.79 / 1.21 / 0.013 | 0.92 / 0.60 / 0.013 | 0.80 / 1.14 / 0.015 | 0.80 / 1.21 / 0.014 | 0.93 / 0.60 / 0.013 |
| 1 | 30,000 | 0.40 / 0.56 / 0.007 | 0.43 / 0.29 / 0.005 | 0.41 / 0.57 / 0.007 | 0.40 / 0.56 / 0.007 | 0.44 / 0.29 / 0.005 |
| 0.5 | 1,000 | 8.35 / 18.72 / 0.107 | 12.91 / 25.03 / 0.174 | 8.35 / 14.99 / 0.102 | 8.36 / 18.72 / 0.111 | 12.93 / 25.17 / 0.179 |
| 0.5 | 3,000 | 3.55 / 7.90 / 0.046 | 4.78 / 9.54 / 0.065 | 3.66 / 6.80 / 0.046 | 3.56 / 7.90 / 0.048 | 4.79 / 9.59 / 0.067 |
| 0.5 | 10,000 | 1.64 / 3.28 / 0.020 | 1.90 / 3.74 / 0.025 | 1.68 / 3.17 / 0.021 | 1.64 / 3.28 / 0.021 | 1.92 / 3.76 / 0.026 |
| 0.5 | 30,000 | 0.86 / 1.66 / 0.011 | 0.90 / 1.77 / 0.012 | 0.90 / 1.68 / 0.011 | 0.87 / 1.66 / 0.011 | 0.91 / 1.78 / 0.012 |

At bg = 0, 3,000 photons and g = 1, restricting every configuration to the illuminated φ = 45°, 135° cells gives **1.16° / 0.84°** for plain and **1.09° / 0.44°** for SIM with known Φ. Fitting Φ gives **1.16° / 0.84°** and **1.10° / 0.44°** respectively. The single objective gives **1.17° / 0.85°**. At g = 0 the axis is unidentifiable. The directional SD of g along a specified candidate axis, at the headline budget and bg, is .057 plain and .080 SIM with known Φ, .057 and .081 fitted, and .051 single.

**Ablations at the headline budget.** Each entry gives **z SD (nm) / polar SD (°) / azimuth SD (°) / SD of g**. The incoherent case sets γ = 0 with both arms present. Merging sums the two polarization channels per nominal port. Shape alone sums all four incoherent channels. Removing photoselection sets K = I/3.

| Readout | Known Φ | Fitted Φ |
|---|---:|---:|
| Plain | 4.17 / 1.85 / 3.14 / 0.031 | 13.34 / 1.86 / 3.14 / 0.032 |
| Plain, interference off | 14.30 / 2.12 / 3.34 / 0.039 | 14.30 / 2.12 / 3.34 / 0.039 |
| Plain, polarizations merged | 6.51 / 3.63 / 6.47 / 0.096 | 18.62 / 3.65 / 7.27 / 0.100 |
| Plain, shape alone | 22.50 / 5.43 / 9.22 / 0.158 | 22.50 / 5.43 / 9.22 / 0.158 |
| SIM | 5.43 / 2.30 / 1.56 / 0.035 | 17.65 / 2.30 / 1.56 / 0.035 |
| SIM, interference off | 18.88 / 2.96 / 1.61 / 0.040 | 18.88 / 2.96 / 1.61 / 0.040 |
| SIM, polarizations merged | 7.52 / 4.47 / 2.39 / 0.055 | 21.99 / 4.47 / 2.39 / 0.056 |
| SIM, photoselection off | 5.86 / 2.31 / 5.38 / 0.049 | 19.36 / 2.34 / 5.38 / 0.055 |

With known Φ, switching off interference degrades plain z from **4.17 to 14.30 nm**, but polar SD only from **1.85° to 2.12°**. Merging polarization channels raises plain azimuth SD to **6.47°**. Removing SIM photoselection raises azimuth SD from **1.56° to 5.38°**. Emission polarization and excitation photoselection still carry much of the angular information after restoring the phase reference.

At θ = 0° the azimuth is undefined. The two plain-4Pi tangent SDs are 1.47° and 1.22° for either phase treatment. The azimuthal tangent is the in-plane SD, and dividing by sin θ gives the azimuth SD. At θ = 90° plain 4Pi retains finite tilt sensitivity through spatial cross terms (2.29° meridional, 3.91° in-plane). Pure s excitation leaves a fixed axial dipole dark in SIM. The CSV also flags partially dark exposures at bg = 0, where the joint Fisher model changes support. Reversing μ leaves M invariant. Ideal x/y powers are also even in azimuth, while the full spatial images can distinguish reflected tilt directions. The local CRLB does not quantify branch-selection errors.

## Position cost of fitting orientation

All entries are **x / y / z SD (nm)** at 3,000 photons and bg = 10. The first two numeric columns use identical fixed-dipole data. The last uses isotropic emission.

| Configuration | Φ | M fitted | Same M known | Isotropic M known |
|---|---|---:|---:|---:|
| Plain | Known | 5.19 / 5.16 / 4.17 | 5.10 / 4.93 / 4.15 | 4.80 / 4.75 / 4.09 |
| SIM | Known | 2.66 / 2.64 / 5.43 | 2.64 / 2.62 / 5.40 | 2.74 / 2.74 / 5.84 |
| Single | — | 4.81 / 4.81 / 11.79 | 4.47 / 4.56 / 10.76 | 4.56 / 4.38 / 12.51 |
| Plain | Fitted | 5.37 / 5.38 / 13.34 | 5.18 / 5.25 / 12.73 | 4.81 / 4.75 / 14.94 |
| SIM | Fitted | 2.66 / 2.65 / 17.65 | 2.65 / 2.63 / 17.20 | 2.75 / 2.74 / 24.09 |

## Isotropic-fit bias and fringe assignment

For each depth and polar angle we fit the same three noise-free plain-4Pi images with an isotropic emission model, at φ = 45°, g = 1, 3,000 photons and bg = 10. Each fit optimizes x, y, z, N and bg. The primary fit locks Φ at the value used to generate the data. The second fit also optimizes Φ. The table gives **median signed bias** (fitted z − true z, nm).

| True θ | Known Φ, −200 nm | Known Φ, 0 nm | Known Φ, +200 nm | Fitted Φ, −200 nm | Fitted Φ, 0 nm | Fitted Φ, +200 nm |
|---:|---:|---:|---:|---:|---:|---:|
| 0° | -314.0 | +92.1 | +81.9 | -236.4 | +72.9 | +152.1 |
| 15° | -84.4 | +82.8 | +50.4 | -172.8 | +49.0 | +88.5 |
| 30° | -52.6 | +24.1 | +27.5 | -64.1 | +19.5 | +3.7 |
| 45° | -11.6 | +5.6 | +9.6 | -0.9 | -0.3 | -25.4 |
| 60° | +0.2 | +1.4 | -0.7 | +19.0 | -7.6 | -24.4 |
| 75° | +4.2 | -0.2 | -4.7 | +22.9 | -10.6 | -17.7 |
| 90° | +5.1 | -0.7 | -5.7 | +23.3 | -11.8 | -14.4 |

**Distribution of fitted z for an axial dipole.** Each cell lists all three winning z values (nm) in paired subpixel order. These are deterministic variations across emitter placements. For all 63 fixed-dipole targets, the raw depths are shown in [the fitted-z figure](out/bias.png) and recorded in [bias.csv](out/bias.csv). At any given depth and tilt, the subpixel range is at most 0.52 nm with Φ known and 3.48 nm with Φ fitted.

| True z (nm) | Known Φ, fitted z (nm) | Fitted Φ, fitted z (nm) |
|---:|---:|---:|
| -200 | -514.0, -514.0, -514.0 | -436.4, -436.3, -436.4 |
| +0 | +92.1, +92.0, +92.2 | +72.9, +75.2, +71.7 |
| +200 | +281.9, +282.0, +281.9 | +352.2, +352.1, +351.9 |

**Fringe test with Φ known.** At true z = −200 nm, the axial dipole favors a neighboring fringe. At the first subpixel position the best isotropic fit is −514 nm. The adjacent minimum at −289 nm is 33.4 deviance units worse. A 2.5° tilt scan resolves the switch. At 7.5° the −511 nm solution wins by 12.7 units. At 10° the −287 nm solution wins by 1.1 units over the −509 nm solution. The **224 nm jump** between winners is close to the nominal 257 nm fringe spacing. The axial bias of −314 nm therefore includes both a change of fringe and a within-fringe shift. At true depths 0 and +200 nm, the known-phase axial biases are +92 and +82 nm. Their winning branches move continuously over the sampled 0°–30° range.

**Fringe test with Φ fitted.** The earlier −236, +73 and +152 nm biases reproduce to within 0.1 nm. Expressed in nominal fringe periods they are −0.92, +0.28 and +0.59. The fine tilt scan shows smooth motion of the winning depth at all three depths, with steps below 22 nm per 2.5°. Reoptimizing Φ at every trial z removes the train of deep periodic minima. For the axial dipole at true z = −200 nm, the sampled profile has one minimum near −435 nm. At +200 nm, secondary minima lie over 220 deviance units above the best. These results support smooth model-mismatch biases for the three fitted-phase examples, including the one close to a full fringe in magnitude. [Axial likelihood profiles](out/bias_profiles.png)

Each fit scans z from −600 to +600 nm and takes a seed from each of eight axial intervals, plus the true pose. Free-phase fits scan eight phase seeds at each trial z and also start from the known-phase fit. The profile diagnostic refits x, y, N, bg and, where applicable, Φ at 81 fixed trial depths for θ = 0° and 30° at the first subpixel position. All matched isotropic controls recovered z within 0.001 nm. These are best attained noise-free fits. Noise-driven fringe-error rates, uncertainty in the population phase field, other true phase values and other bias-study azimuths remain unmeasured.

## Reproduction

Use the pinned torch-psf checkout `7ffb5e7` and the local ignored NPC calibration. Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = 'C:/dev/tpsf-study;C:/dev/simcode-dev'
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'C:/Users/Jelmer/miniconda3/envs/smlm/python.exe'
$study = 'study/fourpi_orientation'
& $py "$study/crlb.py" --self-check
& $py "$study/crlb.py"
foreach ($part in 'fits', 'profiles', 'tilts') {
    & $py "$study/bias.py" --device cuda --part $part
}
& $py "$study/figures.py"
```

Laptop script times were **5.0 s** for the self-check, **29.7 s** for the coarse CPU Fisher sweep, **120.3 / 59.0 / 84.5 s** for the three RTX 4060 Laptop bias runs and **7.8 s** for plots. The self-check compares both phase-conditioned and phase-fitted bounds with independent direct-image finite differences at nonzero Φ, alongside the single-channel torch-psf reference. All 14,400 paired 4Pi Fisher rows were checked for the expected ordering, with identical bounds in the incoherent controls.

The full server sweep uses 13 points each in z, θ and φ and eight subpixel positions. Only the coarse sweep was executed here. Both phase treatments are emitted by one command.

```powershell
& $py "$study/crlb.py" --full --device cuda
```
