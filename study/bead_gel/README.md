# Bead slide and gel modulation benchmark

This Python benchmark tests whether an estimated pupil supports localization, photometry and modulation estimation as a uniform bead field becomes crowded. It uses TorchPSF for optics and overlapping-emitter fitting, and SIMCODE for illumination. It is a feasibility study of through-focus scans.

Select the geometry explicitly. Both modes use the same vectorial renderer, drift model, pixel likelihood, joint photometry and harmonic estimator. In slide mode, all fitted beads share one unknown height and the illumination fit has two spatial frequencies. In gel mode, each bead has its own fitted height and the illumination fit has three spatial frequencies. A planar illumination pattern can also be tested on a volumetric gel.

## Reproduce

Use a Python environment with TorchPSF, PyTorch, NumPy, SciPy, tifffile and Matplotlib. The TorchPSF checkout must contain the scan and pupil study modules from commit `274b8db` or later. The commands below are run from this directory.

    python benchmark.py --torch-psf C:/dev/torch-psf --sample gel --pattern tilted --seed 19 --count 160 --out gel160
    python benchmark.py --torch-psf C:/dev/torch-psf --sample gel --pattern tilted --seed 19 --count 1600 --out gel1600
    python benchmark.py --torch-psf C:/dev/torch-psf --sample gel --pattern tilted --seed 42 --count 1600 --out gel1600_seed42
    python benchmark.py --torch-psf C:/dev/torch-psf --sample slide --pattern planar --seed 19 --count 160 --out slide160
    python known_geometry.py --torch-psf C:/dev/torch-psf gel1600
    python compare.py gel160 gel1600 gel1600_seed42 slide160 --out results

Each gel spans 10 µm over 64 × 64 camera pixels (108.33 nm pixels, 100 nm beads). The benchmark renders a three-pass acquisition and fits the first upward pass by default, including repeated reference triplets for drift. Each stop contains two directions with three phases each. The lateral fringe pitches are 400 and 450 nm. Tilted fringes have signed axial frequencies of +0.7 and −0.9 cycles/µm. A focus scan changes detection defocus. In this simulation only lateral sample drift changes a bead's illumination phase between bursts.

Blind calibration starts with zero pupil coefficients, registers local 3D patches detected in the first pass, takes their median, and fits Noll 5–11. It uses a fixed bead-plane model for a slide or free 3D positions for a gel in the subsequent geometry fit. The oracle repeats the recovery on the same pixels with the simulated pupil supplied. SIMCODE estimates a complex first harmonic from near-focus bead photometry, searches the spatial periodogram and refines each wavevector continuously. Reported depths include a finite-sphere correction. The ideal control supplies exact bead intensities, positions and drift to test the modulation estimator separately.

The output includes the original movie, commanded scan, simulation truth, one reconstruction per pupil condition, localization metrics and modulation.json. Coordinates in the fit NPZ are camera pixels (XY) and micrometres (Z). The exported wavevectors use cycles/µm, and phases use radians.

## Results and limitations

[Per-run measurements](results/summary.json) · [Comparison plot](results/pupil-modulation.png) · [Known-geometry photometry control](results/known_geometry_gel1600_seed19.json)

With 160 beads the blind gel fit matched all simulated beads within 250 nm. With 1,600 beads it matched 34–36% across two seeds. Supplying the true pupil raised recall to 36–37%. Intensity RMS is computed only on matched beads near focus and can change with the matched population.

For the dense seed-19 gel, holding the true positions, drift and background fixed gave photon errors of 49.0% with the estimated pupil and 17.9% with the true pupil on the same beads. The blind pupil and geometry both contribute to the loss in photometric accuracy. Global fringe frequencies can still look reasonable because many beads contribute to them. Inspect phase coherence, depth and photometry alongside pitch.

Slide mode enforces a common plane exactly. On the slide test the blind fit recovered 84% of beads by XY matching, but its common height was underestimated by 264 nm. This puts all beads outside the 250 nm absolute 3D gate. The missing slide photon-error bar denotes an empty matched set. The existing planar movie estimator is a separate acquisition workflow. This benchmark uses a scanned, index-matched sample and one shared field-independent pupil.

## Joint pupil and overlapping-bead refinement

The experimental Python rerun starts with the saved first-pass blind reconstruction. Four 150-step blocks refine the whole bead scene, including positions, mean brightnesses, stage drift and background. Between blocks, three damped Gauss–Newton steps update the seven shared pupil coefficients. Finite-difference derivatives include the light from every overlapping bead in every camera frame averaged over a burst. A line search accepts pupil updates that reduce the image-space Poisson deviance. Weak existing candidates can be pruned. The refinement does not seed additional candidates. The geometry-only control uses the same four position-fitting blocks and keeps the starting pupil fixed. Both runs repeat per-exposure photometry and modulation fitting after refinement.

    python joint_benchmark.py gel1600 --torch-psf C:/dev/torch-psf --out joint-19 --mode joint
    python joint_benchmark.py gel1600 --torch-psf C:/dev/torch-psf --out geometry-only-19 --mode geometry-only

Repeat on the seed-42 movie in a separate output directory. The companion TorchPSF study module is study/bead_gel/joint.py. Simulation truth is read at scoring time. These comparisons use the same pixels and the same 250 nm one-to-one 3D matching gate as the original dense-gel study.

[Joint-fit measurements](results/joint-summary.json) · [Fitted and true XY/XZ slices](results/joint-psf.png)

## Applying gel analysis to a planar slide

`slide_vs_gel.py` fits the same raw slide scan twice with the same initial blind pupil and optimization budget. Slide mode fits one bead height and filters candidate seeds by distance to that plane. Gel mode allows each bead its own height and retains off-plane seeds. Both modes refine the pupil and repeat per-exposure photometry. The gel illumination fit also searches for an axial fringe frequency. A single bead plane cannot constrain that frequency independently of the phase offset.

    python slide_vs_gel.py --torch-psf C:/dev/torch-psf --out runs/160-19 --count 160 --seed 19
    python slide_vs_gel.py --torch-psf C:/dev/torch-psf --out runs/160-42 --count 160 --seed 42
    python slide_vs_gel.py --torch-psf C:/dev/torch-psf --out runs/1600-19 --count 1600 --seed 19
    python score_slide_vs_gel.py --runs runs --seed19-slide runs/160-19 --output results/slide-vs-gel.json

To reuse a simulated scan, pass its directory to `--source` with the original seed and count. For scoring, `--seed19-slide` locates the truth for that case. The [paired results](results/slide-vs-gel.json) report one-to-one 250 nm matching, relative image-space PSF error across 23 focus planes, and the recovered illumination parameters. The paired photon RMS uses only beads matched by both models and exposures within 550 nm of true focus. The reported height spread is the standard deviation among XY-matched beads.

## Density and diameter sweeps

`density_diameter.py` uses cases of the form `sample:count:diameter_nm[:seed]`. The default seed is 19. It uses the specified sphere diameter for image rendering, geometry fitting, illumination attenuation and modulation correction. Each case writes a raw scan and a scored JSON file. To reproduce the additional cases for the short report:

    python density_diameter.py --torch-psf C:/dev/torch-psf --out runs/diameter --cases gel:160:100 slide:480:100 gel:480:100 slide:160:300 gel:160:300 slide:160:450 gel:160:450 slide:160:550 gel:160:550

The report generator combines these cases with the existing paired planar-slide results and the two dense joint gel runs under `runs/gel-joint/joint-{seed}/result.json`. It saves the PDF and the underlying per-case data side by side.

    python density_report.py --raw runs --paired results/slide-vs-gel.json --out bead-calibration-limits.pdf

## Local WebGPU comparison

Load the Python case's `movie.tif` and `scan.csv` in SIMCODE's 3D bead gel view and keep the scan benchmark acquisition parameters. Download `gel-fit.json` and `modulation.json`. The comparison script scores the browser output against the simulation truth and reads the Python joint fit on the same pixels. Supply `--reference joint-19/result.json` for the separate 1,600-bead joint run.

    python compare_browser_gel.py --fit gel-fit.json --modulation modulation.json --case runs/diameter/gel-160-100-19 --torch-psf C:/dev/torch-psf --out comparison.json

The [paired browser and Python measurements](results/webgpu-gel-comparison.json) use a one-to-one 250 nm XYZ matching radius and point-emitter PSF relative L2 error on 23 focus planes. The benchmark uses 100 nm beads, 400 and 450 nm lateral pitches, axial frequencies of +0.7 and −0.9 cycles/µm, and depths of 0.78 and 0.86. Each comparison fits the first upward sweep with its reference triplets.

### Dense gel recovery on matched scans

The [dense-gel comparison](results/webgpu-gel-dense-fix.json) contains TIFF and stage-CSV hashes, one-to-one 250 nm matches, PSF errors and both browser depth estimators. Each dense TIFF contains 1,600 beads. The two illumination depths are 0.78 and 0.86.

| Scan | Fit | Matched beads | Precision | Point PSF error | Depth A / B |
| --- | --- | ---: | ---: | ---: | --- |
| Seed 19 | Previous browser | 1,013 | 57.3% | 20.4% | 0.855 / 0.952 |
| Seed 19 | Updated browser | 1,254 | 72.6% | 15.0% | 0.790 / 0.844 |
| Seed 19 | Python joint | 1,379 | 74.6% | 16.4% | 0.714 / 0.789 |
| Seed 42 | Updated browser | 1,327 | 68.9% | 19.1% | 0.753 / 0.843 |
| Seed 42 | Python joint | 1,293 | 74.2% | 23.4% | 0.685 / 0.755 |

In the old fit, six-state averaging merged nearby peaks. The residual search could admit extra peaks from neighbours' defocused light. In the updated browser fit, prominent peaks initialize the pupil and drift before the two measured illumination harmonics are used to separate overlapping sources. The frequencies and pupil used for this step come from the scan. The final fit uses the original counts. The dense fit uses a 22-pixel radius and an 8 micrometre axial half-range so that light from defocused neighbours contributes to the camera prediction. With the compact 13-pixel footprint, precision was 69.0% on seed 19 and 53.8% on seed 42. On the sparse 160-bead control the browser recovered 159 (previously 160) and obtained depths of 0.770 and 0.866 using bead photometry.

With the old browser pupil and the same Python background and photometry solver, depths were 0.883 / 0.938 with the old browser positions, drift and brightness priors. Substituting the Python estimates for these inputs gave 0.748 / 0.803. The control identifies sensitivity to geometry and photon assignment. It does not isolate positions, drift and brightness priors individually. Reproduce it for the 100 nm seed-19 benchmark with the saved prior browser export:

    python compare_gel_photometry.py --case runs/gel-pattern/blind-gel-1600-19 --browser-fit old-gel-fit.json --python-fit runs/gel-joint/joint-19/fit_1pass.npz --torch-psf C:/dev/torch-psf

The reported dense browser depths use image power under the uniform random gel assumption. Depths from the updated individual-bead fits were 0.835 / 0.920 on seed 19 and 0.786 / 0.849 on seed 42. The Python joint reference uses individual-bead photometry. The wavevectors in both pipelines come from bead traces.

## WebGPU and CUDA stage parity

The [stage tests](parity/compare.py) run production browser kernels in headless Edge and compare them to PyTorch CUDA and independent array calculations on two 1,600-bead TIFFs. The [measured results](results/webgpu-cuda-stage-parity.json) record the input hashes, adapter details, tolerances, and each individual error. Each case checks the full first-sweep TIFF and schedule. The computationally expensive derivative and intensity comparisons use three ordinary focus stops at the quarter, middle and three-quarter scan depths, with every fitted bead and all six exposures. Both implementations receive the same aberrations, positions, drift, photon priors and constant background in those comparisons. The modulation comparison uses identical bead traces from the entire sweep.

To reproduce a run from the study directory, install the TorchPSF Python and web dependencies and make Node Playwright and Microsoft Edge available. The runner exits nonzero if a numerical check fails.

    python parity/compare.py --case runs/gel-pattern/blind-gel-1600-19 --fit runs/gel-joint/joint-19/fit_1pass.npz --torch-psf C:/dev/torch-psf --seed 19 --out parity-19.json

For seed 42, substitute its scan directory, joint fit and seed. Angular differences wrap at a full turn. Gradient checks report interior samples separately because a trilinear derivative has a jump at a grid knot. The error metric for field and intensity arrays is the L2 norm of the difference divided by the CUDA reference norm.

| Stage | Controlled result on the two scans |
| --- | --- |
| TIFF, stage schedule and 3D difference-of-Gaussians peaks | Identical photon counts and peak sets. The browser's prominent-peak initializer selects 386 / 379 beads where the Python 3D detector selects 642 / 623. |
| Optics and camera image | With identical midpoint pixel integration, the point PSF differs by about 1.2 parts per million. A shared finite-bead table gives a camera image difference below 0.5 parts per million. |
| Geometry and pupil | All bead gradients, Fisher diagonals, seven Noll derivatives and the damped pupil step pass. The independently initialized pupils differ by 30 / 33 milliwaves RMS. |
| Joint photometry | On seed 19 the former twelve projected sweeps differed from the direct solution by 31.66%. Building the weighted Gram matrix on WebGPU, solving all six right-hand sides and clamping afterward reduces the error to 0.0056% / 0.0054%. |
| Modulation | With identical traces, both fits agree on bead-based depths to within 0.000002 on these cases. The random-gel image-power calculation also agrees with an independent CUDA FFT implementation. |
| Full seed-19 browser rerun | Individual-bead depths improve from 0.835 / 0.920 to 0.802 / 0.882 for true depths 0.780 / 0.860. Recall is 1,254 of 1,600. Photometry follows geometry in this pipeline. |

The remaining production models differ in several measurable ways. Python's default exact pixel integration differs from two-by-two midpoint sampling by 0.59–0.61% on point-PSF tables. Replacing the browser's six-point fluorescent bead approximation with analytic sphere convolution changes the finite-bead table by about 0.97%. Cropping the native Python camera kernel to browser support changes the total predicted image by 18.3–18.7% at fixed background. A free scalar offset at each stop reduces that discrepancy to 1.7–1.8%. The browser's 2.5 micrometre active photometry window shifts the near-focus intensity solution by 3.7–4.9% relative to solving for every bead under the same camera model. Under the respective native camera models, near-focus flux still differs by 15.9–17.1% with fixed geometry and the same constant background.

For full optimization, Python uses an FFT volume renderer, a background plane and Adam. The browser uses finite footprints, one background per stop and damped block updates. Python starts the drift knots at zero, while the browser registers revisited focus triplets. The browser also searches illumination sidebands, for which the Python production fit has no matching stage. These differences are reported as diagnostics. The parity checks apply to stages that can be evaluated on matched inputs and operations.

## Python footprint, axial range and detector in the local web fitter

Both 1,600-bead scans were refitted independently in the browser and with Python CUDA joint refinement. Python started from the saved blind initialization for each TIFF. Seed 19 used Radeon 780M WebGPU and RTX 4060 Laptop CUDA. Seed 42 used the RTX 4060 Laptop for both. The [paired measurements and stage checks](results/webgpu-python-full-footprint.json) include the TIFF hashes, both adapter assignments and denominators. The stage controls in that file used Radeon WebGPU and NVIDIA CUDA.

| Seed | Web / Python recall | Web / Python precision | Common beads | Paired photon RMS difference | Mean web / Python photons | Web bead depths | Python bead depths | Web image depths |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| 19 | 74.4% / 86.3% | 51.6% / 74.7% | 1027 | 60.1% | 0.599 | 0.790 / 0.857 | 0.714 / 0.790 | 0.790 / 0.844 |
| 42 | 78.6% / 80.9% | 57.6% / 74.3% | 1009 | 58.4% | 0.643 | 0.780 / 0.852 | 0.681 / 0.758 | 0.753 / 0.843 |

The true modulation depths are 0.780 and 0.860. Both estimators were matched independently to truth within 250 nm in XYZ. The photon comparison uses every exposure within 550 nm of true focus for the bead IDs common to both fits. Relative RMS is the norm of the web-minus-Python difference divided by the norm of the Python intensities. The image-power depth is estimated directly on the camera data for a uniformly random gel.

With positions, drift, brightness priors, shared background and pupil coefficients fixed, the native intensity solves differ by 0.26% and 0.24% on the three focus stops tested per scan. The individually fitted scenes can differ in candidate count, position, drift, background and intensity priors. The browser continues to propose candidates from illumination sidebands and uses its own joint optimizer.

Reproduce the independent photon comparison with the saved movie, Python joint-fit and browser download directories:

    python compare_paired_flux.py --cases runs/gel-pattern --joints runs/gel-joint --web runs/web --out paired-photons.json

On Windows the parity runner discovers the CUDA device LUID at launch, passes it to Edge, and checks that WebGPU selected NVIDIA before dispatching the fit.
