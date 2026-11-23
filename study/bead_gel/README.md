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
