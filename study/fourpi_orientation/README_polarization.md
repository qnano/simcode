# 4Pi orientation and detection polarisation (private, simcode-dev)

Moved out of torch-psf, which is public: the qnano1 branches fourpi-orientation (f4e628c, a96a009, 2164d61) and
fourpi-polarization (7dd8ad2). Everything here works against unmodified public torch-psf (tested on master b4cb41f).
Scripts only: results, figures and data stay out of git.

Paths are relative to the simcode-dev root.

## Library

- `simcode/psf/fourpi_polarization.py`: `PolarizedFourPiPSF`, a subclass of torch_psf's `FourPiPSF`. Its optional
  detection polarisation model (`FourPiPolarization`: analyser rotation delta plus a retarder per arm) replaces
  `FourPiPSF.set_polarization` from 7dd8ad2.
  - On the real NPC_pol state it renders bit-identically to 7dd8ad2, on both channel paths.
  - State: `FourPiPSF.state()` plus a `polarization` entry. There is no psf.zip format bump: public torch-psf would
    load such a zip as a plain FourPiPSF, so polarised PSFs stay SIMCODE state JSON.
- `simcode_psf_fourpi_dispatch.patch`: a 4-line change to `fourpi_psf` in `simcode/psf/__init__.py`. A state with a
  `polarization` entry then builds a `PolarizedFourPiPSF`, so the solve, fourpi_knots and run_variant pick it up with
  public torch-psf (instead of PYTHONPATH=~/tpsf-pol). Apply with `patch -p1 < simcode_psf_fourpi_dispatch.patch`.
- `tests/test_fourpi_polarization.py`: 8 tests. They check that:
  - with no model it renders as FourPiPSF, and a zero model equals the default;
  - both channel paths agree;
  - it equals an explicit Jones calculation (mirror y and x);
  - the state round-trips and the `fourpi_psf` dispatch works (this test needs the patch);
  - spline export inherits the model, and gradients reach its parameters.

## study/fourpi_orientation/

- `fourpi_crlb.py`: CRLB of dipole orientation (g, theta, phi) in 4Pi-SIMFLUX, NPC setup.
- `fourpi_bead_control.py`: bead control with a free bead emission tensor. Any g it finds is PSF-model mismatch (the
  floor for an orientation fit).
- `fourpi_analyser_control.py`: control with rotated polarisation analysers.
- `fourpi_jones.py`: Jones-matrix polarisation model of the detection, fitted on the bead z-stack, with a held-out
  check (even planes fit, odd planes scored). It patches `_forward_ref` itself.
- `fourpi_pol_refit.py`: refits the bead calibration with `PolarizedFourPiPSF` and writes `<cell>_pol.json`. This is
  the NPC_pol state used by simcode2's fourpi_pol runs.

## study/fourpi_orientation/pilot/

Orientation pilot on NPC file 010, qnano1, 2026-11-20/21.

- `build_spline.py`: dipole-resolved 4Pi spline of a state (6 dipole responses per phase component and channel). It
  checks that the isotropic contraction equals SIMCODE's own table.
- `events.py`: links table rows into binding events (≥5 windows) and re-cuts their raw patches with the production
  front end.
- `fit.py`: per-event emission-tensor fit (u, g) with per-window x, y, z, F and bg. It also fits an isotropic model and
  a simulated isotropic control. Runs on CPU or GPU (`--device`, `--mem-frac`, `--skip-events` to resume).
- `rings.py`: in-plane dipole angle relative to the local NPC ring (radial vs tangential), using simcode2's pore
  recipe, plus the camera-frame angle distribution.

Pilot result, 800 events: the fitted g is model mismatch, not orientation.
- Polarisation PSF: g median 0.12. Simulated isotropic emitters give 0.013; the bead floor is 0.06–0.08.
- Angle to the pores is uniform (mean 43°; uniform is 45°).
- Camera-frame in-plane angles cluster at 105–120°.
- Production PSF: g 0.40, almost all in-plane, locked to two camera directions.
