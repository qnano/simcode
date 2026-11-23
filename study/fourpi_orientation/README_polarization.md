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

Per-window inference and training are described in [the orientation network notes](../../docs/notes/4pi_orientation_network.md).
