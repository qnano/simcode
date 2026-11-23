# Polarisation model as a torch-psf model extension (update of 9dbbac9)

These files go on simcode-dev branch 4pi-orientation, on top of 9dbbac9. They make the polarisation model the extension
`simcode.fourpi_polarization` (version 1) of torch-psf's format 0.7 model extensions: torch-psf branch psf-extensions
72eb6ad, not on master yet.

- `simcode/psf/fourpi_polarization.py`: replaces the 9dbbac9 version.
  - **With the torch-psf hook** (FourPiPSF.channel_field_weights):
    - the model is a FourPiPolarization attached as `psf.detection`;
    - it registers itself as an extension when imported;
    - states store it as an `extensions` entry;
    - psf.zip files are 0.7.0, and public torch-psf refuses them (ExtensionError) instead of dropping the model.
  - **Without the hook** (torch-psf master b4cb41f, SIMCODE's pin 272eb24): the earlier override path, unchanged.
  - `PolarizedFourPiPSF` stays for compatibility (.set_polarization, .polarization) and reads states that still have
    the 'polarization' key, e.g. NPC_pol.json.
- `simcode_psf_extension.patch` (against 9dbbac9 `simcode/psf/__init__.py`):
  - imports fourpi_polarization at the end of the module, so `import simcode.psf` registers the extension;
  - `fourpi_psf` uses PolarizedFourPiPSF only for states with the earlier 'polarization' key.
  - Apply with `patch -p1`.
- `tests/test_fourpi_polarization.py`: replaces the 9dbbac9 tests (12 tests, cpu + cuda when available). Results:
  - psf-extensions 72eb6ad (hook): 12 passed;
  - b4cb41f and 272eb24 (no hook): 11 passed, 1 skipped (the psf.zip test needs the hook).
- Optional, so that PSF.load finds the extension without importing simcode first, in pyproject.toml:

  ```toml
  [project.entry-points."torch_psf.extensions"]
  "simcode.fourpi_polarization" = "simcode.psf.fourpi_polarization:load"
  ```

  This only takes effect for an installed simcode (pip install -e .).

Check on the real NPC_pol state: the renders are bit-identical (max difference 0.0) on both channel paths for three
cases:
- 9dbbac9 on torch-psf master;
- this version on psf-extensions;
- the state written by this version, read back by a plain FourPiPSF through the extension.
