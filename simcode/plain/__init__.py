"""Plain SMLM scenes of SIMCODE (no illumination pattern): the scene simulator and config of the plain-SMLM detection network
(simcode.v1net.train on simulate.live.Live) and the plain PSF files.

  psf.py       measured spline-table PSFs (knot tables) -> torch-psf psf.zip with the camera block; load_psf
  config.py    the plain config (DEFAULTS, load, sim_kw)
  simulate.py  PlainSim: blinking emitters, filaments, PSF bank + blur jitter, structured background, EMCCD camera; make_sim
  movie.py     reader of multi-file OME TIFF stacks with uneven page offsets
The first design's plain detector + emitter trainer and runner were removed (docs/DESIGN_HISTORY.md)."""
