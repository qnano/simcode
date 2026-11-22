"""Plain SMLM mode of SIMCODE (no illumination pattern, no pattern estimation, no pattern solve): the detector and the emitter
network on windows of 3 frames [t-1, t, t+1], one localization set per frame t (docs/USAGE.md "Plain SMLM").

  psf.py       measured spline-table PSFs (knot tables) -> torch-psf psf.zip with the camera block; load_psf
  config.py    the plain config (DEFAULTS, load, sim_kw)
  simulate.py  PlainSim: blinking emitters, filaments, PSF bank + blur jitter, structured background, EMCCD camera
  train.py     scene and model recipes for simcode.training (python -m simcode.plain.train detector | emitter)
  run.py       processing of a movie (python -m simcode.plain.run) -> locs_plain.hdf5 (Dataset format, per-frame rows)
  movie.py     reader of multi-file OME TIFF stacks with uneven page offsets
Imports from the rest of SIMCODE: detector.model / select / train.loss_of, emitter.model, simulate.targets, layers, psf, dataset."""
