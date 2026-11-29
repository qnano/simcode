"""Explicit physical MAP position solvers (SIMCODE v2).

  widefield.py         Widefield SIMFLUX multi-start fringe + kinetics LM position solver & z-conditioning
  fourpi.py            4Pi-SIMFLUX / plain 4Pi 3D position solver + read-out window functions
  pattern.py           Pattern illumination, kinetics, fringe shifts, and 2D P-spline relmap helpers
  brightness_noise.py  PIT-based multiplicative brightness-noise c (and covariance scale) estimator
"""
__all__ = [
    'solve_emitters', 'fringe_posterior', 'pattern_solve_all', 'model_average',
    'solve_cal', 'pattern_cal', 'brightness_noise', 'z_given_xy', 'z_columns',
    'FourPiSolve',
]


def __getattr__(name):
    if name == 'FourPiSolve':
        from . import fourpi
        return fourpi.FourPiSolve
    if name in __all__:
        from . import widefield
        return getattr(widefield, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
