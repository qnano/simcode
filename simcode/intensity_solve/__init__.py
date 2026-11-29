"""Joint multi-emitter per-frame intensity solve (SIMCODE v2).

  widefield.py     JointIntensitySolve (widefield SIMFLUX excess-variance joint intensity solve)
  fourpi.py        FourPiJointIntensitySolve (4Pi-SIMFLUX / plain 4Pi joint intensity solve)
  irls.py          JointIntensityFit (pass-0 physics IRLS fitter + NNLS)
  sparse_gram.py   Sparse-patch normal equations for large windows
  templates.py     PSFTemplate, detector feature maps, calibrated rows, row matching, Gaussian NLL
  train.py         Widefield intensity-solve trainer
  train_fourpi.py  4Pi intensity-solve trainer
"""
__all__ = ['JointIntensitySolve', 'FourPiJointIntensitySolve', 'JointIntensityFit',
           'sanitize_bgA', 'intensity_solve_loss', 'fourpi_intensity_solve_loss']


def __getattr__(name):
    if name in ('JointIntensitySolve', 'sanitize_bgA', 'intensity_solve_loss'):
        from . import widefield
        return getattr(widefield, name)
    if name in ('FourPiJointIntensitySolve', 'fourpi_intensity_solve_loss'):
        from . import fourpi
        return getattr(fourpi, name)
    if name == 'JointIntensityFit':
        from . import irls
        return irls.JointIntensityFit
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
