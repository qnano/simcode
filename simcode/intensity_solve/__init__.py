"""Joint multi-emitter per-frame intensity solve (SIMCODE v2).

  widefield.py     JointLearnedNet (widefield SIMFLUX excess-variance joint intensity solve)
  fourpi.py        JointFourPi (4Pi-SIMFLUX / plain 4Pi joint intensity solve)
  irls.py          JointIntensityFit (pass-0 physics IRLS fitter + NNLS)
  sparse_gram.py   Sparse-patch normal equations for large windows
  templates.py     PSFTemplate, detector feature maps, calibrated rows, row matching, Gaussian NLL
  train.py         Widefield intensity-solve trainer
  train_fourpi.py  4Pi intensity-solve trainer
"""
__all__ = ['JointLearnedNet', 'JointFourPi', 'JointIntensityFit', 'sanitize_bgA', 'jsolve_loss', 'fourpi_jsolve_loss']


def __getattr__(name):
    if name in ('JointLearnedNet', 'sanitize_bgA', 'jsolve_loss'):
        from . import widefield
        return getattr(widefield, name)
    if name in ('JointFourPi', 'fourpi_jsolve_loss'):
        from . import fourpi
        return getattr(fourpi, name)
    if name == 'JointIntensityFit':
        from . import irls
        return irls.JointIntensityFit
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
