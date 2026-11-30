"""Physics-only joint multi-emitter per-frame intensity solve (SIMCODE v2, 0 learned parameters).

  widefield.py    JointIntensitySolve (widefield SIMFLUX: pass-0 IRLS + empirical-Bayes residual WLS + sandwich variance)
  fourpi.py       FourPiJointIntensitySolve (4Pi-SIMFLUX / plain 4Pi: same 0-parameter residual WLS + sandwich covariance)
  irls.py         JointIntensityFit (pass-0 physics IRLS fitter + NNLS)
  sparse_gram.py  Sparse-patch normal equations for large windows
  templates.py    PSFTemplate, detector feature maps, calibrated rows, row matching, Gaussian NLL
"""
__all__ = ['JointIntensitySolve', 'FourPiJointIntensitySolve', 'JointIntensityFit',
           'sanitize_bgA', 'residual_excess_variance']


def __getattr__(name):
    if name in ('JointIntensitySolve', 'sanitize_bgA', 'residual_excess_variance'):
        from . import widefield
        return getattr(widefield, name)
    if name == 'FourPiJointIntensitySolve':
        from . import fourpi
        return fourpi.FourPiJointIntensitySolve
    if name == 'JointIntensityFit':
        from . import irls
        return irls.JointIntensityFit
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
