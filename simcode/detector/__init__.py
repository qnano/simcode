"""SIMCODE detection network (DetectorNet / DetectorLoss) and candidate extraction.

Shared per-frame U-Net -> combiner U-Net over a T-frame window -> grouped 1x1 output heads
predicting per-pixel detection probability p, 3D coordinates (x, y, z), background, and window
photons N with per-parameter uncertainties, trained with a Gaussian mixture model loss (GMMLoss).
"""
from .gmm_loss import GMMLoss
from .model import DetectorNet, DetectorLoss, build_targets
from .unet import UNet

__all__ = ['GMMLoss', 'DetectorNet', 'DetectorLoss', 'UNet', 'build_targets']
