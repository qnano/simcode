"""v1net: the SIMFLUX preprint (v1) localisation network, ported as a plain-SMLM network.

Credit: the architecture, the GMM loss and the training recipe are those of the preprint code `smlmtorch`
(smlmtorch/nn/{sf_model,localization_model,unet,gmm_loss,model_trainer}.py, scripts/sf_model_train.py and the trained configs
scripts/models/sf_conv_g1.3_tio2_L48 (2D) / sf_conv_3D_tio2_L48 (3D)); unet.py and gmm_loss.py are verbatim copies.

Differences from the original SFLocalizationModel (everything else is kept):
  * no intensity U-Net, no intensity outputs, no IE features (unet_intensity_features, num_intensities outputs, ie_input_features);
  * the per-window photons N of the centre frame are an ordinary output of the main head, next to x, y, z, bg and p;
  * the model is fed a short window (default 3 frames); every frame goes through the SHARED per-frame U-Net, the combiner U-Net
    sees the concatenated per-frame features and yields ONE set of outputs for the centre frame.
Outputs per pixel (x, y, z, bg, N): p, mean, sigma, exactly the GMM parametrisation of the preprint.
"""
from .gmm_loss import GMMLoss
from .model import V1Net, V1NetLoss, build_targets

__all__ = ['GMMLoss', 'V1Net', 'V1NetLoss', 'build_targets']

# training on the SIM scenes (m1809): simcode.v1net.sim6, simcode.v1net.train6 (the detection network), train_jlearn (the joint intensity
# solve); bn_recal, sigma_scale; 4Pi: sim4pi, train_jsolve4pi
