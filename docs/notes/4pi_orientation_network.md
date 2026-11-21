# 4Pi-SIMCODE orientation: plan for later (user decision 2026-11-22)

Private (simcode-dev only; never jcnossen/simcode or qnano/simcode).

## Decision
- The post-hoc approach (a separate per-event pixel MLE with the polarised dipole PSF, run after SIMCODE on image patches)
  is dropped. Its outputs were deleted. It was a side hack, not part of the method.
- Orientation is to be built INTO the 4Pi-SIMCODE network: the network outputs it per localization, like x, y, z.

## What the network must output (per localization = one candidate in one 6-frame window)
- anisotropy g (0 = freely rotating / isotropic, 1 = fixed dipole),
- polar angle theta and in-plane angle phi of the dipole axis,
- their uncertainties, preferably as a covariance (g, theta, phi, or an equivalent smooth parametrisation such as the
  traceless second-moment tensor of the dipole, which avoids angle wrap-around; convert to g / theta / phi + covariance
  for the output tables).
- Keep it per WINDOW: no pooling over frames / binding events inside the network. Linking localizations of the same
  binding event and combining their orientations (inverse-covariance weighting, per event or per pore) is a separate
  analysis step afterwards.

## Training / physics
- Training simulations with random dipole orientations and a range of g (rotating to fixed), rendered with the
  polarisation detection model (NPC_pol / MT_pol: analyser rotation + retarders, p/s channels) and polarised SIM
  excitation (photoselection).
- Orientation information comes mainly from the p/s polarisation split, some from the 4Pi interference per channel,
  little from the SIM excitation (0-25 %).
- Gate on simulations: orientation error vs the orientation CRLB per photon bin, g bias for isotropic emitters
  (the isotropic control must give g ~ 0), calibration of the predicted covariance (z-scores ~ 1).

## Known issues from the dropped pilot (to check with the network version)
- With the current detection model there was a residual systematic anisotropy of ~0.1 that follows the camera frame /
  field position (smooth gradient of phi across the field), i.e. a remaining PSF / polarisation-model error, possibly
  field dependent. The network version needs a PSF model without this systematic (or a field-dependent polarisation
  term), checked on beads (bead floor g ~0.06-0.08).
- Nanobody + DNA-imager labelling may be too flexible for strong anisotropy; a rigid label is the decisive test sample.
