# 4Pi-SIMCODE orientation: per-window orientation network

Private (simcode-dev only; never jcnossen/simcode or qnano/simcode).

## Train and use the orientation readout

Start from a trained six-frame FourPiEmitterNet localization checkpoint and a polarized calibration JSON for that acquisition. This command trains the orientation module on simulated camera patches and saves it together with the existing localization weights.

    python -m simcode.training.fourpi_orientation --init path/to/emitter.pt --psf path/to/NPC_pol.json --out runs/4pi_orientation

Set `fourpi.emitter` in the processing config to `runs/4pi_orientation/final.pt`. Each retained localization receives one prediction from its four-channel, six-frame patch. Earlier checkpoints keep their existing output columns.

The head predicts an antipodally symmetric emission tensor and a Gaussian uncertainty in its five independent entries (xx, yy, xy, xz, yz). The localization table contains `g`, `theta`, `phi`, `orientation_cov` (3 by 3, in that order), `orientation_moments` and `orientation_moment_cov`. Angles are in radians in camera coordinates, with the dipole axis represented on the upper hemisphere. Angular covariance uses a local linear approximation. Near isotropy or a pole, use the moment covariance for analysis.

Training simulates polarized detection, two orthogonally polarized excitation directions, partial-window emission, other emitters and camera noise. The validation gates below are pending. There are no trained orientation weights in the repository.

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
