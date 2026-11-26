# V1 review follow-ups

| Item | Work remaining | Evidence needed for a decision |
|---|---|---|
| 9 | Fit the brightness-noise calibration with the position-conditioned residual and Jacobian used by the solve. | Recover known scale and noise on synthetic rows with nonzero coupling. V1 has zero coupling, so a V1-only fit cannot validate this change. |
| 11 | Apply lateral sigma calibration to solve-training priors while preserving C's raw features. | Compare against production on the complete candidate pool, including neighbors below the joint threshold. The pilot used z-only calibration. |
| 13 | Verify the identity of B's frozen A and template PSF, handle an explicit bf16 model kwarg, and supply or reject per-angle B templates. | Exercise relocated bundles, differing calibrations and movie frame angles. Recording dependency hashes provides provenance but does not enforce compatibility. |
| 14 | Make layout explicit at decoding and target assembly, including 2D and three-frame intensity models. Set and persist the six-frame trainer's intended window. | Test both meanings of a 17-channel output and the stored metadata of older exports before changing inference. |
| 19 | Check the detected-photon modulation model against angle- and height-dependent PSF masses. | Use the actual calibration and compare unconditional errors on paired matched rows as well as conditional NLL. |
| 20 | Differentiate along the common time-shift direction at minimum duration and account for moving position bounds. | Compare constrained finite differences on selected active modes. A projected Newton step addresses feasibility but leaves the active-set derivative approximation in place. |
| 21 | Test whether covariance scaling transfers between pass-1 and pass-2 readouts. | Measure PIT separately per readout and repeat on held-out crowded rows before changing the scaling policy. |
| 22 | Bound design-matrix memory on dense production crops. | Profile representative densities, then verify intensity and covariance equivalence with window grouping or pixel-block accumulation. Preserve joint neighbors and the shared polynomial fit. |

For alternate-front uncertainty calibration, the six per-frame marginal SDs now follow the returned Cholesky factor. A calibration file format that identifies the readout to which an explicit intensity SD multiplier belongs remains a separate change.
