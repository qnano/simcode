# One projected Newton step in solve-training

For these simulations the step matters for the cost of individual modes and for gradient checks on the smooth problem. The largest change in posterior position was 0.123 nm. Kinetic mode selection still limits agreement with finite differences. The option is `exact_step: true` with `value: "solve"` in the fine-tune JSON. The default is off.

## Method

PyTorch 2.5.1, CPU, one Torch thread. Both panels used `tests/test_diff_solve.py::rows(n=48, seed=3, coupling=False)`, six-frame intensities, full Cholesky factors, zero intensity-position coupling (as in V1), the default fringe starts and LM30. The first panel averaged the kinetic and non-kinetic fits at brightness noise 0.10. The second used only the non-kinetic fit at noise 0.04. Inputs were promoted to float64 for the differentiable layer. The production LM search runs in float32. Each retained mode had one opportunity for a cost-decreasing, projected exact-Hessian update, using the existing active-set and backtracking rules.

## Posterior position and mode cost

Position statistics use 108.33 nm/px. Entries are median / p90 / max. Cost reduction is the old exact cost minus the new exact cost on the same retained modes, before the model penalty.

| Panel | Absolute dx (nm) | Absolute dy (nm) | Absolute dz (nm) | Cost reduction | Mean cost reduction |
|---|---|---|---|---|---:|
| Kinetic average, 864 modes | .0202 / .0515 / .1232 | .0161 / .0461 / .0824 | 0 / 0 / 0 | .1129 / 3.7541 / 185.8580 | 1.5277 |
| Non-kinetic, 432 modes | .0055 / .0157 / .0279 | .0050 / .0180 / .0368 | 0 / 0 / 0 | .00290 / .02728 / 4.30365 | .04903 |

The solve has two spatial coordinates. The V1 export has zero z-xy coupling, so its conditioned z equals its input z in both arms. The dz values follow exactly from that contract.

## Gradients and finite differences

The loss was the mean posterior position NLL with target `r0 + (0.04, -0.03)` px. For covariance, the differentiated output of C was the lower triangular factor L. Cosine and norm ratio compare flattened gradients after versus before the step.

| Panel | I cosine | I norm ratio | L cosine | L norm ratio |
|---|---:|---:|---:|---:|
| Kinetic average | .999821 | .981740 | .999668 | 1.009518 |
| Non-kinetic | .999998 | .997508 | .999997 | .999238 |

Central differences repeated the complete LM search, deduplication and posterior average at both perturbations. Directions were independent standard normal draws from a CPU float64 generator seeded with 21, I first, then L with the upper triangle zeroed. Two perturbation sizes expose sensitivity to mode selection and float32 LM stopping. Each cell lists implicit directional derivative / finite difference at 0.05 / finite difference at 0.10.

| Panel and output | LM30 | LM30 plus one step |
|---|---|---|
| Kinetic average, I | .08077 / .08469 / .26568 | .07991 / .08112 / .26947 |
| Kinetic average, L | -.28174 / -.64961 / -.46739 | -.29386 / -.67103 / -.48254 |
| Non-kinetic, I | -.07304 / -.04168 / -.08158 | -.07226 / -.07227 / -.07225 |
| Non-kinetic, L | .18141 / .23743 / .17999 | .18344 / .18327 / .18311 |

## Wall time per call

Median of eight timed calls per arm after a warm-up, alternating execution order. Times include LM search, differentiable posterior, loss and backward to both I and L for all 48 rows. The kinetic average took 1.093 s without and 1.366 s with the step (+25%). The non-kinetic panel took 0.409 s and 0.570 s (+39%). These are CPU timings of synthetic batches. No trained checkpoint or measured microscopy data entered the comparison.
