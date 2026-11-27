# 4Pi-SIMCODE on the final SIMCODE design (DESIGN_4PI_v2, 2026-11-27)

Replaces the Codex note `~/simcode2/out/4pi_design_laptop/DESIGN_4PI.md` (2026-11-25, not approved). Status: **proposal,
implemented behind a switch; long trainings not started**. Machine qnano1, clone `~/simcode2/out/code/run_4pi_final`
(from simcode-dev master 14d9f45e). The private 4Pi polarisation PSF stays in the private repository.

The widefield reference is `design/pdf/simcode_dataflow_2026-11-26.tex` plus the final m1809 chain
(`final_runs/m1809/{det,jsolve}.json`, `gmmcov/m1809/RESULT.md`): detection network -> offset-aware merge -> joint intensity
solve with learned weights -> pattern estimation -> pattern-aware position solve. The 4Pi chain keeps that order. The
pattern-aware position solve is the existing explicit 4Pi solve (`FourPiSolve`) with its pattern, 4Pi phase field, kinetics and
residual background. The new parts are the detection network and the joint intensity solve in front of it.

```
raw 6-frame window (4 channel crops, ADU -> e)
 -> registered channel sum per frame [6, H, W]  (option: 24 registered planes)
 -> detection network (V1Net, window 6, bg_frames 6, diagonal covariance, BN-recalibrated)
 -> offset-aware merge (decode_rules 'merge', infer.DEFAULT_RULE_KW); z-only sigma calibration of sz
 -> native channel geometry: per detection and channel the 15x15 patch centre and sub-pixel rest (as ChannelFront.patches)
 -> joint intensity solve (local joint weighted LS per detection, K = 7 basis coefficients per frame and channel)
 -> Y [n,6,4,7], per-frame windows W [n,6,4,7,15,15], Wsum, 7x7 Cholesky blocks Lb [n,6,4,7,7]
 -> pattern (per file) -> 4Pi phase field (per file) -> FourPiSolve (on / kinetics; residual background) -> table
```

## 1. Detection network

* **Input.** The default is the registered 4-channel sum of each frame, `[B, 6, H, W]`, which is the det4pi_pol input and the
  widefield V1Net layout: `V1Net(window=6, bg_frames=6)`. In the sum the 4Pi interference largely cancels. The network sees the
  incoherent (astigmatic) image and returns coarse z with sz. That is what the solve needs, because the fine z comes from the
  4Pi phase and the per-file phase field is unknown to a per-window network. The option `input: stacked` gives the 24
  registered channel planes (`V1Net(window=24, bg_frames=24)`, one background map per frame and channel). It is kept for an
  ablation, for example close pairs at different 4Pi phases. It is not the default: it has 4x the shared-U-Net work, and the
  extra phase information cannot be used without the field.
* **Outputs and loss** are those of the final widefield network: p, x, y, z, N with diagonal sigmas, six per-frame background
  maps (least-squares head, weight 340), count term 0.01, Lion 1e-4, halving every 30k. Labels are **detected photons**: the
  photons rendered into the four channel crops (`gt['T']`, the 17x17 render support), summed over frames and channels. The
  label cut is 150 detected photons per window and at least one frame of on-time (sum q >= 1). The background target is the
  registered sum of the true per-channel background maps of each frame.
* **BN recalibration** after training (`simcode.v1net.bn_recal`, 256 fresh batches, mix 4, seed 91170001), on the 4Pi scenes.
* **Coarse z / z-only calibration.** sz is rescaled per N-hat bin by the 68.27 % quantile of |e/sz| on held-out 4Pi scenes
  (`sigma_scale` with the 4Pi scene source, true z inside the training range, p >= 0.63). x and y stay raw, as in widefield.
  The calibrated (dxy, z, log s) are the prior of FourPiSolve, which starts at z_prior + (-0.5, 0, 0.5) periods.

## 2. Training scenes (one wide preset)

`simcode.v1net.sim4pi.Sim4Pi6` uses the full-scene multichannel simulator (`MultiChannelAcquisitionSim`). Each channel is
rendered in its own crop coordinates through the cell's registration map, and the registered sum uses the nominal map, as
the front end does. All variations are drawn in every batch, so the BN statistics see all of them. There are no preset
batches.

| item | wide preset (`4pi_wide.json`) | source / reason |
|---|---|---|
| density | log-uniform 0.03-0.8 ON emitters / um^2 / frame | densest measured NPC tile (2 x 2 um, v5 candidates, time average) is 0.62 / um^2 / window (file 002), typically 0.3; per-window p99.9 about 1.9. The upper end covers about 2x the densest tile. |
| scene kinds | uniform, filaments, NPC rings (8 corners, two rings 50 nm apart), close pairs | simulator mix |
| brightness | F log-normal, median 450 e/frame, sd log 0.6, clipped to 60-6000 | det4pi_pol; real good localizations have a median of 1650-2080 detected e / window |
| z | uniform -0.5..0.5 um (LUT +-0.6) | real p2-p98 is -0.41..+0.50 um before drift removal |
| background | measured per-channel levels (NPC 0.41/0.93/0.51/1.15, MT) x log-uniform 0.5-2, +-30 % structure, 5 % per-frame fluctuation | simulator |
| PSF | bank of 6: fitted NPC_pol + perturbations (blur, Noll 6, inter-arm phase, tau, coherence gamma x U(0.75, 1.4)) | gamma range widened from 1.1 to 1.4 because the real fringe contrast is 1.3x the model (coh 1.3) |
| pattern / 4Pi | k +-0.3 %, steps 120 deg +-3, phase uniform, depth 0.6-0.95; phase field +-60 deg + uniform offset; delta -16..-8 deg | simulator (real delta -13.9 deg) |
| registration error | shift sd 0.05 px, linear sd 0.02 per scene and channel | robustness to the per-file map error |
| cells | MT and NPC maps / crops | geometry variation |

The joint intensity solve trains on the same scenes, run through the frozen detection network.

## 3. Joint intensity solve (4Pi)

### 3.1 The read-out basis and the information argument

FourPiSolve models every read-out as linear in the pixels: E[Y_tck] = N_t sum_px W_tck(px) g_c(px; x, y, z, Phi) (+ b_c Wsum).
Any linear estimator whose actual windows are passed in `W` is therefore modelled exactly. The coefficients of a weighted-LS
fit are such an estimator. With templates B and weights V: a-hat = (B^T V B)^-1 B^T V y, so W_eff = (B^T V B)^-1 B^T V. The
joint solve can therefore feed FourPiSolve unchanged, whatever its learned weights are, provided its *effective windows* are
exported. The response to the target's own templates is the identity by construction, so the learned weights cannot shrink
the signal. They can only trade variance against leakage from neighbours and background, as in widefield.

Which templates? `analysis/fourpi_final/info_basis.py` computes the Fisher information of the 4Pi-SIMFLUX on-through model
(x, y, z, F, b_c) for the NPC_pol PSF at 2700 e per window, NPC backgrounds, z = -0.4..0.4 and four 4Pi phases. It compares
all pixels with K read-outs per (frame, channel), placed at a prior p0 that is exact or off by (0.2 px, 50 nm) or
(0.3 px, 100 nm). Ratio = CRLB(read-outs) / CRLB(pixels); mean (max) over z and phase, coh 1.0 (coh 1.3 is the same within
0.01):

| read-outs per (t, c) | z, p0 exact | z, p0 off 0.2 px / 50 nm | z, p0 off 0.3 px / 100 nm | x, p0 exact | x, off 0.2 / 50 |
|---|---|---|---|---|---|
| 1: incoherent template | 4.37 (7.90) | 3.72 (6.48) | 3.10 (4.98) | 1.10 | 1.13 |
| 3: inc, cr, ci | 1.042 (1.056) | 1.088 (1.109) | 1.137 (1.215) | 1.08 | 1.09 |
| 4: v10 canonical mf, cr, ci, flat | 1.024 (1.046) | 1.057 (1.102) | 1.099 (1.171) | 1.08 | 1.09 |
| 4: inc, cr, ci, flat | 1.022 (1.045) | 1.061 (1.093) | 1.107 (1.189) | 1.08 | 1.09 |
| 5: + dz, flat | 1.003 (1.006) | 1.040 (1.059) | 1.085 (1.137) | 1.08 | 1.08 |
| 6: + dx, dy, dz | 1.026 (1.033) | 1.056 (1.085) | 1.082 (1.143) | 1.010 | 1.013 |
| **7: inc, cr, ci, dx, dy, dz, flat** | **1.003 (1.005)** | **1.031 (1.054)** | **1.063 (1.118)** | **1.010** | **1.012** |

Conclusions:

1. One read-out per (frame, channel) loses 3-8x in z, which confirms the earlier check. The quadratures (cr, ci) carry the
   fine z, because the fringe rotation stays in span{cr, ci}.
2. The v10 canonical set (mf, cr, ci, flat) loses 2-17 % in z and 8-13 % in **x**. In 4Pi-SIMFLUX the lateral precision is
   what the FRC measures, so this loss matters.
3. **Proposal (better than the four basis templates of the request):** K = 7 per (frame, channel). The target templates are
   the unit-sum incoherent PSF, the two interference quadratures, and the x, y, z derivatives of the incoherent PSF, all at
   the detection network's position and coarse z. The 'flat' read-out is the fitted local constant background of the patch.
   This set reaches the pixel CRLB to 0.3 % (z) / 1 % (x) at the true position, and loses at most 5 % (z) / 1.2 % (x) at
   realistic prior errors. 'flat' is not a separate template: in a fit with an affine background, a flat template is
   collinear with the constant term. Its coefficient is the local background estimate, which informs FourPiSolve's residual
   background b_c (Wsum = 0 for the six target rows, 1 for the flat row).
   Cost: 168 observations per candidate instead of 96, with 7x7 blocks (FourPiSolve is O(K^2)). The basis is a model option
   (`basis`), so 'inc, cr, ci, flat' (K = 4, v10-compatible) stays selectable.

The read-out-0 scale is v10-compatible. The incoherent template has unit sum on the patch, so Y[..., 0] is the incoherent
photons of the channel patch: E = N_t sum_patch inc_c, as for v10's mf. The photon cut, pattern seeds, phase-field seeds and
the kinetics start (`/0.85`) stay as they are.

### 3.2 Local joint solve (instead of one field-wide system)

For each detection j (the target) and channel c, the data are its native 15x15 patch at the mapped centre (`ChannelFront.patches`
geometry). The design columns per frame t are:

* the target's 6 templates at (dxy + doff_c, z), evaluated from the 4Pi LUT exactly like FourPiSolve's window path;
* {inc, cr, ci} of up to M = 6 neighbouring detections of the same window (p >= p_nb = 0.3) whose channel patch overlaps.
  Each is evaluated on its own 15x15 grid and shifted by the integer centre difference;
* an affine background (1, x, y) on the patch.

Data minus the learned background (below) are fitted by weighted LS with soft-free Cholesky, as `spd_solve` in widefield.
Only the target's coefficients are kept, so every detection has its own small system (6 + 3M + 3 <= 27 unknowns on 225 px).

Why local instead of one field-wide system:

* The effective windows live on the target's 15x15 patch, the support of FourPiSolve's LUT windows. (A field-wide system is
  also exact for the target's model image, because its stamp is that patch. Its windows extend over the neighbours' pixels,
  though, and are cut to the patch for FourPiSolve. The cut is harmless only to the extent that the true PSF tails beyond 15
  px are negligible, the same assumption as here.)
* Neighbours are still handled jointly (their templates are nuisance columns). The loss is that a neighbour's coefficients
  are estimated from the overlap pixels only, rather than from its whole stamp.
* It batches over candidates, fits the existing per-candidate pipeline (patches in host RAM; phases C and D re-solve from
  stored patches), and needs no tiling of the native channel crops.
* The pass-2 option (`refine`: re-place the windows at the solved position) remains possible, because the solve is
  recomputed from stored patches.

The 4 coherent channels are independent given the emitter. Frames are independent too. So the 24 (t, c) blocks have no
cross-covariance for fixed weights, which is exactly FourPiSolve's block-diagonal interface.

### 3.2b Excitation-angle dependence of the PSF (checked 2026-11-27)

The 4Pi PSF in use (NPC_pol, PolarizedFourPiPSF) has a **detection-side** polarisation model only: a retarder per arm and an
analyser per channel. Its emission dipole tensor is isotropic, because the state has no `psf_dipole_M`. The 4Pi LUT has axes
(phase, channel), with no angle axis. v10pol, FourPiSolve and the multichannel simulator all use one PSF for both SIM angles;
the only per-angle term is the 4Pi phase offset delta_a. The torch-psf FourPiPSF does support an emission-dipole tensor, and
dipole-component spline banks. A per-angle photoselection (the 4Pi analogue of the widefield gamma / zeta per axis) would
therefore be one LUT per SIM angle. No per-angle 4Pi PSF fit exists yet; fitting one is a PSF-fit task for the laptop session.

The code supports per-angle PSFs throughout (off by default; bit-identical when off):

* `JointFourPi.luts_angle`: the templates of every frame come from its excitation angle's LUT. That is still **7 templates per
  (frame, channel)**, now from the per-angle PSF, Tg = 6 template groups.
* `FourPiSolve.luts_angle`: the per-frame window path evaluates each frame's angle LUT.
* `MultiChannelAcquisitionSim(psf_state_angle1=...)` and Sim4Pi6 live key `psf_angle1`: each angle is rendered with its own PSF,
  and the PSF bank applies the same perturbation draws to both angles.

### 3.3 Learned weights and background (as widefield)

* **Pass 0** (no gradient): the fixed-weight fit with Poisson weights 1 / (mu + vread), 3 IRLS iterations, starting from
  V = b0 + vread. It gives mu0, the pass-0 model of each target, and the weighted residual.
* **Background start b0_tc**: the detection network's per-frame maps, warped into channel c's crop coordinates (forward
  registration map, bilinear), times the channel share s_tc. s_tc is the median of frame (t, c) divided by the sum over
  channels of the medians. With `input: stacked` the start is the per-(t, c) map itself. The affine terms of the fit absorb
  share errors.
* **Weight / background network** (dense, on the native channel fields; channels as batch with a channel embedding).
  Inputs: the 6 frames, b0, the pass-0 own-model field (sum over targets), and the weighted residual. Output: per pixel,
  per frame and per channel the log-weights m (clamped to +-1.5 = `logw_clamp`) and the background correction eta
  (`learn_bg true`): W = exp(m) / (mu0 + vread), b~ = b0 + eta sqrt(b0 + 1). The output layer is zero-initialised, so step 0
  is the Poisson-weighted solve.
* `w_frames`: 'per_frame' (default, as the final widefield solve) or 'shared'. 'shared' is v10pol's frame-symmetric
  principle: one log-weight and background map per channel from frame-mean context. It gives the same effective window for
  every frame, `W [n,4,K,P,P]`, for FourPiSolve's existing frame-shared path. With 'shared', the window of frame t is linear in
  frame t's pixels only, which removes the mechanism by which learned weights compress the SIM modulation. The per-frame
  default relies on the slope term and the anchor instead. Section 3.5 compares the two.
* **Sandwich covariance** per (t, c) block: S = W_eff diag(mu1 + vread) W_eff^T, with mu1 the model after the learned solve.
* **Per-detection covariance head** (patch trunk on the target's 24 frames, the model of the others, the weighted residual and
  its own template; scalars: log diag S, overlap, p, sigmas, z, N). It gives Lb_tc = chol(D S D + 1e-3 diag S), with
  D = diag(exp(a_t + a_ck)), a clamped to [-1, 3] and zero-initialised. There is no rescaling of the coefficients: they are the
  read-outs whose windows FourPiSolve models. A rescaling would also have to rescale W.

### 3.4 Loss (on detections with p >= p_joint matched to labels, Hungarian 1 px / 0.5 um)

* Target Y*_tck = W_eff,tck . mu*_tc: the noiseless own image of the matched emitter in its native patches (scene LUT incl.
  the PSF variant and the true position, phase and per-frame photons) through the actual effective windows. Residual
  r = Y - Y*: it contains noise, neighbour leakage and background error. Neighbours without a label still take flux.
* NLL(r; Lb) / 168, plus the solve anchor `w_solve 1.0` x NLL(r; chol(S) detached) / 168. The anchor keeps the solve itself
  honest under a learned inflation; it is the widefield anchor, here on the coefficients.
* Background term `w_bg 0.1` x mean (b~ - b_true)^2 / (b_true + 1) over all native pixels.
* Fraction-slope term `w_slope 10`, binned on the true window photons (edges 150, 400, 700, 1000, 1500, 2500, 4000; bins with
  >= 20 emitters). It is applied to two fraction families, from n_tc = sum_px of the target's fitted image in the patch, and
  for both the estimate and Y*:
  (a) SIM frame fractions sum_c n_tc / sum_tc n_tc (modulation compression);
  (b) interference-channel fractions n_tc / sum_c n_tc (compression of the 4Pi channel contrast, i.e. of the fine z).
  The mean of (slope - 1)^2 over bins and both families. The local LS is unbiased for in-span signals, so this is a guard.
* Schedule as jsolve_v4b: AdamW 2e-4, wd 1e-4, 500 warm-up, x0.5 every 10k, 40k steps, clip 1, batch 32 x 64^2 (4Pi smoke:
  smaller), seed 20261127. Monitors: low-signal share (sum Y0 / sum Y0* < 0.3), slope per family, z-scores of r under Lb,
  bias vs. the per-(t, c) photon CRLB.

### 3.5 Comparison with the laptop note `DESIGN_4PI_final.md` (2026-11-27, the "component joint solve")

| | laptop: component joint solve | this note |
|---|---|---|
| system | field-wide per (window, channel), 64 px channel tiles + 8 px halo | local per detection (its 15x15 patches), neighbours as nuisance columns |
| read-outs per (t, c) | K = 3: inc, cr, ci (fallback: neighbour / bg subtraction + v10pol's 4 windows) | K = 7: inc, cr, ci, dx, dy, dz + flat (option: any subset, e.g. K = 4) |
| weights | frame-shared per channel, frame-symmetric context | per frame (final widefield); 'shared' option |
| background correction | off at the start, then frame-shared, coarse | per frame, per pixel (final widefield `learn_bg`), anchor + clamp |
| FourPiSolve input | existing frame-shared W path, `W[n,4,3,P,P]` | per-frame `W[n,6,4,7,P,P]`: the same exact-W model in `readout_k` with a frame axis (one branch, no separate model); 'shared' uses the existing 5-D path |
| covariance | sandwich x cs >= 1 | sandwich with learned per-(t, c, k) log-scales in [-1, 3] |
| information term | v10pol's solve-aware loss `L_4pi` | none: with identity response, the anchor's log-det is the information in coefficient space; `L_4pi` can be added |

On K: the information check (section 3.1) puts K = 3 (inc, cr, ci) at **+4-14 % z and +8-14 % x** over the pixel CRLB,
slightly behind even v10's canonical four windows. The laptop note's expectation that K = 3 "should match or beat the previous
design" rested on the old info4pi.py, which was not rerun. K = 7 is within 0.3-6 % (z) and 1-2 % (x). I keep K = 7. The
laptop note's own fallback ("if only the edges fail, first try K = 6: + the shift components") points the same way.

Points adopted from the laptop note:
* the 'shared' weight option (frame-symmetric context) as the ablation of the per-frame default;
* the measured photon-scale conversion check of Y[..., 0] against v10's mf on the same detections (section 5.2);
* monitors: variance inflation S / S_Fisher per channel and read-out, and the mean log-weight on emitter cores against
  background;
* optional `L_4pi` (`emitter/fourpi.solve_loss` with this solve's W and L0) if the paired simulation shows a z-precision loss.

Points not adopted, and why:
* `learn_bg` off at the start. The final widefield design has `learn_bg` true with the anchor and clamp, which removed the
  collapse. The per-frame background start here is the detection network's maps, and the bg term trains the correction.
  `learn_bg false` stays a config option.

## 4. Pipeline integration (`simcode/processing/fourpi.py`)

* New config key `fourpi.front`: `'v10'` (default; the det4pi + FourPiEmitterNet path, bit-identical) or `'joint'`. With
  'joint': `fourpi.detection_network` (folder with v1net.pt / v1net.json / config.resolved.json),
  `fourpi.joint_solve` (jsolve4pi.pt + jsolve4pi.json), `fourpi.sigma_scale` (z-only json),
  `fourpi.p_nb` (0.3), `fourpi.det_p_min` (detections kept, default fourpi.p_min). `fourpi.emitter` is then not required.
  All existing keys and CLIs keep working.
* Phase A per chunk: registered sum -> detection network -> merge -> calibrated rows. Then native centres/doff via the
  registration map, b0 warp, pass 0, the weight/bg network on the chunk's native frames, and the per-target patches (img, b~,
  W; float16 in host RAM, about 3x the v10 patch memory), neighbour indices, and the head's inflation. Phases C and D
  recompute the local solve from the stored patches (`JointFourPi.solve_stored`) and pass Y, Lb, W (per frame), Wsum, sb and
  the prior to FourPiSolve.
* FourPiSolve: per-frame windows `W [n,T,4,K,P,P]` / `Wsum [n,T,4,K]` are accepted next to the frame-shared ones (unchanged
  when 5-D / 3-D). K is taken from Y. dof = T x 4 x K - (8 | 10) as before.
* Per-file in-situ calibrations as in v5: registration map, pattern, phase field, coh (1.3 fixed per acquisition, as v5). No
  network hyperparameter is tuned on NPC results. All 38 NPC files are evaluated (no held-out split: nothing is trained on NPC
  data).

## 5. Evaluation and acceptance

1. **Tests** (`tests/test_fourpi_joint.py`): shapes; FourPiSolve with per-frame windows equals the shared-window path when the
   windows are equal; the switch-off path is unchanged; the joint solve recovers known coefficients and photons on synthetic
   patches, including two overlapping emitters (bias < 0.2 sigma, z-scores ~1); gradients reach the weight / bg / head
   parameters (finite differences on a small case); a tiny synthetic end-to-end run (scene -> detection network -> joint solve
   -> FourPiSolve).
2. **Paired simulation** (`analysis/fourpi_final/paired_sim.py`). The same scene draws (wide preset, plus NPC-like scenes at
   real density) are processed by v5 (det4pi_pol + v10pol) and the new front with identical FourPiSolve settings, first with
   the true pattern / phase field and then with the estimated ones. Reported per bin of z (edges +-0.4 included), brightness and
   nearest-neighbour distance: paired z SD ratio new / v5, lateral RMSE ratio, bias, fringe-hop rate (|z - z_true| > period / 2),
   recall / purity, and z-scores. **Gates:** z SD ratio <= 1.05 in every z bin (95 % bootstrap upper bound <= 1.08), hops <=
   v5 + 0.2 percentage points, lateral RMSE ratio <= 1.03, localizations at the good cut >= 0.97 x v5.
3. **SI simulations** (`analysis/paper/si_4pi*.py` of the v5 run tree, simulated 4Pi movies via `simmovie4pi`) with the new
   front, compared with the v5 SI numbers.
4. **NPC 38-file rerun** with the v5 recipe (`post_w4pi.py` -> `select_curve_npc.py` -> `si_4pi_frc.py compute --only npc`):
   ring z SD (v5 17.13 nm), hops (1.39 %), sustained FRC (10.61 nm), valley/peak (0.554), and good / footprint / validated-range
   localization counts (7.16 M / 5.77 M / 5.08 M).
   **Margins** come from a bootstrap of the v5 tables (`analysis/fourpi_final/bootstrap_v5.py`, 1000 resamples). Whole files
   are resampled, then pores within files for the pore metrics. Adjacent-window pairs are kept for hops, and the original
   temporal halves for FRC. Accept "at least as good" when new - v5 <= the 90 % half-width of the bootstrap difference
   distribution (paired by file) for ring z SD, hops and FRC, and valley/peak within the same half-width. These margins are to
   be confirmed by the user before scoring.

## 6. Chain (`~/simcode2/out/4pi_final/chain/`)

detection network (`train6 --config det.json`, scene source `fourpi`) -> `bn_recal` -> z-only `sigma_scale` -> joint solve
(`train_jsolve4pi --config jsolve.json`) -> paired simulation -> SI simulations -> NPC 38-file rerun (pipeline config with
`fourpi.front joint`) -> v5 scoring. Long jobs only on GPUs 1 / 2, after the current trainings. Smoke tests < 10 min on GPU 1/0.

## 7. Open points for the user

1. K = 7 basis (default) vs the requested 4 templates and the laptop note's K = 3 (both options). The information table
   above is the reason.
2. Local joint solve (per target patch, neighbours as nuisance columns) instead of one field-wide system: exact window
   interface and patch memory. A field-wide variant can be added if the paired simulation shows neighbour leakage.
3. Acceptance margins from the v5 bootstrap (section 5.4): confirm the rule.
4. The PSF bank's coherence range widened to gamma x 0.75-1.4 (the real contrast is 1.3x the model).
5. A per-angle (excitation-dependent) 4Pi PSF fit: supported by the code (section 3.2b), not fitted yet.
6. Per-frame (default) vs frame-shared weights: the paired simulation decides; both are trained only if the user wants the
   ablation.

## 8. Implementation status (2026-11-27, qnano1)

Done (clone `run_4pi_final`): scene source `simcode/v1net/sim4pi.py` (+ train6 / bn_recal / sigma_scale switches),
`simcode/v1net/joint_fourpi.py`, trainer `simcode/v1net/train_jsolve4pi.py`, FourPiSolve per-frame windows and per-angle LUTs,
`processing/fourpi.py` front 'joint', tests `tests/test_fourpi_joint.py` (all pass on GPU). The v10 path is bit-identical on NPC
file 5 (120 frames, all 33 table columns). Smoke runs: detection network, BN recalibration, z calibration, joint-solve trainer,
and a joint front end-to-end on 120 real NPC frames with the smoke networks.
Configs (outside git) are in `~/simcode2/out/4pi_final/runs/final/{live_4pi_wide,det,jsolve}.json`; the chain is
`~/simcode2/out/4pi_final/chain/run_chain.sh` (training) and `npc_rerun.sh` (NPC).
**Not yet written:** `analysis/fourpi_final/paired_sim.py` (section 5.2) and `analysis/fourpi_final/bootstrap_v5.py` (section 5.4).
Both are needed before the NPC rerun is scored.
