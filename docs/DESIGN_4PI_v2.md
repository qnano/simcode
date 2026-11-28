# 4Pi-SIMCODE on the final SIMCODE design (DESIGN_4PI_v2, 2026-11-27)

Replaces the Codex note `~/simcode2/out/4pi_design_laptop/DESIGN_4PI.md` (2026-11-25, not approved). Status: **implemented behind
a switch (`fourpi.front 'joint'`; the default front stays 'v10'); long trainings not started**. User decisions 2026-11-27: K = 7 read-outs,
PSF-bank coherence range, per-frame weights, 120k detection-network steps (2-GPU data-parallel), the **field-wide** joint solve as the
default (section 3.2), the **per-angle PSF Ct** (section 3.2b), the noise-aware acceptance rule (section 5.4). User decision
2026-11-28: the final SIMCODE setup is the widefield **jsolve_v4b recipe**, and 4Pi-SIMCODE uses the same setup (one window background
in the detection network, window bg x per-(frame, channel) fraction as the background start, learned correction + fitted plane, v4b
log-weight bound, no solve anchor; sections 1, 3.3, 3.4, 7). Machine qnano1, clone `~/simcode2/out/code/run_4pi_final`
(from simcode-dev master 14d9f45e). The private 4Pi polarisation PSF stays in the private repository.

The widefield reference is `design/pdf/simcode_dataflow_2026-11-26.tex` plus the final m1809 chain
(`final_runs/m1809/{det,jsolve}.json`, `gmmcov/m1809/RESULT.md`): detection network -> offset-aware merge -> joint intensity
solve with learned weights -> pattern estimation -> pattern-aware position solve. The 4Pi chain keeps that order. The
pattern-aware position solve is the existing explicit 4Pi solve (`FourPiSolve`) with its pattern, 4Pi phase field, kinetics and
residual background. The new parts are the detection network and the joint intensity solve in front of it.

```
raw 6-frame window (4 channel crops, ADU -> e)
 -> registered channel sum per frame [6, H, W]  (option: 24 registered planes)
 -> detection network (V1Net, window 6, ONE window background (bg_frames 1, as base_v4), diagonal covariance, BN-recalibrated)
 -> offset-aware merge (decode_rules 'merge', infer.DEFAULT_RULE_KW); z-only sigma calibration of sz
 -> native channel geometry: per detection and channel the 15x15 patch centre and sub-pixel rest (as ChannelFront.patches)
 -> background start b0_tc = window bg map warped into channel c x f_tc (share of the (frame, channel) crop median)
 -> joint intensity solve (field-wide joint weighted LS per window, frame and channel over all detections, K = 7 basis
    coefficients per detection, frame and channel; templates from the per-angle PSF of each frame)
 -> Y [n,6,4,7], per-frame windows W [n,6,4,7,15,15] (patch-restricted, exact for the model), Wsum, 7x7 Cholesky blocks Lb [n,6,4,7,7]
 -> pattern (per file) -> 4Pi phase field (per file) -> FourPiSolve (on / kinetics; residual background; per-angle LUTs,
    delta +2.846 deg, coherence 1.2209) -> table
```

## 1. Detection network

* **Input.** The default is the registered 4-channel sum of each frame, `[B, 6, H, W]`, which is the det4pi_pol input and the
  widefield V1Net layout: `V1Net(window=6)` with one window background (bg_frames 1; until 2026-11-27 bg_frames 6). In the sum the 4Pi interference largely cancels. The network sees the
  incoherent (astigmatic) image and returns coarse z with sz. That is what the solve needs, because the fine z comes from the
  4Pi phase and the per-file phase field is unknown to a per-window network. The option `input: stacked` gives the 24
  registered channel planes (`V1Net(window=24, bg_frames=24)`, one background map per frame and channel). It is kept for an
  ablation, for example close pairs at different 4Pi phases. It is not the default: it has 4x the shared-U-Net work, and the
  extra phase information cannot be used without the field.
* **Outputs and loss** are those of the final widefield detection network base_v4 (the network of jsolve_v4b): p, x, y, z, N, bg with
  diagonal sigmas, ONE window background in the GMM (bg_frames 1; the per-frame split is the joint solve's f_tc, section 3.3), count term
  0.01, Lion 1e-4, halving every 30k, homogeneous batches (mix_presets 1). Until 2026-11-27 the 4Pi design followed the m1809 final
  network (six per-frame background maps, least-squares head, weight 340); that network family is the one on which the widefield joint
  solve collapsed (section 3.3), so it is dropped. Scenes: base_v4 was trained on live_v3 (two old presets, homogeneous batches); 4Pi
  has one acquisition family, so the 4Pi wide preset of section 2 is kept unchanged (no conflict with the recipe). Labels are **detected photons**: the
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
| PSF | **per-angle PSF Ct** (`fourpi_psf_angle/psf/NPC_pol_angCt_a{0,1}.json`: NPC_pol + one photoselected emission-dipole tensor per SIM angle + in-situ channel transmissions); every angle rendered with its own PSF; bank of 6 per angle with the same perturbation draws (blur, Noll 6, inter-arm phase, tau, coherence gamma x U(0.704, 1.315)) | user decision 2026-11-27 (best held-out NLL: +4.9 nats / window over one shared tensor, RESULT.md of the per-angle investigation). The coherence range keeps its placement relative to the in-situ contrast: (0.75, 1.4) x 1.2209 / 1.3 |
| pattern / 4Pi | k +-0.3 %, steps 120 deg +-3, phase uniform, depth 0.6-0.95; phase field +-60 deg + uniform offset; delta U(-1.15, 6.85) deg | the per-angle PSF's fitted offset +2.846 deg +- 4 (the production -13.9 deg stood in for the missing photoselection and is NOT used with the per-angle PSF) |
| photoselected background | per scene the angle-1 / angle-0 channel levels shifted by exp(+-a lr_c / 2), lr = log(0.36/0.45, 0.99/0.91, 0.43/0.53, 1.13/1.05) (measured, NPC), a ~ U(-0.5, 1.5) | the background is photoselected too (RESULT.md): pol-0 channels lower, pol-1 higher at angle 1; the per-frame per-channel background start and correction of the joint solve follow it |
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

### 3.2 Field-wide joint solve (default; user decision 2026-11-27), local solve as an option

`JointFourPi(solve='field')` (`model.solve`, default `'field'`; jsolve4pi.json files without the key load as `'local'`). As in the
widefield joint intensity solve, there is **one joint weighted LS per window, frame t and channel c over all detections of the window**:

* columns of every detection j: its K_t = 6 target templates (inc, cr, ci, dx, dy, dz at dxy_j + doff_jc, z_j, from the 4Pi LUT of
  frame t's SIM angle, unit-sum inc) and its patch indicator (constant 1 on its native 15 x 15 patch, the 'flat' read-out); all on the
  detection's own native patch (`ChannelFront.patches` geometry);
* an affine background (1, u, v) over the whole native channel crop;
* data minus the learned background b~, learned pixel weights V (section 3.3).

Unknowns U = D_max x 7 + 3 per (window, frame, channel) (D_max: most detections of a window in the batch; unused slots are identity
rows). The normal matrix is assembled from the patches: the own 7 x 7 blocks, the blocks of every pair of detections whose patches
overlap in the channel (the other's columns shifted onto j's grid), and the affine rows. It is solved densely by a Jacobi-scaled
Cholesky (`field_ls`). Windows are solved in groups that keep the dense systems below `field_mem_gb` (4 GB; the weight / background
network always sees the whole batch). Exported per detection: Y [n, T, C, 7] (its rows), the effective windows on its patch, Wsum,
the covariance blocks.

**Exactness of the window interface.** Row g of detection j has the effective window W_g(q) = V(q) sum_l Ainv[g, l] G_l(q) over the
whole crop. It is evaluated exactly on j's 15 x 15 patch (own columns, the shifted columns of all overlapping detections, the affine
rows) and exported as W [n, T, C, K, 15, 15]. FourPiSolve's model image of j lives on that patch (the LUT is 15 x 15), so
E[Y_j] = W_patch . own_j holds exactly for the model; the response to every other detection's in-span signal is zero by construction
(their columns are in the fit). What the restriction drops is the response of the full window to the TRUE own image outside the 15 x 15
patch (PSF tails beyond the LUT support): the truncation error, measured in section 3.2c. The covariance is the full-field sandwich
S_j = Ainv[g, :] (G^T V^2 (mu1 + vread) G) Ainv[:, g], in Gram form X^T X (X = chol(.)^T Ainv; positive semi-definite for nearly
coincident detections), not truncated.

**Differences to the local variant** (`solve='local'`, the previous default, kept for the comparison): the local solve fits each target on
its own patch with up to M = 6 neighbours as nuisance columns (3 per neighbour: inc, cr, ci at the detection network's position) and a
per-patch affine background. In the field-wide solve every detection has its full 7 columns, i.e. the neighbours' positions are free to
first order (dx, dy, dz columns) and their coefficients are determined from their whole patch; chains of overlaps are joint; there is no
neighbour cap. The price: at close separations the free neighbour derivatives make the target's coefficients more uncertain (honestly:
the covariance follows), see section 3.2c.

**Pipeline storage.** A candidate's field-wide solve needs its whole window, so stage A keeps the solve outputs (Y, Lb, the per-frame
windows as float16 with a float32 scale per row, Wsum): ~80 kB per candidate (local: ~32 kB of patches), i.e. ~37 GB of host RAM for the
densest NPC file (460k candidates) and ~20-25 GB typical; two workers fit in the 125 GB of qnano1.

### 3.2c Local vs field-wide on synthetic data (step-0 weights, i.e. the Poisson-weighted solves; 2026-11-27)

`analysis/fourpi_final/field_vs_local.py`, results `~/simcode2/out/4pi_final/field_vs_local/{err010,err025,err000_r21}/`. Both variants
get the same detections: the true emitters with prior errors of 0.1 px / 30 nm (err010) or 0.25 px / 80 nm (err025; the neighbours'
template positions are equally wrong), or exact positions with a 21 px render (err000_r21: PSF tails beyond the 15 x 15 patch).
Images are rendered with a 17 px (21 px) table, 300-900 e per frame, background 1 e/px, Poisson + read noise. FourPiSolve (free
per-frame photons, true phase, three z starts) on each variant's read-outs. Pairs: 400 windows per separation; dense: 32 windows of 64 px.
SD = robust SD of the non-hop errors; "calib." = largest whitened-residual SD of the 7 read-outs under the sandwich (1 = calibrated).

| scene | z SD local / field (nm) | x SD local / field (nm) | hops local / field (%) | calib. local / field |
|---|---|---|---|---|
| pair 1 px, err 0.1 | 6.8 / 8.5 | 7.4 / 8.1 | 0 / 0 | 1.10 / 1.06 |
| pair 1.5 px, err 0.1 | 5.3 / 7.0 | 6.8 / 7.0 | 0 / 0 | 1.09 / 1.07 |
| pair 2 px, err 0.1 | 5.0 / 5.8 | 6.3 / 5.9 | 0 / 0 | 1.10 / 1.08 |
| pair 3-10 px, err 0.1 | 4.3-3.9 / 4.3-3.9 | 5.6-4.4 / 5.3-4.2 | 0 / 0 | 1.11 / 1.10 |
| pair 1 px, err 0.25 | 9.8 / 11.2 | 18.2 / 13.3 | 1.8 / 1.1 | 1.25 / 1.07 |
| pair 2 px, err 0.25 | 6.3 / 6.4 | 12.5 / 8.4 | 1.0 / 0.3 | 1.21 / 1.09 |
| pair 4 px, err 0.25 | 4.5 / 4.4 | 7.7 / 5.9 | 0.3 / 0.3 | 1.14 / 1.11 |
| dense 1 / um^2, NN < 2 px, err 0.1 | 5.7 / 8.9 | 7.2 / 7.3 | 0 / 0 | 1.87 / 1.06 |
| dense 1 / um^2, NN 4-6 px, err 0.1 | 4.2 / 4.1 | 5.0 / 4.2 | 0 / 0 | 1.24 / 1.14 |
| dense 2 / um^2, NN < 2 px, err 0.1 | 9.1 / 10.6 | 12.8 / 8.3 | 2.9 / 0 | 3.94 / 1.05 |
| dense 2 / um^2, NN 2-3 px, err 0.1 | 6.7 / 6.6 | 12.3 / 7.4 | 0.8 / 0 | 3.65 / 1.06 |
| dense 2 / um^2, NN < 2 px, err 0.25 | 12.8 / 13.4 | 25.8 / 14.5 | 18.1 / 4.4 | 3.88 / 1.07 |
| dense 2 / um^2, NN 2-3 px, err 0.25 | 7.1 / 6.7 | 20.1 / 9.5 | 9.8 / 0.3 | 3.59 / 1.07 |
| dense 2 / um^2, NN 3-4 px, err 0.25 | 7.0 / 6.0 | 15.2 / 6.8 | 8.0 / 0 | 3.40 / 1.09 |

z bias: |bias| <= 0.5 nm for both in pairs; dense with err 0.25: local -0.8 to -1.2 nm in several NN bins, field-wide |bias| <= 0.5 nm
(except +0.5 to -0.9 in the 1 / um^2 bins for both).

Speed / memory (GPU 1, forward + backward of a training batch; pipeline forward without gradients):

| case | local | field-wide |
|---|---|---|
| training batch 16 x 64 px, 0.8 / um^2 (608 detections) | 0.24 s, 2.9 GB | 0.78 s, 4.4 GB |
| training batch 16 x 64 px, 1.6 / um^2 (1232 detections) | 0.68 s, 5.0 GB | 2.33 s, 11.8 GB |
| pipeline, one 200 x 360 px window, 160 detections | 0.11 s, 0.34 GB | 0.31 s, 1.1 GB |

**Truncation check (field-wide).** (a) Window mass outside the 15 x 15 patch: L2 energy 1-4 % (isolated / pairs, median) and 7-19 %
(dense); L1 mass 10-20 % (pairs) and 42-51 % (dense). This mass lies on the neighbours' pixels and on the field-wide affine terms; it
multiplies only data that the fit models (neighbours' templates, background), whose response is zero by construction, so it is not
an error by itself. (b) What the restriction does drop, the response of the full window to the emitter's own image OUTSIDE its patch
(PSF tails; 17 px render: ring 15-17 px; 21 px render: ring 15-21 px): median |error| / read-out SD 0.001-0.018 for the six template
rows and 0.02-0.09 for the flat row; 99th percentile <= 0.11 (inc) and <= 0.18 (flat) sigma, the largest at 1 px separations.
(c) Effect on FourPiSolve's z on synthetic close pairs with 21 px tails (err000_r21): z bias field-wide -0.18 to +0.16 nm, local -0.16
to +0.17 nm at 1-10 px separation; no hops in either. **Negligible.** If a future PSF has heavier tails, the exact fix is to export the
windows on a larger support (e.g. 21 x 21 around the detection; the field-wide windows are known everywhere) and evaluate FourPiSolve's
window model on that support with a 21 px LUT (`FourPiSolve(P=21)`, `fourpi_spline(state, 21)`); the target templates of the solve
can stay 15 x 15.

**In plain words.** The local solve treats the neighbours' positions from the detection network as exact. When they are (isolated
pairs, small prior errors) it is up to 20-25 % better in z at 1-1.5 px separations, because it does not have to estimate the
neighbour's shift. When they are not, or when a target has more neighbours than its columns cover (dense scenes), the unmodelled
leakage is not in its covariance: its read-out uncertainties are too small by up to 4x, lateral errors up to 2x larger and fringe hops up
to 18 % at 2 / um^2, against 0-4 % for the field-wide solve. The field-wide solve is calibrated everywhere (1.05-1.15), better laterally in
almost every case, equal in z beyond 2 px, and slightly worse in z only for very close pairs; it is 3x slower and needs 1.5-2.4x the
memory. With the per-file prior errors of a real detection network (0.25 px / 80 nm is typical at close separations) the field-wide
solve is the safer choice; the user chose it. Both are trained; the paired simulation (5.2) decides with learned weights.

### 3.2b Excitation-angle dependent 4Pi PSF (default since 2026-11-27)

The per-angle investigation (`/mnt/data/dmdsf/simcode2_out/fourpi_psf_angle/RESULT.md`, code `analysis/fourpi_psf_angle/`, commit
af00a853 cherry-picked) showed photoselection by the SIM excitation: the pol-0 channel share of the photons is 0.488 at angle 0 and
0.425 at angle 1 (model-free), and per-angle dipole tensors gain +4.9 nats per held-out 6-frame window (91 % of windows better). By the
user's rule (PSF by held-out NLL) the 4Pi joint front uses **model Ct** (per-angle tensors + in-situ channel transmissions):
`NPC_pol_angCt_a0.json` (frames 0-2) / `NPC_pol_angCt_a1.json` (frames 3-5), **only together with delta_deg +2.846 and coh 1.2209**
(with the production -13.9 deg the per-angle PSF biases z by about -6 nm). Where it enters:

* training scenes (`live_4pi_wide.json`, `sim4pi.wide_preset(psf_angle1=...)`): each angle rendered with its own PSF and bank, delta
  around +2.846 deg, coherence bank around 1.2209, photoselected background (section 2);
* the joint solve's templates: `JointFourPi.luts_angle` (7 templates per (frame, channel) from the frame's angle PSF, Tg = 6);
* FourPiSolve: `luts_angle` in the per-frame window path; fourpi.delta_deg 2.846 and fourpi.coh 1.2209 in the NPC rerun
  (`npc_rerun.sh`); jsolve4pi.json records the PSF's `notes.use` and the pipeline warns when the config differs.

The v10 path is unchanged (its isotropic NPC_pol, -13.9 deg, coh 1.3). Dipole orientation estimation is out of scope for this run.

### 3.3 Learned weights and background (as widefield)

* **Pass 0** (no gradient): the fixed-weight fit with Poisson weights 1 / (mu + vread), 3 IRLS iterations, starting from
  V = b0 + vread (field-wide: the same field-wide system; local: per patch). It gives mu0, the pass-0 model of each target, and the
  weighted residual.
* **Background start b0_tc** (default since 2026-11-28, `bg_start 'auto'` with the bg_frames 1 detection network; the jsolve_v4b
  start): the detection network's WINDOW background map (the window sum, registered geometry), warped into channel c's crop
  coordinates (forward registration map, bilinear), times f_tc = the median of frame / channel crop (t, c) divided by the sum of the
  medians over the window's 6 x 4 frame / channel crops (`joint_fourpi.frame_channel_fractions`, the 4Pi form of widefield's
  `patch_int.frame_fractions`; measured from the data, on the whole crop in the pipeline and on the 64 px tile in training).
  sum_tc b0_tc = the window map. On the training scenes, with the true window map, this start has the same accuracy as the per-frame
  path with the true per-frame maps (relative rms error vs the true native background 0.151 / 0.110 vs 0.148 / 0.108 on two
  16-window batches); its per-(t, c) level errors (median share of dense frames) are what the fitted plane absorbs.
  The previous start (a bg_frames 6 network's per-frame maps x the channel share s_tc = median(t, c) / sum_c median(t, c);
  stacked input: the per-(t, c) map) stays available (`bg_start 'auto'` on a bg_frames 6 network, or 'frames'), bit-identical.
* **Fitted plane**: the affine background (1, u, v) per window, frame and channel (field-wide: over the whole native crop; local: per
  patch) absorbs the smooth start error; the learned correction (below) the rest.
* **Weight / background network** (dense, on the native channel fields; channels as batch with a channel embedding).
  Inputs: the 6 frames, b0, the pass-0 own-model field (sum over targets), and the weighted residual. Output: per pixel,
  per frame and per channel the log-weights m (hard clamp +-4 = `logw_clamp`, the v4b bound; 1.5 until 2026-11-27) and the
  learned per-pixel, per-frame, per-channel background correction eta (`learn_bg true`): W = exp(m) / (mu0 + vread),
  b~ = b0 + eta sqrt(b0 + 1). The output layer is zero-initialised, so step 0 is the Poisson-weighted solve.
  Options (off by default, as in the widefield `joint_learned`, commit e56c3eee of the m25 fix line): `logw_soft` (m = c tanh(raw / c):
  gradient beyond the bound), `logw_center` (raw minus its pixel mean per (window, frame, channel) map before the bound: a common offset
  of a map is a null direction of its (t, c) WLS block, along which the widefield weights drifted into the clamp), `bg_qmax` (soft
  bound of eta).
* **Collapse monitors** (validation log, `joint_fourpi.collapse_monitors`): the bg-correction bump at the matched detections (q = b~ - b0,
  mean over frames / channels, at the patch centre vs the 4-6 px ring; medians q_core / q_ring and the share with core - ring > 1
  photon / px), the log-weight median and the share of pixels at the bound (`logw_at_bound`; 1 = frozen plain Poisson weights), with the
  low-signal share (sum Y0 < 0.3 sum Y0*). These are the two widefield collapse routes (m25_collapse / gmmcov m1809 RESULT.md).
* `w_frames`: 'per_frame' (default, as the final widefield solve) or 'shared'. 'shared' is v10pol's frame-symmetric
  principle: one log-weight and background map per channel from frame-mean context. It gives the same effective window for
  every frame, `W [n,4,K,P,P]`, for FourPiSolve's existing frame-shared path. With 'shared', the window of frame t is linear in
  frame t's pixels only, which removes the mechanism by which learned weights compress the SIM modulation. The per-frame
  default relies on the slope term and the anchor instead. Section 3.5 compares the two.
* **Sandwich covariance** per (t, c) block: S = W_eff diag(mu1 + vread) W_eff^T, with mu1 the model after the learned solve
  (field-wide: over the full-field windows, section 3.2).
* **Per-detection covariance head** (patch trunk on the target's 24 frames, the model of the others, the weighted residual and
  its own template; scalars: log diag S, overlap, p, sigmas, z, N). It gives Lb_tc = chol(D S D + 1e-3 diag S), with
  D = diag(exp(a_t + a_ck)), a clamped to [-1, 3] and zero-initialised. There is no rescaling of the coefficients: they are the
  read-outs whose windows FourPiSolve models. A rescaling would also have to rescale W.

### 3.4 Loss (on detections with p >= p_joint matched to labels, Hungarian 1 px / 0.5 um)

* Target Y*_tck = W_eff,tck . mu*_tc: the noiseless own image of the matched emitter in its native patches (scene LUT incl.
  the PSF variant and the true position, phase and per-frame photons) through the actual effective windows. Residual
  r = Y - Y*: it contains noise, neighbour leakage and background error. Neighbours without a label still take flux.
* NLL(r; Lb) / 168. The solve anchor `w_solve` x NLL(r; chol(S) detached) / 168 is an option, default 0 since 2026-11-28 (jsolve_v4b has
  no anchor and was stable without it on its window-background network; 1.0 was the stabiliser of the per-frame-background networks).
* Background term `w_bg 0.1` x mean (b~ - b_true)^2 / (b_true + 1) over all native pixels.
* Fraction-slope term `w_slope 10`, binned on the true window photons (edges 150, 400, 700, 1000, 1500, 2500, 4000; bins with
  >= 20 emitters). It is applied to two fraction families, from n_tc = sum_px of the target's fitted image in the patch, and
  for both the estimate and Y*:
  (a) SIM frame fractions sum_c n_tc / sum_tc n_tc (modulation compression);
  (b) interference-channel contrast, `slope_chan 'linear'` (default since 2026-11-27): (n_tc - mean_c n_tc) / sum_c n*_tc, i.e. the
  channel deviations normalised by the TRUE per-frame total (linear in the estimate, so read-out noise does not bias the slope).
  The earlier form n_tc / sum_c n_tc (`'fraction'`) divides by a noisy estimated sum; with the field-wide solve on close pairs that sum
  is poorly determined at step 0 and the slope went to -1377 in the test scene (loss 9.5e6). Same contrast-compression measure.
  The mean of (slope - 1)^2 over bins and both families. The LS is unbiased for in-span signals, so this is a guard.
* Schedule as jsolve_v4b: AdamW 2e-4, wd 1e-4, 500 warm-up, x0.5 every 10k, 40k steps, clip 1, batch 32 x 64^2 (4Pi smoke:
  smaller), seed 20261127. Monitors: low-signal share (sum Y0 / sum Y0* < 0.3), slope per family, z-scores of r under Lb,
  bias vs. the per-(t, c) photon CRLB.

### 3.5 Comparison with the laptop note `DESIGN_4PI_final.md` (2026-11-27, the "component joint solve")

| | laptop: component joint solve | this note |
|---|---|---|
| system | field-wide per (window, channel), 64 px channel tiles + 8 px halo | field-wide per (window, frame, channel) over the whole native crop (dense, window groups by memory), every detection with its 7 columns; local option |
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
  registration map, b0 warp, pass 0, the weight/bg network on the chunk's native frames, and the joint solve of `joint_batch`
  windows. Field-wide (default): the solve outputs are stored per candidate (Y, Lb, float16 windows with per-row scale, Wsum;
  ~80 kB). Local: the per-target patches (img, b~, W; float16, ~32 kB), neighbour geometry and the head's inflation, and phases C and
  D recompute the local solve from them (`solve_core`). Both pass Y, Lb, W (per frame), Wsum, sb and the prior to FourPiSolve.
* FourPiSolve rejects non-finite LM steps (identity for finite steps: the v10 path stays bit-identical, checked on NPC file 5).
* FourPiSolve: per-frame windows `W [n,T,4,K,P,P]` / `Wsum [n,T,4,K]` are accepted next to the frame-shared ones (unchanged
  when 5-D / 3-D). K is taken from Y. dof = T x 4 x K - (8 | 10) as before.
* Per-file in-situ calibrations as in v5: registration map, pattern, phase field; coh / delta fixed per acquisition: the per-angle PSF's
  1.2209 / +2.846 deg for the joint front (v5: 1.3 / -13.9 deg with the isotropic PSF). No
  network hyperparameter is tuned on NPC results. All 38 NPC files are evaluated (no held-out split: nothing is trained on NPC
  data).

## 5. Evaluation and acceptance

1. **Tests** (`tests/test_fourpi_joint.py` local variant, `tests/test_fourpi_field.py` field-wide: dense reference, exact pair,
   z-scores, FourPiSolve truth, gradients, chunks, coincident detections, local equivalence on isolated emitters;
   `tests/test_fourpi_ddp.py`: train6 data-parallel on the 4Pi scenes): shapes; FourPiSolve with per-frame windows equals the shared-window path when the
   windows are equal; the switch-off path is unchanged; the joint solve recovers known coefficients and photons on synthetic
   patches, including two overlapping emitters (bias < 0.2 sigma, z-scores ~1); gradients reach the weight / bg / head
   parameters (finite differences on a small case); a tiny synthetic end-to-end run (scene -> detection network -> joint solve
   -> FourPiSolve).
2. **Paired simulation** (`analysis/fourpi_final/paired_sim.py`, `chain/paired_sim.sh`). The same scene draws (NPC geometry at real
   density, truth = the per-angle PSF Ct with its delta / coherence and photoselected background; and the wide preset) are processed
   by v5 (det4pi_pol + v10pol, its own iso PSF / -13.9 deg / coh 1.3, as on real data) and the new front (per-angle PSF, +2.846 deg,
   1.2209), with the pipeline's stage-D FourPiSolve settings of the v5 config, the true SIM pattern, and the true 4Pi phase field plus
   one constant per front fitted on its bright localizations (what the per-file phase-field estimation absorbs of a model offset).
   The estimated per-file pattern / phase field are exercised by the SI movie simulations through the full pipeline (item 3). Reported per bin of z (edges +-0.4 included), brightness and
   nearest-neighbour distance: paired z SD ratio new / v5, lateral RMSE ratio, bias, fringe-hop rate (|z - z_true| > period / 2),
   recall / purity, and z-scores. **Gates:** z SD ratio <= 1.05 in every z bin (95 % bootstrap upper bound <= 1.08), hops <=
   v5 + 0.2 percentage points, lateral RMSE ratio <= 1.03, localizations at the good cut >= 0.97 x v5.
3. **SI simulations** (`analysis/paper/si_4pi*.py` of the v5 run tree, simulated 4Pi movies via `simmovie4pi`) with the new
   front, compared with the v5 SI numbers.
4. **NPC 38-file rerun** with the v5 recipe (`post_w4pi.py` -> `select_curve_npc.py` -> `si_4pi_frc.py compute --only npc`):
   ring z SD (v5 17.13 nm), hops (1.39 %), sustained FRC (10.61 nm), valley/peak (0.554), and good / footprint / validated-range
   localization counts (7.16 M / 5.77 M / 5.08 M).
   **Acceptance (user decision 2026-11-27, the noise-aware rule; the default verdict of `bootstrap_v5.py`):** per NPC metric
   (ring z SD, fringe hops, FRC, valley/peak, yield) the new front passes if (new - v5) is better, or worse by no more than the
   90 % half-width h90 = (q95 - q05) / 2 of the v5 metric under the paired file / pore bootstrap; the raw numbers, the v5 and new
   90 % intervals and the paired difference interval are printed alongside.
   Bootstrap (`analysis/fourpi_final/bootstrap_v5.py`, 1000 replicates, FRC 200): files with replacement (multiplicity w_f) and,
   independently, pores with replacement (w_p); pore metrics weight each (localization, pore) entry by w_f w_p (pore means
   recomputed), hops (adjacent-window pairs within a file) and counts by w_f, the FRC (central 10 x 10 um, alternating 500-window
   blocks, select_curve_npc's estimator) on the drawn files' localizations; the SAME draws for v5 and new (paired). Input: the score
   cache of si_4pi prep_npc (npc.npz); the point estimates reproduce v5 exactly (ring z SD 17.128 nm, valley/peak 0.554,
   2605 localizations per pore, FRC 10.84 nm, hops 1.35 % on the footprint table). The v5 intervals: section 8.

## 6. Chain (`~/simcode2/out/4pi_final/chain/`)

**Final chain (2026-11-28, jsolve_v4b setup): `run_chain_v4b.sh` + `post_det.sh`**, log `notes_chain.log`. The detection network
(`det.json`, bg_frames 1, 120k, save_every 2000) started single-GPU on GPU 1 (global batch 16) while GPU 0 runs the widefield m25
retrain; when GPU 0 is free of 'v1-' processes the chain waits for the next checkpoint, stops the run and resumes it with torchrun on
GPUs 0 + 1 (2 x 8, same global batch; resume across the world size: `test_resume_single_to_ddp_bg1`). Then `post_det.sh`: BN recal ->
z-only calibration -> field-wide joint intensity solve data-parallel on GPUs 0 + 1 (torchrun, 2 x 8, 2 prefetch workers per rank) ->
paired simulation (gates of 5.2; the NPC rerun starts only if all pass) -> 38-file NPC rerun (2 workers) + a cost run of both fronts on
files 5 / 12 / 20 (GPU 0 alone) -> v5 scoring (post_w4pi, select_curve_npc, si_4pi prep_npc, si_4pi_frc compute --only npc,
`bootstrap_v5.py --new`, si_4pi npc figure; new work dir `npc/work` with links, v5's classical table). Not automated: the local
joint-solve variant (no idle GPU) and the SI simulation panels (si_4pi sim / sim_share: their sweep chain has no joint front).
Status 2026-11-28 12:12: PAUSED by the user (GPU 1 needed for the widefield pass-2 detection network): chain disarmed, detection
network stopped at its step-2000 checkpoint (resumable; NOTES.md has the two resume routes).

**Joint-solve trainer speed (2026-11-28, profile `analysis/fourpi_final/profile_jsolve4pi.py` and the trainer's `profile` option, GPU
shared with the detection-network training):** the step was CPU-bound (Python / kernel launches; cpu time = wall time): at batch 16
scenes 0.34 s, prepare 0.22-0.29 s (own images 0.15, detection network + labels 0.09, geometry 0.04), forward 0.40-0.43 s (field solves
0.16, pass 0 0.14, sandwich 0.08, geometry 0.06, templates 0.04, weight / bg network 0.01), loss 0.03, backward 0.23-0.37 s; 1.36 s/step.
At batch 8 (one DDP rank): 0.79 s/step in process; with the scene simulation + prepare in 1 / 2 spawned worker processes (`prefetch`,
identical scene stream, checked bit for bit) 0.63 / 0.43 s/step. DDP 2 x 8 with prefetch 2: ~0.45 s/step for the global batch 16
(3x faster than 1.36), 40k steps ~5 h. Steps: 40k kept (jsolve_v4b schedule); 20k would halve it (the old v10pol emitter network
trained 20k steps); not cut without the user's decision.

**Cost of the fronts (for the comparison):** old front: det4pi_pol 20k steps 1.6 h + v10pol 20k steps 1.9 h (one GPU). New: detection
network 120k steps (single GPU 0.45 s/step, DDP part faster) + joint solve 40k (~5 h on 2 GPUs). Inference per NPC file and peak GPU /
CPU memory: `npc/cost_fronts.txt` (the pipeline's file summary now records t_total, gpu_peak_gb, cpu_maxrss_gb).

Earlier (bg_frames 6) chain:

`GPUS=0,1 bash run_chain.sh`: detection network (`train6 --config det.json`, scene source `fourpi`, 120k steps, data-parallel on
GPUs 0 + 1: `torchrun --standalone --nproc_per_node 2`, global batch 16 = 8 per rank, same schedule) -> `bn_recal` -> z-only
`sigma_scale` -> the two joint solves in parallel (field-wide `jsolve.json` on GPU 0, local `jsolve_local.json` on GPU 1; 40k
steps each) -> `GPU=0 bash paired_sim.sh` -> SI simulations -> `GPUS=0,1 bash npc_rerun.sh` (field-wide, delta / coh of the
per-angle PSF) -> v5 scoring -> `bootstrap_v5.py --new`. GPU 2 is never used (the scripts refuse it).

## 7. Open points for the user and decision log

1. K = 7 basis (default) vs the requested 4 templates and the laptop note's K = 3 (both options). The information table
   above is the reason.
2. DECIDED: field-wide joint solve (default); the local variant is trained alongside for the paired comparison (section 3.2c).
3. DECIDED: noise-aware acceptance rule (section 5.4).
4. DECIDED: coherence bank (0.75, 1.4) x coh / 1.3, now around the per-angle PSF's 1.2209: (0.704, 1.315).
5. DECIDED: per-angle PSF Ct (section 3.2b). Orientation estimation: out of scope for this run.
6. DECIDED: per-frame weights (default); 'shared' stays an option, not trained.
8. DECIDED 2026-11-28 (user): the final SIMCODE setup is the jsolve_v4b recipe, and 4Pi uses the same setup. Reason (widefield,
   `final/m25_collapse/RESULT.md`, `gmmcov/m1809/RESULT.md`): on per-frame-background (bg_frames 6) detection networks the learned
   background correction of the joint solve forms emitter-shaped bumps on dim, low-p detections that absorb their flux (10-15 % of the
   matched emitters cut out in m25), and the learned log-weights drift into the hard clamp (frozen = plain Poisson weights); the anchor
   w_solve 1 + clamp 1.5 only contained it. The single window-background network + window bg x per-frame fraction start + learned
   per-pixel per-frame correction + fitted plane (jsolve_v4b) was stable WITHOUT anchor and gave the best real-data result (1809/2).
   4Pi changes: detection network bg_frames 1 (section 1); background start window bg x f_tc (3.3); logw_clamp 4 hard (3.3; soft /
   centred bounds and bg_qmax available); w_solve 0 (3.4); collapse monitors (3.3). Kept: field-wide solve, K = 7, per-angle PSF Ct +
   delta / coh, no orientation outputs, DDP for the detection network, the noise-aware acceptance rule with the v5 bootstrap.
   Configs of the previous (bg_frames 6) setup: `runs/final/superseded_bg6_2026-11-27/`.
9. Option 2026-11-28: SIM pattern depth estimate (`fourpi.pattern_depth`): 'median' (default; median single-window 3-step depth |Z| / B
   of the bright isolated candidates, biased upward by noise for dim emitters) or 'cross' (two-window cross-cycle estimate
   m^2 = sum Re(Z1 conj Z2) / sum B1 B2 over the same candidates in consecutive windows, the widefield `fit_depth`). Comparison on a real
   NPC file: section 8.
7. NEW: nearly coincident detections (two detections within ~0.5 px, a merge failure) make the field-wide system nearly singular:
   handled numerically (finite outputs, huge honest covariance; test_coincident), but such a pair should not reach the solve; the
   detection network's merge decides. Check the duplicate rate on the trained detection network before the NPC rerun.

## 8. Implementation status (2026-11-27, qnano1; 2026-11-28 update below)

**2026-11-28 (jsolve_v4b setup):** commits 7041c242 (logw_soft / logw_center / bg_qmax in joint_learned, cherry-pick of e56c3eee
without bg_det_mask), b7458444 (window-bg start x f_tc, bg_start, JointFourPi bound options / default clamp 4, collapse monitors,
trainer w_solve 0, pipeline / paired_sim on the solve's bg_start, pattern_depth option), 91b8b45d (DDP + prefetch + profile of
train_jsolve4pi, DDP tests, cost logging). Tests: test_fourpi_v4b (5), test_fourpi_joint (8), test_fourpi_field (9), test_fourpi_ddp
(single -> DDP resume, joint-solve DDP gradient = full batch), test_joint_learned (12): pass. Smokes: bg_frames 1 detection network
(train6 300 steps, bn_recal, sigma_scale), joint-solve trainer field + local (bg_start auto on the window map; monitors logged), the
joint front end-to-end on 600 real NPC frames with pattern_depth 'cross', trainer resume single -> torchrun.
**Pattern depth on real NPC file 5 (v10 front, the pipeline's selection, 20927 candidates, 8487 window pairs;
`out/4pi_final/pattern_depth/pattern_depth_005.json`):** single-window median 0.829 / 0.774 (angles 0 / 1; = v5's 0.829 / 0.774),
cross-cycle 0.815 / 0.792; per window-photon bin the two agree within 0.01-0.02 in both directions (600-1500: 0.698 / 0.697 and
0.621 / 0.606; relaxed selection > 600 photons: 0.812 / 0.813 and 0.750 / 0.788). The upward bias is real only for dim emitters (the
synthetic test: 15-50 photons / frame 0.83 vs 0.80 true; >= 60 photons / frame < 0.005), and the pipeline's selection is bright, so
the new estimator is not clearly better: the default stays 'median'; 'cross' is an option.

Done (clone `run_4pi_final`): scene source `simcode/v1net/sim4pi.py` (+ train6 / bn_recal / sigma_scale switches; per-angle preset),
`simcode/v1net/joint_fourpi.py` (field-wide default + local), trainer `simcode/v1net/train_jsolve4pi.py`, FourPiSolve per-frame windows
and per-angle LUTs, `processing/fourpi.py` front 'joint' (both solves), tests `tests/test_fourpi_joint.py` (local, 8 tests),
`tests/test_fourpi_field.py` (field-wide, 9 tests), `tests/test_fourpi_ddp.py` (2 tests): all pass. The v10 path is bit-identical on
NPC file 5 (120 frames, all 33 table columns, rechecked after the FourPiSolve change). Smoke runs: detection network, BN recalibration,
z calibration, joint-solve trainer (field-wide on the per-angle scenes), the joint front end-to-end on 120 real NPC frames (both solves),
paired simulation and the real-data photon-scale check with untrained networks.
Evaluation scripts: `analysis/fourpi_final/paired_sim.py` (5.2), `bootstrap_v5.py` (5.4), `photon_scale_real.py` (5.2 photon scale),
`field_vs_local.py` (3.2c).
Configs (outside git) in `~/simcode2/out/4pi_final/runs/final/`: `live_4pi_wide.json` (per-angle PSF Ct; the isotropic preset kept as
`live_4pi_wide_iso.json`), `det.json`, `jsolve.json` (field-wide), `jsolve_local.json`; chain `~/simcode2/out/4pi_final/chain/`
(`run_chain.sh`, `paired_sim.sh`, `npc_rerun.sh`).

**Photon scale on real data (untrained solve, the same v5 detections, NPC file 5, 600 frames, 10789 detections):** sum_tc Y[..., 0]
joint / v10 mf: ratio of sums 0.979, median 1.009 (iso PSF: 0.968 / 1.001; local solve: 0.956 / 0.984); per-frame sums the same for all
six frames (so pattern seeds are unaffected); per (frame, channel) 0.82-1.23, the same pattern with the isotropic PSF and the local
solve, i.e. v10's learned per-channel windows are not unit-response incoherent read-outs per channel; by brightness 1.05 (300-1000 e),
0.98 (1-4 k), 0.93 (> 4 k). The photon cut, kinetics start and pattern seeds use per-frame / window sums: compatible within ~2-5 %.
To be repeated with the trained solve (`paired_sim.sh`).

**v5 bootstrap (`bootstrap_v5.py`, 1000 file / pore replicates, FRC 200; `~/simcode2/out/4pi_final/bootstrap/bootstrap_v5.json`)** --
the acceptance margins h90 of section 5.4:

| metric | v5 | v5 90 % interval | h90 (margin) |
|---|---|---|---|
| ring z SD (nm) | 17.13 | [16.79, 17.99] | 0.60 |
| valley / peak | 0.554 | [0.540, 0.610] | 0.035 |
| fringe hops | 1.35 % | [1.27, 1.43] % | 0.08 pp |
| FRC (nm) | 10.84 | [11.87, 12.80] | 0.46 |
| ring localizations per pore | 2605 | [2456, 2774] | 159 |
| localizations (footprint) | 5.77 M | [5.46, 6.12] M | 0.33 M |
| localizations (validated range) | 5.08 M | [4.79, 5.41] M | 0.31 M |

Caveat: resampling files with replacement duplicates localizations, which lowers the number of distinct localizations; the FRC
replicates are therefore biased upwards (the whole interval lies above the point value) and the ring z SD slightly upwards. The
widths are the noise scale used as margins; the new-vs-v5 comparison uses the same draws for both fronts, so the paired difference
interval printed with `--new` is not affected by this bias.

