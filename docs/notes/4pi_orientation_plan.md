# 4Pi orientation imaging (private, branch 4pi-orientation)

Goal: estimate each emitter's dipole orientation (polar angle, azimuth, rotational freedom g) together with its 3D
position from 4Pi data: plain 4Pi-SMLM (no patterns) and 4Pi-SIMFLUX / 4Pi-SIMCODE (with the SIM patterns).
Generic orientation code lives in torch-psf (torch_psf/orientation.py, FourPiPSF dipole basis, multichannel dipM);
everything 4Pi-specific lives here: studies, simulation, network, solve, figures (figure scripts in this repo, not in
torch-psf; rendered figures are not committed). This repository stays private until the work is done.

## Why it can work
Orientation information in 4Pi data comes from four places:
1. emission polarization: each interference output is split into E_x / E_y channels (pol 0, 1, 0, 1);
2. the 4Pi interference: the axial and in-plane dipole components radiate into the two objectives with opposite
   relative sign, so the interference phase and contrast per channel depend on the polar angle (and a tilted fixed
   dipole biases z if ignored);
3. the PSF shape at NA 1.35-1.5 (fixed dipoles give asymmetric spots);
4. with SIM patterns: excitation photoselection, the pattern of each angle has its own polarization, so the
   modulated intensities depend on 3 tr(M K_a).
Only rotationally constrained emitters carry the signal: freely rotating DNA-PAINT imagers / antibodies give g ~ 0.
Membrane-inserted dyes (Nile red PAINT, DiI-type) or rigid / bifunctional labels are needed for real samples.

Prior art (search 2026-11-19, limited): no experimental orientation estimation from 4Pi data found. Closest: Zhang &
Lew, Phys. Rev. Research 2, 033114 (2020) (quantum bound, a dual-objective interferometric design, theory only);
4Pi-STORM (Bates 2022) and uiPSF (2024) treat orientation as a nuisance; single-objective fixed-dipole bias work
(Aguet, Hinterer).

## Stages
A. CRLB study (theory, simulation only): Fisher information of (x, y, z, N, bg, theta, phi, g) for
   (1) single objective with a polarization split, (2) plain 4Pi (4 channels), (3) 4Pi + SIM patterns with
   photoselection; over photons (1e3-2e4), z, g (0, 0.5, 1) and the polar angle; which source carries what
   (switch off interference / polarization / photoselection one at a time); the z bias of an isotropic fit to a
   fixed dipole in 4Pi. Uses torch-psf FourPiPSF.dipole_basis and orientation.py.
B. Forward model with orientation in SIMCODE's 4Pi chain: per-channel dipole-component tables (6 components x
   inc / cr / ci), photoselection per pattern angle; the explicit solve (simcode/solve/fourpi.py) with orientation
   parameters, on simulated read-outs first.
C. Simulation with fixed / wobbling dipoles (simulate/fourpi_patches.py) and a 4Pi emitter network trained with
   orientation diversity, so its read-outs stay unbiased for anisotropic PSFs.
D. Evaluation against the CRLB on simulations; 4Pi-SIMFLUX (no network) with orientation as the baseline.
E. Real data (being requested): first a g ~ 0 check on existing DNA-PAINT 4Pi data, then a membrane-dye sample.

Coordination: SIMCODE main development is on qnano1 (simcode2 session); the torch-psf refactor psf-unify is on the
laptop. The tilt-sign convention of torch-psf is kept (see torch-psf docs/notes/psf_unify_design.md).
