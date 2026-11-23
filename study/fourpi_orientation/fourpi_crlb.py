"""Feasibility of dipole orientation in 4Pi-SIMFLUX (NPC data of the 4Pi-SIMFLUX paper): CRLB of theta, phi, g per
6-frame window and per binding event, with and without the information in the photoselection ratio of the two pattern angles (same photons).

Model of window frame t (pattern angle a = t // 3, phase step s = t % 3) in channel c (p: ch0 / ch2, s: ch1 / ch3):
    mu_tc = I h_t(x, y) f_t(M) sum_k m_k B_ck(x, y, z; Phi0) + bg_c
    h_t   = 1 + m cos(k_a . (x, y) - 2 pi s / 3)           SIM pattern (m 0.91, k from the NPC data, in rad / px)
    f_t   = 3 e_a^T M e_a                                   photoselection: s-polarised beams, E along y for the
                                                            x-modulated angle 0, along x for angle 1 (in-plane, eps 0)
    M     = (1 - g) I / 3 + g mu mu^T                       emission tensor (torch_psf.orientation)
B_ck: the six dipole basis images of the bead-calibrated 4Pi PSF (FourPiPSF, NPC_f_dxy15) at the known 4Pi phase
offset Phi0 (calibrated per file in the real pipeline, so not a fit parameter). Free: x, y, z, I, bg per channel,
mu (two tangent coordinates), g. Poisson + read noise (1.14 e). I is set so that an isotropic emitter gives `photons`
detected photons per window (SI Table 1: 2010 +- 572); bg per channel and frame = `bg` / 24 (SI Table 1: 29 +- 3
photons / px per localization, taken as the sum over the 4 channels x 6 frames).

python study/fourpi_orientation/fourpi_crlb.py [--psf models/fourpi/NPC_f_dxy15.psf.zip] [--out fourpi_crlb.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from torch_psf import PSF
from torch_psf._dipole import M_to_m6
from torch_psf.orientation import dipole_M, from_angles, tangent_basis

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--psf', default=str(Path.home() / 'simcode2/models/fourpi/NPC_f_dxy15.psf.zip'))
ap.add_argument('--photons', type=float, default=2000.0)
ap.add_argument('--bg', type=float, default=29.0)
ap.add_argument('--read-noise', type=float, default=1.14)
ap.add_argument('--out', type=Path, default=None)
A = ap.parse_args()
torch.set_default_dtype(torch.float32)
dev = 'cpu'
psf = PSF.load(A.psf, device=dev)
C, R = psf.n_channels, psf.roisize
K_SIM = torch.tensor([[3.826, -0.028], [0.013, 3.845]])          # rad / px, NPC (FACTS_4PI section 1)
MOD = 0.91
E_EXC = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])        # excitation field of angle 0 / 1
T = 6
VAR = A.read_noise ** 2

thetas = [0, 15, 30, 45, 60, 75, 90]
phis = [0, 22.5, 45, 67.5, 90]
gs = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
positions = [(x, 0.0, z) for z in (-0.2, 0.0, 0.2) for x in (0.0, 0.41)]   # 0.41 px: a quarter SIM period


def basis_at(pos):
    """B [C, 6, R, R] and its x, y, z derivatives at one position (torch_psf render_with_grad: forward-mode JVPs)."""
    p = torch.tensor([pos], dtype=torch.float32)
    out = psf.dipole_basis(p, grad=True)
    return [o[0] for o in out[:4]]


def m_and_f(p6, use_photosel):
    """m [6] and f [T] from p6 = (v_x, v_y, v_z, g). use_photosel False: the same photons, but f = the mean over the two
    angles in every frame (no angle-to-angle brightness ratio; the orientation dependence of the mean is absorbed by I)."""
    M = dipole_M(p6[:3], p6[3])
    m = M_to_m6(M)
    fa = 3 * torch.einsum('ai,ij,aj->a', E_EXC, M, E_EXC)
    if not use_photosel:
        fa = fa.mean().expand(2)
    return m, fa.repeat_interleave(3)


def fisher(pos, B, Bx, By, Bz, mu_dir, g, I, bgc, use_photosel):
    """Fisher matrix [11, 11] of (x, y, z, I, bg0..3, a, b, g)."""
    x, y, z = pos
    tt = torch.arange(T)
    ang = tt // 3
    ph = 2 * math.pi * (tt % 3) / 3
    arg = K_SIM[ang, 0] * x + K_SIM[ang, 1] * y - ph
    h = 1 + MOD * torch.cos(arg)
    dh = -MOD * torch.sin(arg)[:, None] * K_SIM[ang]                 # [T, 2] d h / d(x, y)
    p6 = torch.cat([mu_dir, torch.tensor([g])])
    (m, f) = m_and_f(p6, use_photosel)
    dm, df = torch.func.jacfwd(lambda q: m_and_f(q, use_photosel))(p6)   # [6, 4], [T, 4]
    img = torch.einsum('k,ckuv->cuv', m, B)                         # [C, R, R]
    amp = I * h * f                                                  # [T]
    mu = amp[:, None, None, None] * img[None] + bgc[None, :, None, None]
    J = []
    for i, dB in enumerate((Bx, By)):
        J.append(amp[:, None, None, None] * torch.einsum('k,ckuv->cuv', m, dB)[None]
                 + (I * dh[:, i] * f)[:, None, None, None] * img[None])
    J.append(amp[:, None, None, None] * torch.einsum('k,ckuv->cuv', m, Bz)[None])
    J.append((h * f)[:, None, None, None] * img[None].expand(T, -1, -1, -1))
    for c in range(C):
        j = torch.zeros_like(mu)
        j[:, c] = 1
        J.append(j)
    e_th, e_ph = tangent_basis(mu_dir[None])
    Jv = []                                                          # d / d(v_x, v_y, v_z, g)
    for col in range(4):
        dimg = torch.einsum('k,ckuv->cuv', dm[:, col], B)
        Jv.append(amp[:, None, None, None] * dimg[None] + (I * h * df[:, col])[:, None, None, None] * img[None])
    Ja = sum(Jv[i] * e_th[0, i] for i in range(3))
    Jb = sum(Jv[i] * e_ph[0, i] for i in range(3))
    J += [Ja, Jb, Jv[3]]
    Jt = torch.stack(J).flatten(1).double()
    w = 1.0 / (mu.flatten().double().clamp_min(1e-6) + VAR)
    return (Jt * w) @ Jt.T


def crlb(F, fixed=()):
    keep = [i for i in range(F.shape[0]) if i not in fixed]
    Cm = torch.linalg.pinv(F[keep][:, keep], hermitian=True)
    sd = torch.full((F.shape[0],), float('nan'), dtype=torch.float64)
    sd[keep] = torch.sqrt(torch.diagonal(Cm).clamp_min(0))
    return sd


bases = {p: basis_at(p) for p in positions}
# isotropic emitter: m = (1/3, 1/3, 1/3, 0, 0, 0); its image summed over the channels, mean over the positions; a
# window has 6 frames (h averages to 1 over the phase steps, f = 1)
img_iso = sum(float((bases[p][0][:, :3].sum(1) / 3).sum()) for p in positions) / len(positions)
I = A.photons / (T * img_iso)
bgc = torch.full((C,), A.bg / (C * T))
print(f'PSF {Path(A.psf).name}: C {C}, R {R}, isotropic image sum {img_iso:.3f} per frame; I {I:.1f}, '
      f'bg {float(bgc[0]):.2f} e / px / frame / channel', flush=True)

rows = []
for th in thetas:
    for phd in phis:
        mu_dir = from_angles(torch.tensor([float(th)]), torch.tensor([float(phd)]))[0].float()
        for g in gs:
            for p in positions:
                B, Bx, By, Bz = bases[p]
                for ps in (True, False):
                    F = fisher(p, B, Bx, By, Bz, mu_dir, g, I, bgc, ps)
                    sd = crlb(F)
                    sdg = crlb(F, fixed=(10,))                       # g known
                    s_th = math.degrees(sd[8])
                    s_in = math.degrees(sd[9])
                    s_ph = s_in / max(math.sin(math.radians(th)), 1e-9)
                    rows.append(dict(theta=th, phi=phd, g=g, x=p[0], z=p[2], photosel=ps, sd_theta=s_th,
                                     sd_inplane=s_in, sd_phi=s_ph, sd_g=float(sd[10]),
                                     sd_theta_gknown=math.degrees(sdg[8]), sd_inplane_gknown=math.degrees(sdg[9]),
                                     sd_x_nm=float(sd[0]) * 128, sd_z_nm=float(sd[2]) * 1000))


def med(sel, key):
    v = np.array([r[key] for r in rows if sel(r)])
    return float(np.median(v[np.isfinite(v)])) if len(v) else float('nan')


summary = []
print('\nmedian over phi, position, z; per 6-frame window (deg; g absolute)')
print(f'{"g":>4} {"theta":>6} | {"sd theta":>9} {"sd inplane":>10} {"sd g":>6} | no ratio:    {"sd theta":>9} '
      f'{"sd inplane":>10} {"sd g":>6}')
for g in gs:
    for th in (30, 60, 90):
        a = lambda r: r['g'] == g and r['theta'] == th and r['photosel']
        b = lambda r: r['g'] == g and r['theta'] == th and not r['photosel']
        s = dict(g=g, theta=th, sd_theta=med(a, 'sd_theta'), sd_inplane=med(a, 'sd_inplane'), sd_g=med(a, 'sd_g'),
                 sd_theta_nops=med(b, 'sd_theta'), sd_inplane_nops=med(b, 'sd_inplane'), sd_g_nops=med(b, 'sd_g'))
        summary.append(s)
        print(f'{g:4.1f} {th:6d} | {s["sd_theta"]:9.1f} {s["sd_inplane"]:10.1f} {s["sd_g"]:6.3f} | '
              f'{"":13}{s["sd_theta_nops"]:9.1f} {s["sd_inplane_nops"]:10.1f} {s["sd_g_nops"]:6.3f}')
print('\nlateral / axial CRLB (photosel, g 0.5, median): x %.1f nm, z %.1f nm' % (
    med(lambda r: r['g'] == 0.5 and r['photosel'], 'sd_x_nm'), med(lambda r: r['g'] == 0.5 and r['photosel'], 'sd_z_nm')))
if A.out:
    A.out.write_text(json.dumps(dict(settings=vars(A) | dict(out=str(A.out)), I=I, bg_per_px_frame=float(bgc[0]),
                                     summary=summary, rows=rows), indent=1, default=str))
