"""
Shared pieces of the per-window pipeline (simcode/processing): the read plan of the chunks, the rows of the pass-1 chunk
files, camera conversion and the PSF model. Movie reading: torch_psf.movie (TIFF) and simcode/io/movie.py (dcimg,
Prefetch). Only the camera and PSF entries of the calibration (calib json or psf.zip, simcode.psf.read_calib) are read
here; its 'pattern' entry is never used.
"""
import json, os
import numpy as np, torch

PX_NM = 108.33
# stored-candidate detection cut of the pass-1 / pass-2 front-ends: the head and the solve run on the detector candidates with
# p >= CAND_PMIN (production value since 2026-11-10; the phase-calibrated selection needs candidates below p 0.63)
CAND_PMIN = 0.3


def chunk_read_plan(movie, chunks, chunk, nf, crop, margin, pad=None, T=6):
    """movie.read() calls for WidefieldFront.run_chunk for these chunk starts (aligned to cycle length T)."""
    if pad is None:
        pad = 2 * T
    X0, Y0, S = region(movie, crop, margin)
    plan = []
    for f0 in chunks:
        f1 = min(f0 + chunk, nf); own1 = min(f1, movie.n)
        l0 = max(f0 - pad, 0) // T * T; l1 = min(own1 + pad, movie.n)
        plan.append((l0, l1, Y0, X0, S))
    return plan


def load_pass1_rows(out, chunks, crop=None, prior_off=None, cols=('wstart', 'x', 'y', 'sx', 'sy', 'I', 'phot', 'tc'), window_step=None):
    """Pass-1 rows of chunk files pass1_<f0>.npz, each window once. Derives T and window_step from I.shape[1]."""
    Ls = [np.load(f'{out}/pass1_{f0}.npz') for f0 in chunks]
    T = int(Ls[0]['I'].shape[1]) if Ls else 6
    step = int(window_step) if window_step is not None else max(1, T // 2)
    keep = np.concatenate([(L['wstart'] >= int(L['own'][0]) - step) & ((L['wstart'] < int(L['own'][1]) - step) | (f0 == chunks[-1]))
                           for L, f0 in zip(Ls, chunks)])
    R = {c: np.concatenate([L[c] for L in Ls])[keep] for c in cols}
    R['chunk'] = np.concatenate([np.full(len(L['wstart']), f0, np.int64) for L, f0 in zip(Ls, chunks)])[keep]
    R['row'] = np.concatenate([np.arange(len(L['wstart'])) for L in Ls])[keep]
    if prior_off is not None:
        R['x'] = R['x'] - prior_off[0]; R['y'] = R['y'] - prior_off[1]
    if crop is not None:
        x0c, y0c, szc = crop
        tc_mid = 0.5 * (T - 1)
        tc_lo, tc_hi = tc_mid - 0.5 * step, tc_mid + 0.5 * step
        R['out'] = (R['tc'] >= tc_lo) & (R['tc'] < tc_hi) & (R['x'] >= x0c) & (R['x'] < x0c + szc) & (R['y'] >= y0c) & (R['y'] < y0c + szc)
    return R


def load_calib(path, dev='cuda'):
    """camera maps, gain, focus and pixel size of a calibration (calib json or psf.zip; the PSF: simcode.psf.calib_psf)."""
    from simcode.config import resolve
    path = resolve(path)
    from simcode import psf as spsf
    c = spsf.read_calib(path)
    cam = c['camera']; maps = spsf.camera_maps(path, c)
    return dict(offset=maps['offset_adu'].astype(np.float32), rn2=(maps['readnoise_e'] ** 2).astype(np.float32),
                gain=float(cam['gain_e_per_adu']), focus=float(c['focus_um']), px_nm=c['pixelsize_um'] * 1e3)


def region(movie, crop, margin):
    """crop = (x0, y0, size) of the output region; the loaded region adds `margin` px (clipped to the sensor)."""
    x0, y0, sz = crop
    H, W = movie.shape
    X0, Y0 = max(x0 - margin, 0), max(y0 - margin, 0)
    S = min(sz + x0 - X0 + margin, W - X0, H - Y0)
    return X0, Y0, S


def pattern_frames(P, frames_abs, X0, Y0, dev='cuda'):
    """Per-frame pattern [F, 5] = (kx, ky, phase, depth, relint) in loaded-region coordinates for any cycle length T."""
    kvec = torch.as_tensor(P['k'], device=dev).float(); phi = torch.as_tensor(P['phi'], device=dev).float()
    T = int(len(phi))
    m = torch.as_tensor(P['m'], device=dev).float().clamp(0, 1)
    lr = torch.as_tensor(P['logrel'], device=dev).float(); rel = torch.exp(lr - lr.mean())
    dphi = torch.as_tensor(P['dphi'], device=dev).float(); kf = float(P['knot_frames'])
    f = torch.as_tensor(frames_abs, device=dev).long(); s = f % T
    default_aos = [0, 0, 0, 1, 1, 1] if T == 6 else [min(i // max(T // len(kvec), 1), len(kvec) - 1) for i in range(T)]
    ang = torch.as_tensor(P.get('angle_of_step', default_aos), device=dev).long()[s]
    tt = f.float() / kf; i0 = tt.floor().long().clamp(0, dphi.shape[1] - 2); w = (tt - i0).clamp(0, 1)
    didx = s if dphi.shape[0] == T else ang
    drift = dphi[didx, i0] * (1 - w) + dphi[didx, i0 + 1] * w
    kk = kvec[ang]
    return torch.stack([kk[:, 0], kk[:, 1], phi[s] + drift - (kk[:, 0] * X0 + kk[:, 1] * Y0), m[s], rel[s]], -1)
