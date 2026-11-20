"""In-situ PSF of the Tubulin-A647-3D challenge movie (astigmatic, EMCCD) with SIMCODE's pipeline pieces, adapted where they
assume SIM data (noted per step). Work dir: --work (default out/plain_smlm/psf/insitu). Movie: the uint16 .npy of frames
0..40000 (export_npy.py; open_movie reads it).

  camera    simcode.pipeline.camera.estimate (white photon transfer, EMCCD excess factor 2)       [as the pipeline stage]
  spots     simcode.pipeline.spots.run with nsum = 1 (single frames: no 6-frame SIM windows), ROI 15, threshold 6;
            simcode.pipeline.spots.good with a wide sigma range (0.5 .. 3 x median: the astigmatic spots are 1-6 px
            wide; the pipeline's 0.75 .. 1.35 keeps only in-focus spots) and chi2 < 8 (isotropic Gaussian on astigmatic
            spots)                                                                                   [stage, other settings]
  tracks    simcode.calibration.extract_tracks (17 px ROIs, samples of up to 6 frames, tracks >= 2 frames: dSTORM on-times
            are ~2 frames; isolation 8 px)                                                          [as the stage, other settings]
  fit       torch_psf fit_tracks through simcode.pipeline.psf_fit.Fit / select / tracks_of (sample draw, checkerboard
            cb0) with ONE background / PSF group (psf_fit.fit uses the SIM pattern-angle groups frame % 6 // 3: not
            applicable here), the bead fit's NA / apodization, Zernikes 5-21 + focus free, emitter heights 0 .. zmax
            (sigmoid), exact pixel integration; Poisson-equivalent photons (EMCCD: gain / 2); multi-start: the bead
            Zernikes and their mirrored twin (psf_stage.mirrored) x focus starts; the lowest training NLL wins.
            --fix_zernike 1: only the focus (the bead vectorial PSF placed in the sample)
  heldout   torch_psf heldout_tracks on the SAME cb1 samples for every PSF (x, y, z refit per sample, multi-start z;
            psf_fit.select salt 1); paired NLL differences (psf_fit.paired); runaway refits (|xy| > R / 2 - 1 px or z at
            a bound for any PSF) excluded from every PSF's sum
  refine    B-spline refinement of a vectorial fit: its integrated cubic B-spline (simcode.psf SPLINE_KIND, 2 knots / px)
            -> torch_psf fit_free_knots on the cb0 track frames (regularised towards the vectorial spline)
Writes <work>/<step>/... (json / pt / npz) and logs.
usage: python analysis/plain_smlm/insitu.py <step> [options]"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np, torch
from simcode import psf as spsf

OUT = '/home/jc/simcode2/out/plain_smlm/psf/insitu'
MOVIE = '/mnt/data/dmdsf/simcode2_out/plain_smlm/cache/tub_f0_40000.npy'
ADU_PER_E, OFFSET, RN_ADU = 15.34, 394.1, 4.5   # camera stage (camera.json: white photon transfer, EMCCD): 0.0652 e/ADU, offset 394.1
G_EFF = 1.0 / (2 * ADU_PER_E)                    # Poisson-equivalent photons per ADU (EMCCD excess factor 2)
OPTICS = dict(pixel_um=0.1176, wavelength_um=0.68, n_imm=1.518, n_med=1.33)


def log_to(path):
    f = open(path, 'a')
    def log(*a):
        s = ' '.join(str(v) for v in a); print(s, flush=True); f.write(s + '\n'); f.flush()
    return log


def st_camera(a):
    from simcode.pipeline import camera
    os.makedirs(a.work, exist_ok=True); log = log_to(a.work + '/camera.log')
    r = camera.estimate(MOVIE, dict(type='emccd', offset_adu=None, readnoise_e=RN_ADU / ADU_PER_E * 2, gain_e_per_adu=None), 12000, log=log, dev=a.dev)
    json.dump(r, open(a.work + '/camera.json', 'w'), indent=1, default=float)


def st_spots(a):
    from simcode.pipeline import spots
    d = a.work + '/spots'; os.makedirs(d, exist_ok=True); log = log_to(d + '/spots.log')
    L = spots.run(MOVIE, d + '/chunks', 1.0 / ADU_PER_E, OFFSET, a.maxframe, nsum=1, thr=6.0, R=15, sigma0=1.6, log=lambda *x: None)
    m, s_med = spots.good(L, chi2_max=8.0, snr_min=8.0, sigma_range=(0.5, 3.0))
    spots.write_hdf5(L, d + '/spots.hdf5'); spots.write_hdf5(L[m], d + '/spots_good.hdf5')
    log(f'spots: {len(L)} ({len(L) / a.maxframe:.1f} / frame), good {int(m.sum())}, median sigma {s_med:.2f} px, '
        f'photons p5/50/95 {np.percentile(L["photons"][m], [5, 50, 95]).round(0).tolist()}')


def st_tracks(a):
    d = a.work + '/tracks'; os.makedirs(d, exist_ok=True)
    cmd = [sys.executable, '-m', 'simcode.calibration.extract_tracks', '--movie', MOVIE, '--locs', a.work + '/spots/spots_good.hdf5',
           '--maxframe', str(a.maxframe), '--roi', '17', '--T', '6', '--minlen', '2', '--isolation', '8', '--link', '0.8',
           '--out', d + '/tracks.npz']
    txt = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    open(d + '/tracks.log', 'w').write(txt); print(txt)


# ------------------------------------------------------------------------------------------------ vectorial fit
def bead_start(path):
    """Zernikes, NA, apodization, n_med and the pixel size (um; a pair (x, y) for a non-square bead fit) of a bead fit"""
    S = torch.load(path, weights_only=False)
    J = json.load(open(path[:-3] + '.json'))
    pix = S.get('pixel_um', OPTICS['pixel_um'])
    pix = tuple(float(v) for v in pix) if isinstance(pix, (list, tuple)) else float(pix)
    return S['zcoef'].float(), float(J['NA']), torch.as_tensor(S['apod']).float(), float(J['n_med']), pix


def make_fit(R, optics, zc, apod, dev='cuda'):
    from simcode.pipeline import psf_fit
    F = psf_fit.Fit(R, optics, dev, readnoise_e=RN_ADU * G_EFF, offset_adu=OFFSET, init_zcoef=zc, zmax=a_zmax[0],
                    pixel_integration='exact')
    with torch.no_grad(): F.model.apod.copy_(apod.to(dev))
    return F


a_zmax = [1.6]


def tracks_single(D, sel, dev='cuda'):
    from simcode.pipeline import psf_fit
    tr, groups, rn = psf_fit.tracks_of(D, sel, G_EFF, OFFSET, dev)
    return tr, torch.zeros_like(groups)


def fit_tracks_z0():
    """torch_psf fit_tracks with the per-sample heights started at given values (keyword z0_um [B]; torch-psf starts every
    sample at zmax / 2, and with astigmatism a sample started on the wrong side of the focus can stay there): the same
    function, its z initialisation line replaced (source copied at import time from the torch-psf in use)."""
    import inspect, textwrap
    from torch_psf.estimation import tracks as T_
    src = textwrap.dedent(inspect.getsource(T_.fit_tracks))
    old = 'zr = torch.zeros(B, device=dev, requires_grad=True)'
    if old not in src: raise RuntimeError('fit_tracks changed: cannot set the starting heights')
    i = src.index('):', src.index('def fit_tracks('))
    src = src[:i] + ', z0_um=None' + src[i:]
    src = src.replace('def fit_tracks(', 'def fit_tracks_z0(').replace(old,
        'zr = (torch.zeros(B, device=dev) if z0_um is None else torch.logit((z0_um.to(dev) / zmax_um).clamp(0.02, 0.98))).requires_grad_(True)')
    ns = dict(T_.__dict__); exec(src, ns)
    return ns['fit_tracks_z0']


def z_starts_of(tr, m, zmax, iters=150):
    """per-sample heights of the samples tr under the model m (frozen; multi-start z, heldout_tracks)"""
    from simcode.psf import heldout_tracks
    spl = m.to_spline(tr.rois.shape[-1], (0.0, zmax), **spsf.SPLINE_KIND, oversample=2, dz_um=0.02, zpad=6, xy_limit=3.0)
    h = heldout_tracks(tr, m, readnoise_e=RN_ADU * G_EFF, zmax_um=zmax, refit_psfs=spl,
                       z_starts_um=tuple(f * zmax for f in (0.15, 0.35, 0.55, 0.75, 0.9)), iters=iters)
    return torch.tensor(h['z'], dtype=torch.float32)


def st_fit(a):
    from simcode.pipeline import psf_fit, psf_stage
    from simcode.psf import fit_tracks
    d = a.work + '/fit'; os.makedirs(d, exist_ok=True); log = log_to(d + f'/{a.name}.log')
    a_zmax[0] = a.zmax
    D = dict(np.load(a.work + '/tracks/tracks.npz'))
    R = D['rois'].shape[-1]
    zb, NA, apod, nmed, pix = bead_start(a.beads)
    optics = dict(OPTICS, NA=NA, n_med=a.n_med if a.n_med else OPTICS['n_med'], pixel_um=pix)
    starts = []
    if a.init_pt:                     # continue a previous fit (its Zernikes + focus)
        S0 = torch.load(a.init_pt, weights_only=False)
        starts.append(('init', S0['zcoef'].float(), float(S0['focus'])))
    for zn, z in (('beads', zb), ('beads_mir', psf_stage.mirrored(zb))):
        if a.init_pt: break
        if a.starts and zn not in a.starts.split(','): continue
        for f in [float(v) for v in a.focus.split(',')]:
            starts.append((f'{zn}_f{f:g}', z, f))
    sel = psf_fit.select(D, a.nsamples, 0, 16, 0)
    tr, groups = tracks_single(D, sel)
    best = None; allres = {}
    for nm, z, f in starts:
        F = make_fit(R, optics, z, apod)
        m = F.model
        t0 = time.time()
        kw = {}
        if a.z0:
            m0 = m.resampled(R); m0.focus_um = f
            kw['z0_um'] = z_starts_of(tr, m0, a.zmax)
            log(f'{nm}: per-sample start heights q05/50/95 {np.quantile(kw["z0_um"].numpy(), [0.05, 0.5, 0.95]).round(3).tolist()}')
        est = (fit_tracks_z0() if a.z0 else fit_tracks)(tr, m, **kw, readnoise_e=RN_ADU * G_EFF, zmax_um=a.zmax, iters=a.iters, warmup=100, focus_um=f, blur=a.blur,
                         groups=groups, ngroups=1, fix_zernike=bool(a.fix_zernike),
                         log=lambda it, tot, t, zc: (it % 100 == 0 or it == a.iters - 1) and log(f'{nm} {it:5d} nll/px {tot:.5f} |Z| {zc.norm().item():.3f}'))
        rep = est['report']; p = est['psf']
        r = dict(name=nm, start_focus=f, focus=float(rep['focus_um']), nll_per_px=rep['nll_per_px'], resid_var=rep['resid_var'],
                 at_limit=rep['at_limit'], zernike=p.zcoef.detach().cpu().tolist(), NA=float(m.NA), apod=apod.tolist(),
                 z_quantiles=np.quantile(est['z'].cpu().numpy(), [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(), fit_s=time.time() - t0,
                 blur_px2=p.blur.detach().cpu().tolist() if p.blur is not None else None)
        log(json.dumps({k: v for k, v in r.items() if k != 'zernike'}))
        allres[nm] = r
        if best is None or r['nll_per_px'] < best[0]['nll_per_px']: best = (r, p)
    r, p = best
    pt = dict(zcoef=p.zcoef.detach().cpu(), NA=torch.tensor(r['NA']), apod=apod, focus=torch.tensor(r['focus']),
              logrn=torch.tensor(math.log(RN_ADU * G_EFF)), offset=torch.tensor(OFFSET), gain=G_EFF, zmax=a.zmax, optics=optics,
              pixel_integration=spsf.PIXEL_INTEGRATION_NAME['exact'], **({'extras': dict(blur_px2=[r['blur_px2']])} if r['blur_px2'] is not None else {}))
    torch.save(pt, d + f'/{a.name}_psf.pt')
    json.dump(dict(best=r['name'], fits=allres, nsamples=int(len(sel)), zmax=a.zmax, optics=optics, beads=a.beads,
                   fix_zernike=a.fix_zernike, blur=a.blur), open(d + f'/{a.name}_psf.json', 'w'), indent=1)
    log(f'best {r["name"]}: nll/px {r["nll_per_px"]:.5f} focus {r["focus"]:.3f}')


# ------------------------------------------------------------------------------------------------ held-out comparison
class ZShift:
    """a PSF whose z is shifted: render(x, y, z) = psf.render(x, y, z - dz) (the stage-z bead spline on the [0, zmax]
    height axis of heldout_tracks)"""
    def __init__(self, psf, dz):
        self.psf, self.dz, self.roisize = psf, dz, psf.roisize

    def render(self, pos):
        return self.psf.render(torch.cat([pos[:, :2], pos[:, 2:] - self.dz], 1))


def vec_from_pt(pt, R, dev='cuda'):
    from simcode import psf as spsf
    S = torch.load(pt, weights_only=False)
    o = dict(S['optics']); o['NA'] = float(S['NA'])
    if isinstance(o.get('pixel_um'), (list, tuple)): o['pixel_um'] = tuple(float(v) for v in o['pixel_um'])
    m = spsf.VectorialPSF.from_optics(spsf.Optics.from_dict(o), R, npupil=64, oversample=2, device=dev, pixel_integration=spsf.PIXEL_INTEGRATION_NAME['exact'])
    with torch.no_grad():
        m.zcoef.copy_(S['zcoef'].to(dev)); m.apod.copy_(torch.as_tensor(S['apod']).to(dev))
    m.focus_um = float(S['focus'])
    if 'blur_px2' in S.get('extras', {}): m.blur = torch.tensor(S['extras']['blur_px2'][0], device=dev)
    return m, float(S['zmax'])


def models(a, R, dev='cuda'):
    """name -> (nll model, refit model, zmax)"""
    from simcode.plain.psf import load_psf
    from simcode import psf as spsf
    out = {}
    for spec in a.psfs.split(','):
        nm, kind, path = spec.split(':', 2)
        if kind == 'knots':        # stage-z Catmull-Rom spline (-0.8 .. 0.8 um) on heights 0 .. 1.6
            p = load_psf(path, R, dev); out[nm] = (ZShift(p, 0.8), ZShift(p, 0.8), 1.6)
        elif kind == 'vec':
            m, zmax = vec_from_pt(path, R, dev)
            spl = m.to_spline(R, (0.0, zmax), **spsf.SPLINE_KIND, oversample=2, dz_um=0.02, zpad=6, xy_limit=3.0)
            out[nm] = (m, spl, zmax)
        elif kind == 'spline':     # a refined spline (refine step): torch_psf SplinePSF file
            p = spsf.PSF.load(path, device=dev); p = p if p.roisize == R else p.resized(R)
            out[nm] = (p, p, float(p.z_range[1]))
    return out


def st_heldout(a):
    from simcode.pipeline import psf_fit
    from simcode.psf import heldout_tracks, paired_nll
    d = a.work + '/heldout'; os.makedirs(d, exist_ok=True); log = log_to(d + f'/{a.name}.log')
    D = dict(np.load(a.work + '/tracks/tracks.npz')); R = D['rois'].shape[-1]
    sel = psf_fit.select(D, a.nsamples, 1, 16, 1)
    tr, groups = tracks_single(D, sel)
    H = {}
    for nm, (m, refit, zmax) in models(a, R).items():
        t0 = time.time()
        zs = tuple(f * zmax for f in (0.15, 0.35, 0.55, 0.75, 0.9))
        h = heldout_tracks(tr, m, readnoise_e=RN_ADU * G_EFF, zmax_um=zmax, groups=groups, ngroups=1, refit_psfs=refit,
                           z_starts_um=zs, iters=a.iters)
        lim = (np.abs(h['xy']).max(1) > (R - 1) / 2 - 1) | (h['z'] < 0.01 * zmax) | (h['z'] > 0.99 * zmax)
        H[nm] = dict(nll=h['nll'], chi2=h['chi2'], z=h['z'], xy=h['xy'], I=h['I'], lim=lim, zmax=zmax)
        log(f'{nm}: nll/px {h["nll_per_px"]:.5f} chi2/px {h["chi2_per_px"]:.4f}, runaway {lim.mean():.4f}, {time.time() - t0:.0f} s')
    bad = np.any([H[k]['lim'] for k in H], 0); ok = ~bad
    npx = float(tr.mask.sum(1).cpu().numpy()[ok].sum()) * R * R
    names = list(H); ref = names[0]
    tab = {}
    for nm in names:
        pr = paired_nll(H[ref]['nll'][ok], H[nm]['nll'][ok])
        tab[nm] = dict(nll_per_px=float(H[nm]['nll'][ok].astype(np.float64).sum() / npx), chi2_median=float(np.median(H[nm]['chi2'][ok])),
                       d_nll_per_sample_vs_ref=pr['mean'], se=pr['se'], z=pr['z'], runaway=float(H[nm]['lim'].mean()))
    for i, nm in enumerate(names[1:], 1):        # consecutive pairs
        pr = paired_nll(H[names[i - 1]]['nll'][ok], H[nm]['nll'][ok]); tab[nm]['d_vs_prev'] = dict(mean=pr['mean'], se=pr['se'], z=pr['z'])
    res = dict(n_samples=int(len(sel)), n_used=int(ok.sum()), excluded=float(bad.mean()), reference=ref, table=tab, psfs=a.psfs)
    json.dump(res, open(d + f'/{a.name}.json', 'w'), indent=1)
    np.savez(d + f'/{a.name}_fits.npz', sel=sel, ok=ok, **{f'{k}_{q}': H[k][q] for k in H for q in ('nll', 'z', 'xy', 'I', 'chi2')})
    log(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ B-spline refinement
def st_refine(a):
    from simcode.pipeline import psf_fit
    from simcode import psf as spsf
    from torch_psf.estimation.knots import fit_free_knots
    d = a.work + '/refine'; os.makedirs(d, exist_ok=True); log = log_to(d + f'/{a.name}.log')
    D = dict(np.load(a.work + '/tracks/tracks.npz')); R = D['rois'].shape[-1]
    m, zmax = vec_from_pt(a.vec, R)
    spl = m.to_spline(R, (0.0, zmax), **spsf.SPLINE_KIND, oversample=2, dz_um=0.02, zpad=6, xy_limit=3.0)
    K0 = spl.knots[0].clone()
    sel = psf_fit.select(D, a.nsamples, 0, 16, 0)
    tr, _ = tracks_single(D, sel)
    rois = tr.rois[tr.mask]                                       # every present frame of the cb0 samples as a ROI
    var = (RN_ADU * G_EFF) ** 2
    t0 = time.time()
    r = fit_free_knots(spl, K0, rois=rois, ref=K0, lam_ref=a.lam_ref, lam_s=a.lam_s, outer=a.outer, var=var,
                       log=lambda *x: log(*[v for v in x if not torch.is_tensor(v)]))
    p = r['psf']
    rep = r.get('report', {})
    if a.zfix:
        p, zr = zremap(p, spl_copy(spl, K0), log)
        rep = dict(rep, zremap=zr)
    log('refine report', json.dumps({k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in rep.items()}), f'{time.time() - t0:.0f} s')
    spsf.save_zip(d + f'/{a.name}.psf.zip', p, source=m, camera=spsf.Camera(gain_e_per_adu=G_EFF, offset_adu=OFFSET, readnoise_e=RN_ADU * G_EFF, type='emccd'),
                  acquisition=dict(note='B-spline refinement of ' + a.vec, z_heights_um=[0.0, zmax]))
    log('written', d + f'/{a.name}.psf.zip')


def spl_copy(spl, K):
    import copy as _c
    q = _c.copy(spl); q.knots = K.reshape(1, *K.shape[-3:]).clone(); return q


@torch.no_grad()
def zmap(p, ref, n=121, photons=1e5, bg=1.0):
    """z_ref(z): noise-free bright emitters at x = y = 0 and n heights inside p's z range rendered with p, localized with
    ref (torch_psf.fit.localize, multi-start) -> (z [n], z_ref [n]) um"""
    from torch_psf.fit import localize
    zl = p.z_range; z = torch.linspace(zl[0] + 0.02, zl[1] - 0.02, n, device='cuda')
    mu = photons * p.render(torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], 1)) + bg
    th, _ = localize(ref, mu, None, zstarts=9)
    return z.cpu().numpy(), th[:, 2].cpu().numpy()


def zremap(p, ref, log):
    """the refined spline p with its z axis remapped onto that of ref (its vectorial base): P'(z) = P(g^-1(z)) with
    g = z_ref(z) of zmap (a monotone fit, linear beyond the measured range): the coefficient planes of P are evaluated
    along z (cubic B-spline in z) at g^-1(z_k) for every knot plane z_k and prefiltered along z again. The PSF shapes are
    unchanged (the held-out likelihood, which refits z per sample, cannot see the remap); only the z label of each
    shape is restored to the base model's (the axial gauge the free knots can warp)."""
    from torch_psf.spline import bspline_prefilter
    z, zr = zmap(p, ref)
    o = np.argsort(z); z, zr = z[o], zr[o]
    ok = np.isfinite(zr)
    for _ in range(3):        # robust: localizations on the other astigmatism branch (outliers) left out
        c = np.polyfit(z[ok], zr[ok], 5)
        r_ = zr - np.polyval(c, z); md = np.median(np.abs(r_[ok]))
        ok = np.isfinite(zr) & (np.abs(r_) < max(5 * 1.4826 * md, 0.005))
    zf = np.linspace(z[0], z[-1], 2001); gf = np.polyval(c, zf)
    mono = bool(np.all(np.diff(gf) > 0))
    if not mono: raise RuntimeError('z map of the refined spline is not monotone: no remap')
    # g^-1 at the knot planes (linear extension beyond the fitted range with the end slopes)
    zk = p.zs.cpu().numpy()
    s0 = (gf[1] - gf[0]) / (zf[1] - zf[0]); s1 = (gf[-1] - gf[-2]) / (zf[-1] - zf[-2])
    t = np.interp(zk, gf, zf)
    t = np.where(zk < gf[0], zf[0] + (zk - gf[0]) / s0, t); t = np.where(zk > gf[-1], zf[-1] + (zk - gf[-1]) / s1, t)
    K = p.knots[0].double()                                              # [nz, nv, nu] coefficients
    u = (torch.tensor(t, device=K.device, dtype=torch.float64) - float(p.zs[0])) / p.hz      # plane coordinate
    j0 = torch.floor(u).long(); fr = u - j0
    B = lambda x: torch.where(x.abs() < 1, 2 / 3 - x ** 2 + x.abs() ** 3 / 2, torch.where(x.abs() < 2, (2 - x.abs()) ** 3 / 6, torch.zeros_like(x)))
    S_ = torch.zeros_like(K)
    for d in (-1, 0, 1, 2):
        j = (j0 + d).clamp(0, K.shape[0] - 1)
        S_ += B(fr - d)[:, None, None] * K[j]
    Kn = bspline_prefilter(S_, dims=(0,)).float()
    q = spl_copy(p, Kn)
    z2, zr2 = zmap(q, ref)
    d2 = zr2 - z2; ok2 = np.abs(d2 - np.median(d2)) < max(5 * 1.4826 * np.median(np.abs(d2 - np.median(d2))), 0.005)
    res = dict(z_scale_before=float(np.polyfit(z[ok], zr[ok], 1)[0]), z_scale_after=float(np.polyfit(z2[ok2], zr2[ok2], 1)[0]),
               rms_before_nm=float(np.sqrt(np.mean((zr[ok] - z[ok]) ** 2)) * 1000), rms_after_nm=float(np.sqrt(np.mean(d2[ok2] ** 2)) * 1000),
               max_after_nm=float(np.max(np.abs(d2[ok2])) * 1000), outliers_before=int((~ok).sum()), outliers_after=int((~ok2).sum()), n=int(len(z)))
    log('z remap', json.dumps(res))
    return q, res


def remap_spline(p, t):
    """p with knot plane k replaced by the B-spline-in-z evaluation of p's coefficients at plane coordinate t[k] (um),
    prefiltered along z again: P'(z_k) = P(t_k)"""
    from torch_psf.spline import bspline_prefilter
    K = p.knots[0].double()
    u = (torch.tensor(t, device=K.device, dtype=torch.float64) - float(p.zs[0])) / p.hz
    j0 = torch.floor(u).long(); fr = u - j0
    B = lambda x: torch.where(x.abs() < 1, 2 / 3 - x ** 2 + x.abs() ** 3 / 2, torch.where(x.abs() < 2, (2 - x.abs()) ** 3 / 6, torch.zeros_like(x)))
    S_ = torch.zeros_like(K)
    for d in (-1, 0, 1, 2):
        S_ += B(fr - d)[:, None, None] * K[(j0 + d).clamp(0, K.shape[0] - 1)]
    return spl_copy(p, bspline_prefilter(S_, dims=(0,)).float())


def st_remap_data(a):
    """z axis of a refined spline mapped onto its vectorial base ON THE DATA: the per-sample heights of the same held-out
    track samples under both PSFs (heldout <name>_fits.npz, keys <new>_z, <base>_z) give z_base = h(z_new) (robust
    monotone polynomial on the samples inside the 2-98 % range of both); the spline's planes are resampled at h^-1(z_k)
    (remap_spline), so a sample localized with the remapped spline gets the base model's height. (The noise-free map at the
    ROI centre, zremap, does not hold the scale for real spots.)"""
    from simcode import psf as spsf
    d = a.work + '/refine'; log = log_to(d + f'/{a.name}.log')
    Z = np.load(a.npz)
    zn, zb = Z[a.key_new + '_z'], Z[a.key_base + '_z']
    ok = np.isfinite(zn) & np.isfinite(zb)
    lo, hi = np.quantile(zn[ok], [0.02, 0.98]); ok &= (zn > lo) & (zn < hi) & (zb > np.quantile(zb, 0.01)) & (zb < np.quantile(zb, 0.99))
    for _ in range(4):
        c = np.polyfit(zn[ok], zb[ok], 3); r_ = zb - np.polyval(c, zn)
        md = 1.4826 * np.median(np.abs(r_[ok])); ok &= np.abs(r_) < 4 * md
    p = spsf.PSF.load(a.src, device='cuda')
    zg = np.linspace(lo, hi, 400); hg = np.polyval(c, zg)
    if not np.all(np.diff(hg) > 0): raise RuntimeError('data z map not monotone')
    s0 = np.polyval(np.polyder(c), lo); s1 = np.polyval(np.polyder(c), hi)
    zk = p.zs.cpu().numpy()
    t = np.interp(zk, hg, zg)
    t = np.where(zk < hg[0], lo + (zk - hg[0]) / s0, t); t = np.where(zk > hg[-1], hi + (zk - hg[-1]) / s1, t)
    q = remap_spline(p, t)
    res = dict(n=int(ok.sum()), poly=c.tolist(), slope_mid=float(np.polyval(np.polyder(c), np.median(zn[ok]))), range_um=[float(lo), float(hi)],
               resid_sd_nm=float(md * 1000))
    log('data z remap', json.dumps(res))
    meta_src = spsf.read_calib(a.src) if False else None
    spsf.save_zip(a.out, q, source=spsf.PSF.load(a.src, device='cuda'), acquisition=dict(note='z remapped onto the vectorial base on held-out samples', remap=res))
    log('written', a.out)


# ------------------------------------------------------------------------------------------------ microtubule axial ruler
MT_SEGMENTS = '/mnt/data/SMLM_challenge/Tubulin-A647-3D/insitu/mt_main.json'     # the earlier study's straight segments (read only)


def st_ruler(a):
    """axial scale check on straight microtubule segments (the 33 kept segments of the earlier in-situ study, 8.5 px
    long): the single-frame good spots of frames 0 .. maxframe within 2.5 px of a segment are localized with every PSF
    (heldout_tracks on 1-frame samples, 17 px ROIs); per segment the perpendicular offset u and z, with the median per
    4000-frame block removed (drift); robust sd (1.4826 MAD) of u and z per segment on the bright spots; their median over
    the segments and the ratio sd_z / sd_u (a microtubule is round: ~1 for the right axial scale, up to the precision
    difference); the z of every PSF regressed on the first PSF's z (relative axial scale)."""
    import h5py
    from simcode.psf import Tracks, heldout_tracks
    d = a.work + '/ruler'; os.makedirs(d, exist_ok=True); log = log_to(d + f'/{a.name}.log')
    S = [s for s in json.load(open(MT_SEGMENTS))['segments'] if s['kept']]
    L = h5py.File(a.work + '/spots/spots_good.hdf5')['locs'][:]
    L = L[L['frame'] < a.maxframe]
    R = 17; h = R // 2
    seg = np.full(len(L), -1); U = np.zeros(len(L))
    for i, s in enumerate(S):
        c = np.array(s['centre_px']); e = np.array(s['direction']); n = np.array([-e[1], e[0]])
        r = np.stack([L['x'], L['y']], 1) - c
        al, pe = r @ e, r @ n
        m = (np.abs(al) < s['length_px'] / 2) & (np.abs(pe) < 2.5) & (seg < 0)
        seg[m] = i; U[m] = pe[m]
    k = seg >= 0
    L, seg = L[k], seg[k]
    M = np.load(MOVIE, mmap_mode='r'); H, W = M.shape[1:]
    cx = np.clip(np.round(L['x']).astype(int) - h, 0, W - R); cy = np.clip(np.round(L['y']).astype(int) - h, 0, H - R)
    rois = np.stack([M[f, y:y + R, x:x + R] for f, x, y in zip(L['frame'], cx, cy)]).astype(np.float32)
    dev = 'cuda'
    rt = (torch.tensor(rois, device=dev) - OFFSET) * G_EFF
    tr = Tracks(rt[:, None], torch.ones(len(rois), 1, dtype=torch.bool, device=dev), torch.tensor(L['frame'].astype(np.int64), device=dev)[:, None],
                torch.tensor(np.stack([cx, cy], 1), device=dev, dtype=torch.float32),
                torch.tensor(np.stack([L['x'] - cx, L['y'] - cy], 1), device=dev, dtype=torch.float32))
    log(f'{len(S)} segments, {len(L)} spots')
    res = {}; Z = {}
    blk = L['frame'] // 4000
    for nm, (m, refit, zmax) in models(a, R).items():
        hh = heldout_tracks(tr, m, readnoise_e=RN_ADU * G_EFF, zmax_um=zmax, refit_psfs=refit,
                            z_starts_um=tuple(f * zmax for f in (0.15, 0.35, 0.55, 0.75, 0.9)), iters=a.iters)
        x = hh['xy'][:, 0] + h + cx; y = hh['xy'][:, 1] + h + cy; z = hh['z'] * 1000.0; I = hh['I'][:, 0]
        bright = I > np.quantile(I, 0.5)
        su, sz, pu, pz = [], [], [], []
        PXY = np.array([117.0, 127.0])           # nm per px along x / y (the participants' standardized scale; cylindrical-lens anisotropy)
        for i, s in enumerate(S):
            mi = seg == i
            c = np.array(s['centre_px']) * PXY; e = np.array(s['direction']) * PXY; e = e / np.linalg.norm(e); n = np.array([-e[1], e[0]])
            u = (np.stack([x, y], 1) * PXY - c) @ n
            uu, zz = u.copy(), z.copy()
            for b in np.unique(blk[mi]):
                mb = mi & (blk == b)
                if mb.sum() >= 5: uu[mb] -= np.median(u[mb]); zz[mb] -= np.median(z[mb])
                else: uu[mb] = np.nan
            mm = mi & bright & np.isfinite(uu) & (np.abs(uu) < 150)
            if mm.sum() < 30: continue
            mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
            su.append(mad(uu[mm])); sz.append(mad(zz[mm]))
            # precision from repeats: the same emitter in consecutive frames (spots of this segment within 0.7 px)
            ii = np.nonzero(mi & bright & np.isfinite(uu))[0]
            fr = L['frame'][ii]; o = np.argsort(fr); ii, fr = ii[o], fr[o]
            du, dz = [], []
            for k in range(len(ii)):
                j = ii[(fr == fr[k] + 1)]
                if len(j) == 0: continue
                dd = np.hypot(x[j] - x[ii[k]], y[j] - y[ii[k]]); m_ = dd < 0.7
                if m_.sum() == 1: du.append(u[j[m_][0]] - u[ii[k]]); dz.append(z[j[m_][0]] - z[ii[k]])
            pu.append(mad(np.array(du)) / np.sqrt(2) if len(du) >= 10 else np.nan)
            pz.append(mad(np.array(dz)) / np.sqrt(2) if len(dz) >= 10 else np.nan)
        su, sz, pu, pz = np.array(su), np.array(sz), np.array(pu), np.array(pz)
        Wu = np.sqrt(np.clip(su ** 2 - pu ** 2, 0, None)); Wz = np.sqrt(np.clip(sz ** 2 - pz ** 2, 0, None)); okw = np.isfinite(Wu) & np.isfinite(Wz) & (Wu > 0)
        Z[nm] = z; np.savez(d + f'/{a.name}_{nm}_locs.npz', x=x, y=y, z=z, I=I, seg=seg, frame=L['frame'])
        res[nm] = dict(n_segments=int(len(su)), sd_u_nm=float(np.median(su)), sd_z_nm=float(np.median(sz)),
                       ratio_z_u=float(np.median(sz / su)), ratio_iqr=np.quantile(sz / su, [0.25, 0.75]).tolist(),
                       z_q05_50_95_nm=np.quantile(z, [0.05, 0.5, 0.95]).tolist(),
                       prec_u_nm=float(np.nanmedian(pu)), prec_z_nm=float(np.nanmedian(pz)), W_u_nm=float(np.median(Wu[okw])),
                       W_z_nm=float(np.median(Wz[okw])), W_ratio_z_u=float(np.median(Wz[okw] / Wu[okw])), n_W=int(okw.sum()))
        log(nm, json.dumps(res[nm]))
    ref = list(Z)[0]
    for nm in Z:
        ok = np.isfinite(Z[nm]) & np.isfinite(Z[ref])
        res[nm]['dz_dzref'] = float(np.polyfit(Z[ref][ok], Z[nm][ok], 1)[0])
    json.dump(dict(segments=len(S), spots=int(len(L)), maxframe=a.maxframe, psfs=a.psfs, reference=ref, results=res), open(d + f'/{a.name}.json', 'w'), indent=1)
    log(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('camera', 'spots', 'tracks', 'fit', 'heldout', 'refine', 'ruler', 'remap_data'))
    ap.add_argument('--src', default=''); ap.add_argument('--npz', default=''); ap.add_argument('--key_new', default=''); ap.add_argument('--key_base', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--work', default=OUT)
    ap.add_argument('--dev', default='cuda')
    ap.add_argument('--maxframe', type=int, default=40000)
    ap.add_argument('--name', default='insitu')
    ap.add_argument('--beads', default='/home/jc/simcode2/out/plain_smlm/psf/beads/beads_all.pt')
    ap.add_argument('--n_med', type=float, default=0.0)
    ap.add_argument('--starts', default='')
    ap.add_argument('--focus', default='0.4,0.8')
    ap.add_argument('--zmax', type=float, default=1.6)
    ap.add_argument('--iters', type=int, default=600)
    ap.add_argument('--nsamples', type=int, default=8000)
    ap.add_argument('--blur', default='none')
    ap.add_argument('--fix_zernike', type=int, default=0)
    ap.add_argument('--z0', type=int, default=0, help='fit: start every sample at its multi-start height under the start model')
    ap.add_argument('--init_pt', default='', help='fit: start from this fit (_psf.pt) instead of the bead multi-start')
    ap.add_argument('--psfs', default='', help='heldout: comma list name:kind:path (kind knots | vec | spline)')
    ap.add_argument('--vec', default='')
    ap.add_argument('--lam_ref', type=float, default=3000.0); ap.add_argument('--lam_s', type=float, default=1000.0)
    ap.add_argument('--outer', type=int, default=12)
    ap.add_argument('--zfix', type=int, default=0, help='refine: remap the refined z axis onto the vectorial base (zremap)')
    a = ap.parse_args()
    from simcode.util.proctitle import set_title; set_title('plain-insitu')
    globals()['st_' + a.step](a)


if __name__ == '__main__':
    main()
