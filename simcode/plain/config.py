"""
Config of the plain-SMLM mode (one dict; a yaml / json file with the same keys overrides DEFAULTS, nested sections merged).
The scenes of the plain detection network (simulate.live.Live, from a stored config) use psf, psf_weights, pixel_nm, window, camera,
sim, emitter.size / batch / halo and detector.min_on / min_phot; the other detector / emitter / run keys are the settings of the
first design's plain trainer and runner (removed, docs/DESIGN_HISTORY.md), still accepted so that stored configs load.

  psf          list of plain psf.zip files (simcode/plain/psf.py); the first one is THE PSF (templates, z unit), the others
               are the training PSF bank's mismatch variants
  psf_weights  draw probabilities of the bank (default equal)
  pixel_nm     lateral pixel size (nm; x = image column); z of the networks is in px of it
  pixel_nm_y   the y (row) pixel size for non-square pixels (None = square); metadata of the tables (pixel_nm_y)
  window       frames per window (3: frame t and its neighbours; one localization set per frame t)
  camera       EMCCD / camera conversion of the movie: adu_per_e (ADU per photoelectron, EM gain included), offset (ADU),
               rn_adu (read noise, ADU) -- also the simulator's camera
  sim          overrides of the simulator ranges (simcode/plain/simulate.RANGES)
  detector     training of the detector: steps, batch, size, lr, pct, w_off, seed, min_on, min_phot (centre-frame targets),
               loss: 'focal' (default: the SIMCODE detector loss) or 'bce_count' (unweighted BCE + DECODE's count term,
               w_count: per window -log N(n_targets; sum p, sum p (1 - p)) over the non-ignored pixels)
  emitter      training of the emitter network: steps, batch, lr, pct, seed, ch, w_mr, w_slope
  emitter.joint_detector  Enable detector updates on the same scenes. joint_det_lr defaults to emitter.lr and
                  joint_det_weight defaults to 1. Both optimizer groups use the emitter's schedule and weight decay.
  detector.norm   group (original) | pixel
  emitter.arch    patch (original) | dense | dense_det; ch defaults to 96 for patch / dense and 16 for dense_det
  emitter.trunk   dense (original) | unet1 | unet2 for the dense architecture. unet_ch gives the three level widths
                  (48, 96, 160), frame_ch the number of cached channels per physical frame for unet2 (16).
  emitter.readout psf (default) | free (unet2 predicts a positive intensity per frame with shared weights, and their full covariance). Free training always sets w_mr and w_slope to zero.
  halo         (detector / emitter) context around the supervised size x size square, in pixels (default 0)
  opt          (detector / emitter) optimizer: adamw (default) | lion (simcode/util/optim.py; Lion: lr / 3 of AdamW's, given as lr)
  run          processing: p_min (rows), batch (windows per batch), k (max candidates per frame), crop (x0, x1, y0, y1) or null,
               dedupe_px (same-frame duplicate suppression of the rows: of two rows < dedupe_px px apart the lower p is
               dropped; 0 = off, the default; the post-processing of analysis/plain_smlm/gap_diag.py: p_min 0.4 + dedupe_px 1.0)
"""
import copy, json, os

DEFAULTS = dict(
    psf=[], psf_weights=None, pixel_nm=117.6, pixel_nm_y=None, window=3,
    camera=dict(adu_per_e=17.0, offset=400.0, rn_adu=4.5),
    sim={},
    detector=dict(nnw=True, norm='group', halo=0, steps=30000, batch=16, size=64, lr=1e-3, pct=0.05, w_off=1.0, seed=0, min_on=0.5, min_phot=100.0,
                  ckpt_every=5000, eval_every=2500, loss='focal', w_count=1.0, opt='adamw'),
    emitter=dict(nnw=True, dxy_range=0.5, arch='patch', halo=0, steps=40000, batch=16, size=64, lr=5e-4, pct=0.05, seed=1, ch=None, w_mr=2.0, w_slope=50.0, ckpt_every=10000,
                 eval_every=4000, opt='adamw'),
    run=dict(p_min=0.5, batch=24, k=1024, crop=None, dedupe_px=0.0),
)


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path=None, **over):
    """DEFAULTS <- the file (yaml / json; a top-level 'plain' section is used if present) <- over"""
    c = {}
    if path:
        with open(path) as f:
            if path.endswith(('.yaml', '.yml')):
                import yaml
                c = yaml.safe_load(f) or {}
            else:
                c = json.load(f)
        c = c.get('plain', c)
        base = os.path.dirname(os.path.abspath(path))
        c['psf'] = [p if os.path.isabs(p) else os.path.join(base, p) for p in c.get('psf', [])]
    c = merge(merge(DEFAULTS, c), over)
    if not c['psf']: raise ValueError('plain config: psf (list of plain psf.zip files) is required')
    return c


def sim_kw(c):
    """PlainSim keyword arguments of a config (the camera and pixel size go into the simulator ranges)"""
    cam = c['camera']
    return dict(c['sim'], adu_per_e=cam['adu_per_e'], offset=cam['offset'], rn_adu=cam['rn_adu'], pixel_nm=c['pixel_nm'])
