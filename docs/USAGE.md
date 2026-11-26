# Using SIMCODE v2 results: the `Dataset` class

`simcode.dataset.Dataset` holds the localizations of one sample. It is `torch_psf.Dataset` (fields as CPU tensors,
metadata, drift; indexing, filters, crop, concatenate, drift correction, render, FRC, HDF5 / Picasso / ThunderSTORM files:
torch-psf `docs/API.md`) with SIMCODE's loaders and the paper's selection. Field layout and SIMCODE's fields:
`docs/DATASET_FORMAT.md`. (Until 2026-11-14 it was a numpy class with columns x, y, sx, sy, p, I; those are now `pos`,
`crlb`, `score`, `intensities`.)

## Run a movie, load the result

```bash
export CUDA_VISIBLE_DEVICES=0
python -m simcode.run --movie /path/to/movie.tif --calib m1809/calib_1809_2_psf_v4_axis.psf.zip --model m1809 --out out/run1
python -m simcode.run --dataset 1809_2 --data-root /mnt/data/dmdsf/bn_dnapaint --out out/run1   # a paper dataset
```
Paths are always arguments (there is no config file and no path environment variable): `--movie` a file, `--out` the
output folder, `--model` a name of `simcode/models.json` or a model folder; calibration and network names are looked up in
the repository's `models/` folder.

```python
from simcode.dataset import Dataset

ds = Dataset.from_run('out/run1')               # the result table locs_p2_solve.hdf5 (the pass-2 pattern solve) + its info json (+ run_config.json)
ds = Dataset.load('out/run1')                   # the same; also takes a table file
nt = Dataset.from_run('out/run1', pass_=2, kind='net')     # the pass-2 emitter network's own output (same rows); pass_=1: the pass-1 tables
print(ds)                                       # rows, frames, pixel size, median precision and photons, drift, fields
ds.pos, ds.crlb, ds['score'], ds.keys()         # fields (tensors); ds.meta holds the metadata; ds.numpy(): dict of arrays
```

With the automatic pipeline (`simcode.pipeline`): `ds = pipe.dataset_pass2()` (or `pipe.dataset_pass1()`; `kind='net'` for the
network tables) gives the same object.
`Dataset.from_run(d, columns=('sx', 'sy', 'p'))` loads only those table columns (x, y, frame always).

## Select and filter

```python
sel = ds.select()                               # the paper's selection: max(crlb) * pixel_nm <= 12 nm, score >= 0.63, in the crop
tight = ds.select(max_precision_nm=8.0)         # another threshold (nm); min_score=..., in_region=False; None = no condition
m = ds.mask()                                   # the boolean mask (= simcode.table.select on the table)
full = ds[ds.sel]                               # the field sel: the recommended full output for renders and drift
sub = ds.filter_photons(500, 5000).filter_frames(0, 30000).crop(20, 20, 100, 100)
sub = ds.filter_crlb(max_nm=10)                 # torch_psf filters; in-place variants end with _
both = Dataset.concatenate([a, b])              # or a + b
ds.add_fields(cluster=labels)                   # extra fields: kept by indexing, concatenate, save, load
```

## Drift

```python
from simcode.util.drift import dme_package; dme_package()     # the installed DME v2 package (pip install -e <drift-estimation>)
ds.estimate_drift(rows=ds.good & ds.disjoint)   # DME v2 on the good, non-overlapping windows -> ds.drift [frames, 2] px
sel = ds.select().apply_drift()                 # the drift goes with every object indexed from ds; x - drift[frame + 3]
sel.undo_drift()
ds.set_drift(np.load('drift.npy'))              # or use a saved estimate
```

## Render, FRC, files

```python
img = sel.render(pixel_nm=10)                   # 2D histogram [ny, nx]
res = sel.frc()                                 # nm; halves = alternating 300-frame blocks, 1/7 threshold (= simcode.evaluation.frc)
sel.save('sel.hdf5')                            # torch-psf format (docs/DATASET_FORMAT.md of torch-psf)
again = Dataset.load('sel.hdf5')                # with its drift; torch_psf.Dataset.load('sel.hdf5') without SIMCODE (its drift: torch_psf.Drift.load)
sel.save_picasso('sel_picasso.hdf5')            # Picasso (+ .yaml); sel.save('sel.csv'): ThunderSTORM
```

Other tables: `Dataset.load('smlm.npy', window=6)` (preprint code), `Dataset.load('sf.hdf5', window=6)` (Picasso),
`Dataset.load('decode/locs.npz')`. `window` = frames per localization (the `n_frames` field; drift time = frame +
window // 2).

Command line: `python -m simcode.dataset out/run1 sel.hdf5 12` prints the summary and writes the selection (<= 12 nm).

## Plain SMLM (no illumination pattern)

`simcode/plain/` runs SIMCODE's two networks (the detector and the emitter network) on ordinary SMLM movies, without an
illumination pattern, pattern estimation or pattern solve (DECODE-like: a window of 3 frames [t-1, t, t+1] as input, one
localization set per frame t). The position is the emitter network's position prior (x, y, z | x, y with its covariance).

- **PSF**: a plain psf.zip, either a measured spline table (`python -m simcode.plain.psf <knots.pt> <out.psf.zip>
  --gain_adu_per_e 17 --offset 400 --readnoise_adu 4.5 --excess 2 --pixel_nm 117.6`: torch-psf psf.zip with a
  `spline` channel (Catmull-Rom pixel table) and the camera block, EMCCD = `type emccd`, `excess_noise 2`) or a SIMCODE
  calibration (calib json / psf.zip of a vectorial fit, rendered as its integrated cubic B-spline). Both are read by
  `simcode.psf.calib_psf`.
- **Config** (yaml / json; keys and defaults: `simcode/plain/config.py`): `psf` (list; the first is the PSF, the others
  training PSF-mismatch variants), `psf_weights`, `pixel_nm`, `window` (3), `camera` {adu_per_e, offset, rn_adu},
  `sim` (training ranges of `simcode/plain/simulate.RANGES`: density, on-time, photons, background, z range, ...),
  `detector` / `emitter` (training steps, batch, lr), `run` (p_min, batch).
- **Train**: `python -m simcode.plain.train detector --config plain.yaml --out runs/det`, then
  `python -m simcode.plain.train emitter --config plain.yaml --detector runs/det/final.pt --out runs/em`; a model folder
  holds `detector.pt` and `emitter.pt`.
- **Run**: `python -m simcode.plain.run --config plain.yaml --model <model folder> --movie a.tif [b.tif ...] --out <dir>`
  -> `<dir>/locs_plain.hdf5` (`Dataset.load`; one row per localization and frame, `n_frames` 1; fields pos (x, y, z px,
  z in px of the lateral pixel), crlb (sx, sy, sz), cov, photons (frame t), sphot, intensities (the 3 window frames), bg,
  score (detector p)).
- **Pipeline**: acquisition config `setup: plain` with a `plain` section (stages psf, train, process, report;
  `plain.model` = an existing model folder skips training): `python -m simcode.pipeline <config>`.

### Training from an acquisition

```sh
python -m simcode.pipeline simcode/pipeline/configs/tubulin_a647_3d.py --data <TIFF-folder> --work <work-folder>
python -m simcode.pipeline simcode/pipeline/configs/1809_2.yaml
```

Append `--show` to inspect a resolved recipe. The Tubulin config expects the real TIFF stacks and
`<work-folder>/psf/tub3d_bead.psf.zip`. It trains on bead-PSF simulations and localizes the central frame
of each three-frame movie window. The 1809 config estimates the PSF, trains both six-frame passes, fits
the solve calibrations and localizes the movie with the new networks. Edit the acquisition paths for
your installation. Set `psf.file` to supply an existing calibration (for widefield, a SIM calibration
with its camera and pattern). For a plain acquisition with raw
beads, supply `beads.stacks` and the instrument optics instead.

Both set-ups use the same detector and emitter objectives. Set their options in the acquisition's `train` section.

- `deterministic` enables strict deterministic PyTorch operations. `nnw: false` gives equal weights
  to matched labels in either pass. `all_labels: true` includes faint detector proposals (p ≥ 0.02),
  matches remaining labels within `dxy_range` and seeds a training row for each remaining label.
  The emitter log records the label, second-pass and seeded counts. Labels use each source's photon and on-time cuts. The plain source tests the centre frame and the
  pattern source tests the window. The candidate-mixture objective has its own assignment rule.
- `derive_scaling` sets the initial z uncertainty to the standard deviation of a uniform distribution
  over the training range and its maximum to three times the largest absolute z in network pixels.
  The free readout starts at the median positive per-frame photon label and uses a limit of 1.2 times
  the largest positive label in 64 independently seeded sample windows. Set `frame_ch`, `unet_ch`
  and `frame_unet_ch` to configure the free readout. The widefield solve requires the joint covariance
  provided by the PSF readout.
- `grad_steps: [1, 10]` records per-channel gradient maxima, zero-channel indices and the fraction of
  zero gradients in the stage's `log.jsonl`. Steps are zero-based.
- New networks start from scratch. Supply `train.init.detector` or `train.init.emitter` for an explicit
  initialization. `train.continue_stages: true` selects the historical sequence of widefield continuations.
  Full training requires a clean Git tree. A completed stage can be reused when its recorded code,
  config, environment, input hashes and checkpoint match. Find the acquisition record and individual
  stage records in `train/provenance.json`. Use `--quick` for a pipeline smoke test.

Set `train.export_scenes` to a directory to give another interpreter the exact batches consumed by each
trainer. Under each stage, `stream.json` gives the completed batch count. Read numbered packets in order
with `numpy.load(path, allow_pickle=False)`. Each packet contains `frames` and `bg` in photoelectrons,
the original `gt_*` arrays (including `gt_fov`, `gt_phot` and `gt_z` in µm), the supervised
`gt_label` mask, `gt_z_px` in network pixels, zero-based `target_frames`, and the illumination input
when used. A baseline can consume these packets without importing SIMCODE or recreating its RNG state.


### V1 base training configuration

For future A runs, set `"mix_presets": 4` in the JSON passed to
`python -m simcode.v1net.train6 --config`. Each optimizer update still uses
`batch` windows. Four roughly equal subgroups alternate the two presets,
with a random starting preset and independent background and modulation draws.
This gives BatchNorm examples from both presets in the same update. On base_v5,
recalibrating the stored BatchNorm moments on fresh scenes reduced angle-ratio
RMS from 0.098 to 0.028 at correlation 0.90. The default of 1 keeps single-preset
batches. Choose a group count no larger than the batch size.
