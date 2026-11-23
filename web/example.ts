import { drawPsf, plot } from './live';
import { frameCount, generateMovie, pitchNm, size, zDriftPeakToPeakNm } from './generate';
import type { Acquisition } from './settings';
import './example.css';

export function installMovieExample(settings: () => Acquisition) {
  const inputs = document.querySelector<HTMLElement>('#inputs')!;
  const movie = inputs.querySelector<HTMLInputElement>('input[type=file]')!;
  const submit = inputs.closest('form')!.querySelector<HTMLButtonElement>('button')!;
  const view = document.createElement('details');
  view.className = 'movie-example';
  view.innerHTML = `<summary>Example: randomly generated bead movie</summary><div class="example-content"><canvas aria-label="Live preview of generated bead frames"></canvas><div class="truth"><figure><figcaption>True PSF</figcaption><canvas class="psf" aria-label="True point PSF at the current frame"></canvas></figure><figure><figcaption>True drift from frame 1 (nm)</figcaption><canvas class="trace" aria-label="True XYZ drift by frame"></canvas></figure></div><div class="focus-comparison" hidden><h3>Same bead field at two focus positions</h3><div class="crop-pair"><figure><figcaption></figcaption><canvas></canvas></figure><figure hidden><figcaption></figcaption><canvas></canvas></figure></div></div><div class="example-actions"><p>400 × 400 pixels · 100 frames · 12,000 beads · ${pitchNm} nm illumination pitch · ${zDriftPeakToPeakNm} nm peak-to-peak Z drift</p><p class="frame-status" aria-live="polite"></p><progress aria-label="Movie generation progress"></progress><p><input type="button" class="estimate-example" value="Estimate generated movie" hidden> <input type="button" class="again" value="Generate again" hidden> <a download="random-bead-movie.tif" hidden>Download TIFF</a></p></div></div>`;
  inputs.after(view);
  const canvas = view.querySelector('canvas')!,
    g = canvas.getContext('2d')!;
  canvas.width = canvas.height = size;
  const image = g.createImageData(size, size);
  const progress = view.querySelector('progress')!,
    status = view.querySelector<HTMLElement>('.frame-status')!;
  const again = view.querySelector<HTMLInputElement>('.again')!,
    download = view.querySelector('a')!;
  const estimate = view.querySelector<HTMLInputElement>('.estimate-example')!;
  let generated: File | null = null;
  const form = submit.form!;
  estimate.onclick = () => {
    if (!submit.disabled && generated) {
      form.requestSubmit(submit);
    }
  };
  new MutationObserver(() => {
    estimate.disabled = submit.disabled;
  }).observe(submit, { attributes: true, attributeFilter: ['disabled'] });
  progress.max = frameCount;
  let active: AbortController | null = null;
  let installing = false;
  function cancel() {
    if (!active) return;
    active.abort();
    active = null;
    submit.disabled = false;
    again.hidden = false;
    status.textContent = 'Generation stopped.';
  }
  async function start() {
    if (active) return;
    if (submit.disabled) {
      status.textContent = 'A movie is being fitted. Generate the example when the fit finishes.';
      again.hidden = false;
      return;
    }
    const controller = new AbortController();
    active = controller;
    submit.disabled = true;
    if (download.href) URL.revokeObjectURL(download.href);
    download.removeAttribute('href');
    download.hidden = true;
    again.hidden = true;
    estimate.hidden = true;
    generated = null;
    view.querySelector<HTMLElement>('.focus-comparison')!.hidden = true;
    progress.value = 0;
    status.textContent = 'Preparing vectorial PSF…';
    g.clearRect(0, 0, size, size);
    for (const c of view.querySelectorAll<HTMLCanvasElement>('.truth canvas'))
      c.getContext('2d')!.clearRect(0, 0, c.width, c.height);
    try {
      const s = settings();
      let ceiling = 1,
        psfExposure = 1;
      const comparison = view.querySelector<HTMLElement>('.focus-comparison')!;
      const crops = comparison.querySelectorAll('figure');
      comparison.hidden = true;
      crops[1].hidden = true;
      const drift: number[][] = [];
      let first: number[] = [];
      const file = await generateMovie(s, controller.signal, (frame, t, psf, motion) => {
        if (!t) first = motion;
        drift.push(motion.map((v, i) => v - first[i]));
        if (!t) psfExposure = Math.max(...psf, 1e-12);
        drawPsf(view.querySelector('.psf')!, psf, psfExposure);
        plot(view.querySelector('.trace')!, drift, frameCount, ['X', 'Y', 'Z'], 'Frame');
        if (t === 0) {
          const samples = frame.filter((_, i) => i % 97 === 0).sort();
          ceiling = Math.max(1, samples[Math.floor(samples.length * 0.995)] - s.offset);
        }
        for (let i = 0; i < frame.length; i++) {
          const level = 255 * Math.sqrt(Math.max(0, (frame[i] - s.offset) / ceiling));
          image.data[4 * i] = image.data[4 * i + 1] = image.data[4 * i + 2] = level;
          image.data[4 * i + 3] = 255;
        }
        g.putImageData(image, 0, 0);
        // Same six-phase exposure and display scale. Frame 25 is nearest the positive Z peak.
        if (t === 0 || t === 6 * Math.round(frameCount / 24)) {
          const figure = crops[t === 0 ? 0 : 1];
          const crop = figure.querySelector('canvas')!;
          crop.width = crop.height = 64;
          crop.getContext('2d')!.drawImage(canvas, (size - 64) / 2, (size - 64) / 2, 64, 64, 0, 0, 64, 64);
          figure.querySelector('figcaption')!.textContent =
            'Frame ' + (t + 1) + ' · Z ' + (motion[2] / 1000).toFixed(2) + ' µm';
          comparison.hidden = figure.hidden = false;
        }
        progress.value = t + 1;
        status.textContent = 'Generating frame ' + (t + 1) + ' of ' + frameCount;
      });
      controller.signal.throwIfAborted();
      const selection = new DataTransfer();
      selection.items.add(file);
      installing = true;
      try {
        movie.files = selection.files;
        movie.dispatchEvent(new Event('change', { bubbles: true }));
      } finally {
        installing = false;
      }
      generated = file;
      estimate.hidden = false;
      download.href = URL.createObjectURL(file);
      download.hidden = false;
      status.textContent = '100 frames generated. Movie selected for fitting.';
    } catch (e) {
      if (!controller.signal.aborted) status.textContent = e instanceof Error ? e.message : String(e);
    } finally {
      if (active === controller) {
        active = null;
        submit.disabled = false;
        again.hidden = false;
      }
    }
  }
  view.ontoggle = () => {
    if (!view.open) cancel();
    else if (download.hidden) void start();
  };
  again.onclick = () => void start();
  // Selecting a real file or changing its calibration takes priority over an in-flight example.
  function replaced(e: Event) {
    if ((e.target as Element).closest('label') === movie.closest('label')) {
      generated = null;
      estimate.hidden = true;
    }
    cancel();
  }
  inputs.addEventListener('drop', replaced, true);
  inputs.addEventListener('change', (e) => {
    if (!installing) replaced(e);
  });
  document.querySelector('#settings')!.addEventListener('input', cancel);
}
