import { frameCount, generateMovie, size } from './generate';
import type { Acquisition } from './settings';
import './example.css';

export function installMovieExample(settings: () => Acquisition) {
  const inputs = document.querySelector<HTMLElement>('#inputs')!;
  const movie = inputs.querySelector<HTMLInputElement>('input[type=file]')!;
  const submit = inputs.closest('form')!.querySelector<HTMLButtonElement>('button')!;
  const view = document.createElement('details');
  view.className = 'movie-example';
  view.innerHTML =
    '<summary>Example: randomly generated bead movie</summary><div class="example-content"><canvas aria-label="Live preview of generated bead frames"></canvas><div><p>400 × 400 pixels · 100 frames · 12,000 beads</p><p class="frame-status" aria-live="polite"></p><progress aria-label="Movie generation progress"></progress><p><input type="button" value="Generate again" hidden> <a download="random-bead-movie.tif" hidden>Download TIFF</a></p></div></div>';
  inputs.after(view);
  const canvas = view.querySelector('canvas')!,
    g = canvas.getContext('2d')!;
  canvas.width = canvas.height = size;
  const image = g.createImageData(size, size);
  const progress = view.querySelector('progress')!,
    status = view.querySelector<HTMLElement>('.frame-status')!;
  const again = view.querySelector('input')!,
    download = view.querySelector('a')!;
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
    progress.value = 0;
    status.textContent = 'Preparing vectorial PSF…';
    g.clearRect(0, 0, size, size);
    try {
      const s = settings();
      let ceiling = 1;
      const file = await generateMovie(s, controller.signal, (frame, t) => {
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
  inputs.addEventListener('drop', cancel, true);
  inputs.addEventListener('change', () => {
    if (!installing) cancel();
  });
  document.querySelector('#settings')!.addEventListener('input', cancel);
}
