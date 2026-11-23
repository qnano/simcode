import { VecEngine } from 'torch-web/gpu/ops';
import type { MovieIteration } from 'torch-dense/movie';

export function drawPsf(canvas: HTMLCanvasElement, pixels: Float32Array) {
  const side = Math.sqrt(pixels.length);
  canvas.width = canvas.height = side;
  const ctx = canvas.getContext('2d')!,
    image = ctx.createImageData(side, side);
  const max = Math.max(...pixels, 1e-12);
  pixels.forEach((p, i) => {
    const value = (255 * Math.max(0, p)) / max;
    image.data.set([value, value, value, 255], 4 * i);
  });
  ctx.putImageData(image, 0, 0);
}

export function plot(
  canvas: HTMLCanvasElement,
  rows: number[][],
  total: number,
  names: string[],
  xlabel: string,
) {
  const w = 410,
    h = 142,
    left = 55,
    right = w - 12,
    top = 27,
    bottom = h - 31;
  canvas.width = w * 2;
  canvas.height = h * 2;
  const c = canvas.getContext('2d')!;
  c.scale(2, 2);
  const colors = ['#196c76', '#aa4a20', '#704b99'];

  let lo = Infinity,
    hi = -Infinity;
  for (const row of rows)
    for (const value of row) {
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    }
  if (lo === hi) {
    lo -= 1;
    hi += 1;
  }
  const y = (v: number) => bottom - ((v - lo) / (hi - lo)) * (bottom - top);
  c.font = '12px system-ui';
  c.fillStyle = '#33454a';
  c.textAlign = 'right';
  for (const tick of [lo, (lo + hi) / 2, hi]) {
    c.fillText(Math.abs(tick) >= 1e4 ? tick.toExponential(1) : tick.toFixed(1), left - 5, y(tick) + 4);
    c.strokeStyle = '#dee6e5';
    c.beginPath();
    c.moveTo(left, y(tick));
    c.lineTo(right, y(tick));
    c.stroke();
  }
  c.textAlign = 'left';
  c.fillText('1', left, bottom + 18);
  c.fillText(xlabel, (left + right) / 2 - 18, bottom + 18);
  c.textAlign = 'right';
  c.fillText(String(total), right, bottom + 18);
  c.textAlign = 'left';
  names.forEach((name, j) => {
    c.fillStyle = c.strokeStyle = colors[j];
    c.fillText(name, left + j * 66, 15);
    c.lineWidth = 1.8;
    c.beginPath();
    rows.forEach((row, i) => {
      const x = left + (i * (right - left)) / Math.max(1, total - 1);
      if (i) c.lineTo(x, y(row[j]));
      else c.moveTo(x, y(row[j]));
    });
    c.stroke();
    if (rows.length === 1) c.fillRect(left - 1, y(rows[0][j]) - 1, 3, 3);
  });
}

export function liveEstimator() {
  let panel: HTMLElement,
    engine: VecEngine | null = null;
  let scoreStage = '',
    scores: number[][] = [],
    motion: number[][] = [],
    origin: number[] = [];
  return {
    start() {
      panel = document.querySelector<HTMLElement>('.estimator-live') ?? document.createElement('section');
      panel.className = 'estimator-live';
      document.querySelector('article')!.before(panel);
      panel.innerHTML =
        '<h2>Live estimator</h2><div class="estimate-grid"><figure><figcaption>Current PSF</figcaption><canvas class="psf" aria-label="Current fitted point PSF"></canvas><small class="parameters">Preparing optics…</small></figure><div><figure class="objective" hidden><figcaption>Optical search score</figcaption><canvas aria-label="Optical search score by trial"></canvas></figure><figure class="motion" hidden><figcaption>Estimated drift from frame 1 (nm)</figcaption><canvas aria-label="Estimated XYZ drift by frame"></canvas></figure></div></div>';
      scoreStage = '';
      scores = [];
      motion = [];
      origin = [];
    },
    async update(dev: GPUDevice, u: MovieIteration) {
      const m = u.model;
      engine ??= new VecEngine(
        dev,
        { ...m.optics, roisize: m.roisize, npupil: m.npupil, oversample: m.oversample, zernike_noll: m.noll },
        [],
      );
      engine.setZernike(m.zcoef);
      engine.setImages([{ x: 0, y: 0, ze: u.emitterHeightUm, f: u.focusUm, I: 1, bg: 0 }]);
      await engine.run(1, 'psf');
      drawPsf(panel.querySelector('.psf')!, await engine.readPsf(1));
      const z6 = m.noll.indexOf(6);
      const stage =
        u.stage === 'calibration'
          ? 'Stack iteration ' + u.index + '/' + u.total
          : u.stage === 'profile'
            ? 'Optical trial ' + u.index + '/' + u.total
            : u.stage === 'frame'
              ? 'Frame ' + u.index + '/' + u.total
              : 'Final mean focus';
      panel.querySelector('.parameters')!.textContent =
        stage +
        ' · focus relative to bead ' +
        Math.round((u.focusUm - u.emitterHeightUm) * 1000) +
        ' nm' +
        (z6 < 0 ? '' : ' · Z6 ' + m.zcoef[z6].toFixed(3) + ' waves RMS');
      if (u.score !== undefined) {
        if (scoreStage !== u.stage) {
          scores = [];
          scoreStage = u.stage;
        }
        scores.push([u.score]);
        const fig = panel.querySelector<HTMLElement>('.objective')!;
        fig.hidden = false;
        fig.querySelector('figcaption')!.textContent =
          u.stage === 'calibration'
            ? 'Stack fit · negative log likelihood per pixel'
            : 'Optical search score';
        plot(
          fig.querySelector('canvas')!,
          scores,
          u.total,
          [u.stage === 'calibration' ? 'NLL / px' : 'Score'],
          u.stage === 'calibration' ? 'Iteration' : 'Trial',
        );
      }
      if (u.driftNm) {
        if (!origin.length) origin = u.driftNm;
        motion.push(u.driftNm.map((v, i) => v - origin[i]));
        const fig = panel.querySelector<HTMLElement>('.motion')!;
        fig.hidden = false;
        plot(fig.querySelector('canvas')!, motion, u.total, ['X', 'Y', 'Z'], 'Frame');
      }
    },
    end() {
      engine?.destroy();
      engine = null;
    },
  };
}
