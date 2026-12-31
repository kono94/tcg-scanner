// The 1st Edition stamp of Pokémon cards (contract pokemon-stamp-v1; training/recognition/stamp.py explains and measures it).
import type { RGBImage } from '../vision/image';

/** Where a card carries the stamp: below the artwork, bottom left (Trainer) or top right (Energy). */
export type StampPlace = 'left' | 'bottom' | 'top';
export interface StampTemplate { width: number; height: number; /** Gray values, base64. */ template: string }

export const STAMP_CARD = { width: 630, height: 880 };
const SIZE = { width: 52, height: 49 }, REACH = 22;
const PLACES: Record<StampPlace, [number, number]> = { left: [29, 458], bottom: [108, 775], top: [521, 47] };
const SCALES = [0.94, 1, 1.06], BLURS = [0, 1.6];
const FOUND = 0.82, ABSENT = 0.6;
const MAX_SPREAD = 0.35, MAX_LIGHT = 220, MAX_GLARE = 0.02;
const BORDER_FROM = 5, BORDER_TO = 15, BORDER_MAX = 32, BORDER_CHANGE = 28;

interface Gray { width: number; height: number; data: Float32Array }

/** The looked-at part of the card warped to STAMP_CARD: from the nearest edge to beyond the stamp. */
export function stampRegion(place: StampPlace): { x: number; y: number; width: number; height: number } {
  const [px, py] = PLACES[place], x = place === 'left' ? 0 : px - REACH, y = place === 'top' ? 0 : py - REACH;
  return { x, y, width: px + SIZE.width + REACH - x, height: (place === 'bottom' ? STAMP_CARD.height : py + SIZE.height + REACH) - y };
}

/** The part of the region in which the stamp is searched, without the way to the card's edge. */
function searched(part: RGBImage, place: StampPlace): RGBImage {
  const region = stampRegion(place), left = PLACES[place][0] - REACH - region.x, top = PLACES[place][1] - REACH - region.y;
  const width = SIZE.width + 2 * REACH, height = SIZE.height + 2 * REACH, data = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) { const from = ((y + top) * part.width + left) * 3; data.set(part.data.subarray(from, from + width * 3), y * width * 3); }
  return { width, height, data };
}

/** Whether the yellow border beside the stamp has its usual width; if not, the card is cut off or framed wrongly. */
function framed(part: RGBImage, place: StampPlace): boolean {
  const lines = place === 'left' ? SIZE.height : SIZE.width;
  const at = (depth: number) => {
    const sum = [0, 0, 0];
    for (let i = REACH; i < REACH + lines; i++) {
      const [x, y] = place === 'left' ? [depth, i] : [i, place === 'top' ? depth : part.height - 1 - depth];
      for (let c = 0; c < 3; c++) sum[c] += part.data[(y * part.width + x) * 3 + c] / lines;
    }
    return sum;
  };
  const border = [0, 0, 0];
  for (let d = BORDER_FROM; d < BORDER_TO; d++) at(d).forEach((v, c) => { border[c] += v / (BORDER_TO - BORDER_FROM); });
  const [red, green, blue] = border;
  if (red < green || red - blue < 45 || green - blue < 25) return false;
  for (let d = BORDER_TO; d <= BORDER_MAX; d++) if (at(d).some((v, c) => Math.abs(v - border[c]) > BORDER_CHANGE)) return true;
  return false;
}

function gray({ data, width, height }: RGBImage): Gray {
  const out = new Float32Array(width * height);
  for (let i = 0; i < out.length; i++) out[i] = data[i * 3] * 0.299 + data[i * 3 + 1] * 0.587 + data[i * 3 + 2] * 0.114;
  return { width, height, data: out };
}

function resize(im: Gray, width: number, height: number): Gray {
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const v = Math.min(im.height - 1, Math.max(0, ((y + 0.5) * im.height) / height - 0.5)), y0 = Math.floor(v), y1 = Math.min(im.height - 1, y0 + 1);
    for (let x = 0; x < width; x++) {
      const u = Math.min(im.width - 1, Math.max(0, ((x + 0.5) * im.width) / width - 0.5)), x0 = Math.floor(u), x1 = Math.min(im.width - 1, x0 + 1);
      const row = (yy: number) => im.data[yy * im.width + x0] * (1 - u + x0) + im.data[yy * im.width + x1] * (u - x0);
      out[y * width + x] = row(y0) * (1 - v + y0) + row(y1) * (v - y0);
    }
  }
  return { width, height, data: out };
}

/** Gaussian blur with mirrored edges (cv2.GaussianBlur on float images). */
function blur(im: Gray, sigma: number): Gray {
  const radius = (Math.round(sigma * 8 + 1) | 1) >> 1;
  const kernel = Array.from({ length: 2 * radius + 1 }, (_, i) => Math.exp(-((i - radius) ** 2) / (2 * sigma * sigma)));
  const total = kernel.reduce((a, b) => a + b, 0);
  const mirror = (i: number, n: number) => { const p = 2 * (n - 1), m = ((i % p) + p) % p; return m < n ? m : p - m; };
  const pass = (src: Float32Array, step: number, n: number, other: number, otherStep: number) => {
    const out = new Float32Array(src.length);
    for (let o = 0; o < other; o++) for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) sum += src[o * otherStep + mirror(i + k, n) * step] * kernel[k + radius];
      out[o * otherStep + i * step] = sum / total;
    }
    return out;
  };
  return { ...im, data: pass(pass(im.data, 1, im.width, im.height, im.width), im.width, im.height, im.width, 1) };
}

/** Best normalised correlation of `t` anywhere in `im` (cv2 TM_CCOEFF_NORMED). */
function correlation(im: Gray, t: Gray): number {
  const n = t.data.length, mean = t.data.reduce((a, b) => a + b, 0) / n, centred = t.data.map((v) => v - mean);
  const norm = Math.sqrt(centred.reduce((a, b) => a + b * b, 0));
  let best = -1;
  for (let y = 0; y + t.height <= im.height; y++) for (let x = 0; x + t.width <= im.width; x++) {
    let sum = 0, squares = 0, product = 0;
    for (let j = 0; j < t.height; j++) {
      const from = (y + j) * im.width + x;
      for (let i = 0; i < t.width; i++) {
        const v = im.data[from + i];
        sum += v; squares += v * v; product += v * centred[j * t.width + i];
      }
    }
    const spread = squares - (sum * sum) / n;
    if (spread > 1e-3 * n) best = Math.max(best, product / (norm * Math.sqrt(spread)));
  }
  return best;
}

function templateForms({ width, height, template }: StampTemplate): Gray[] {
  const base: Gray = { width, height, data: Float32Array.from(atob(template), (c) => c.charCodeAt(0)) };
  return SCALES.flatMap((s) => { const t = resize(base, Math.round(width * s), Math.round(height * s)); return BLURS.map((b) => (b ? blur(t, b) : t)); });
}

function percentile(sorted: Float32Array, p: number): number {
  const at = (p / 100) * (sorted.length - 1), low = Math.floor(at);
  return sorted[low] + (sorted[Math.min(sorted.length - 1, low + 1)] - sorted[low]) * (at - low);
}

/** Whether a stamp would be visible: evenly lit, not bright, hardly a blown-out pixel. */
function readable(part: RGBImage, luma: Gray): boolean {
  let blown = 0;
  for (let i = 0; i < part.data.length; i += 3) if (part.data[i] > 240 && part.data[i + 1] > 240 && part.data[i + 2] > 240) blown++;
  const soft = blur(luma, 2), inner = new Float32Array(SIZE.width * SIZE.height);
  for (let y = 0; y < SIZE.height; y++) inner.set(soft.data.subarray((y + REACH) * soft.width + REACH, (y + REACH) * soft.width + REACH + SIZE.width), y * SIZE.width);
  inner.sort();
  return (percentile(inner, 95) - percentile(inner, 5)) / Math.max(percentile(inner, 50), 30) <= MAX_SPREAD
    && inner[inner.length - 1] <= MAX_LIGHT && blown / luma.data.length <= MAX_GLARE;
}

/** Reads the stamp in the `stampRegion` of a card. A null edition stays open: glare, a wrong frame, or a result in between. */
export function stampReader(template: StampTemplate): (part: RGBImage, place: StampPlace) => { score: number; edition: '1st Edition' | 'Unlimited' | null } {
  const forms = templateForms(template);
  return (region, place) => {
    const part = searched(region, place), luma = gray(part), score = Math.max(...forms.map((t) => correlation(luma, t)));
    return { score, edition: score >= FOUND ? '1st Edition' : score <= ABSENT && readable(part, luma) && framed(region, place) ? 'Unlimited' : null };
  };
}
