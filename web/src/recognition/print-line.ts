// Finds the line with set code and edition of a Yu-Gi-Oh! card, so that few strips have to be read
// (training/recognition/print_line.py explains and measures it). Positions are on the card warped to printing.CARD.
import type { RGBImage } from '../vision/image';

/** A line on the card: its height at x = REFERENCE_X and how much it falls per pixel. */
export interface Line { y: number; slope: number }
/** A text on the card: its ends, its height in the middle and its slope. */
export interface TextBox { left: number; right: number; y: number; slope: number }
type Origin = { x: number; y: number };

export const REFERENCE_X = 700;
export const DETECTOR_INPUT = { width: 640, height: 256 };
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225]; // on BGR, as PP-OCR trains it
const TEXT = 0.15, MIN_PIXELS = 20;
const SLOPES = Array.from({ length: 21 }, (_, i) => (i - 10) * 0.02);
const PARTS = 8, GAPS = 6, GAP_DISTANCE = 7;
/** Empty on every card: between edition and code. */
const MIDDLE = [400, 620];

const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));

/** The zone as input of the text detector: resized (bilinear), BGR, normalized. */
export function detectorTensor(zone: RGBImage): Float32Array {
  const { width: w, height: h } = DETECTOR_INPUT, plane = w * h, out = new Float32Array(3 * plane), { width, height, data } = zone;
  for (let y = 0; y < h; y++) {
    const v = clamp(((y + 0.5) * height) / h - 0.5, 0, height - 1), top = Math.floor(v), fy = v - top, below = Math.min(height - 1, top + 1);
    for (let x = 0; x < w; x++) {
      const u = clamp(((x + 0.5) * width) / w - 0.5, 0, width - 1), left = Math.floor(u), fx = u - left, right = Math.min(width - 1, left + 1);
      for (let c = 0; c < 3; c++) {
        const at = (yy: number, xx: number) => data[(yy * width + xx) * 3 + 2 - c];
        const value = (at(top, left) * (1 - fx) + at(top, right) * fx) * (1 - fy) + (at(below, left) * (1 - fx) + at(below, right) * fx) * fy;
        out[c * plane + y * w + x] = (value / 255 - MEAN[c]) / STD[c];
      }
    }
  }
  return out;
}

/** Every connected text in the detector's map (DETECTOR_INPUT) of a zone of this size. */
export function textBoxes(map: Float32Array, zone: { width: number; height: number }, origin: Origin): TextBox[] {
  const { width: w, height: h } = DETECTOR_INPUT, seen = new Uint8Array(w * h), sx = zone.width / w, sy = zone.height / h, boxes: TextBox[] = [];
  for (let start = 0; start < map.length; start++) {
    if (seen[start] || map[start] <= TEXT) continue;
    const pixels = [start];
    seen[start] = 1;
    for (let i = 0; i < pixels.length; i++) {
      const px = pixels[i] % w, py = (pixels[i] - px) / w;
      for (let y = Math.max(0, py - 1); y <= Math.min(h - 1, py + 1); y++) {
        for (let x = Math.max(0, px - 1); x <= Math.min(w - 1, px + 1); x++) {
          const at = y * w + x;
          if (!seen[at] && map[at] > TEXT) { seen[at] = 1; pixels.push(at); }
        }
      }
    }
    if (pixels.length < MIN_PIXELS) continue;
    let sumX = 0, sumY = 0, left = Infinity, right = -Infinity;
    for (const p of pixels) { const x = (p % w) * sx; sumX += x; sumY += Math.floor(p / w) * sy; left = Math.min(left, x); right = Math.max(right, x); }
    const meanX = sumX / pixels.length, meanY = sumY / pixels.length;
    let spread = 0, shared = 0;
    for (const p of pixels) { const x = (p % w) * sx - meanX; spread += x * x; shared += x * (Math.floor(p / w) * sy - meanY); }
    const slope = spread / pixels.length > 100 ? shared / spread : 0;
    boxes.push({ left: left + origin.x, right: right + origin.x, y: meanY + slope * ((left + right) / 2 - meanX) + origin.y, slope });
  }
  return boxes;
}

/**
 * The most likely lines by the card's frame, best first: the gap between picture frame and text box is two long edges
 * with nothing between them in the middle of the card. Works on half the resolution; needs no print that can be seen.
 */
export function gaps(zone: RGBImage, origin: Origin): Line[] {
  const w = zone.width >> 1, h = zone.height >> 1, half = new Float32Array(w * h * 3), grey = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    const at = (2 * y * zone.width + 2 * x) * 3 + c, below = at + zone.width * 3;
    const v = (zone.data[at] + zone.data[at + 3] + zone.data[below] + zone.data[below + 3]) / 4;
    half[(y * w + x) * 3 + c] = v;
    grey[y * w + x] += v / 3;
  }
  const smooth = new Float32Array(w * h * 3), step = new Float32Array(w * h * 3), busy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    let sum = 0;
    for (let d = -2; d <= 2; d++) sum += half[(y * w + clamp(x + d, 0, w - 1)) * 3 + c];
    smooth[(y * w + x) * 3 + c] = sum / 5;
  }
  const row = w * 3;
  for (let i = row; i < smooth.length - row; i++) step[i] = clamp(smooth[i + row] - smooth[i - row], -40, 40);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (x > 0 && x < w - 1) busy[i] += Math.abs(grey[i + 1] - grey[i - 1]);
    if (y > 0 && y < h - 1) busy[i] += Math.abs(grey[i + w] - grey[i - w]);
  }
  const reference = (REFERENCE_X - origin.x) / 2, part = Math.floor((w - 40) / PARTS), from = (MIDDLE[0] - origin.x) >> 1, to = (MIDDLE[1] - origin.x) >> 1;
  const scores = new Float32Array(SLOPES.length * h);
  const parts = new Float64Array(PARTS * 3), along = new Float64Array(PARTS), middle = new Float32Array(to - from), edge = new Float64Array(h), noise = new Float64Array(h);
  const shiftOf = (slope: number, start: number, count: number) => Int32Array.from({ length: count }, (_, i) => Math.floor(slope * (start + i - reference) + 0.5));
  SLOPES.forEach((slope, s) => {
    const across = shiftOf(slope, 20, part * PARTS), inside = shiftOf(slope, from, to - from);
    for (let y = 0; y < h; y++) {
      parts.fill(0);
      for (let i = 0; i < across.length; i++) {
        const yy = y + across[i];
        if (yy < 0 || yy >= h) continue;
        const at = (yy * w + 20 + i) * 3, p = Math.floor(i / part) * 3;
        parts[p] += step[at]; parts[p + 1] += step[at + 1]; parts[p + 2] += step[at + 2];
      }
      const mean = [0, 1, 2].map((c) => { let sum = 0; for (let p = 0; p < PARTS; p++) sum += parts[p * 3 + c] / part; return sum / PARTS; });
      const length = Math.hypot(...mean) + 1e-6;
      for (let p = 0; p < PARTS; p++) along[p] = (parts[p * 3] * mean[0] + parts[p * 3 + 1] * mean[1] + parts[p * 3 + 2] * mean[2]) / part / length;
      along.sort(); // the weaker half of the parts counts: an edge runs across the card
      edge[y] = clamp((along[1] + along[2] + along[3] + along[4]) / 4, 0, 40);
      for (let i = 0; i < middle.length; i++) middle[i] = busy[clamp(y + inside[i], 0, h - 1) * w + from + i];
      middle.sort();
      const low = middle.length >> 2, high = middle.length - Math.floor(middle.length / 10);
      let sum = 0;
      for (let i = low; i < high; i++) sum += middle[i];
      noise[y] = sum / (high - low);
    }
    const most = (a: number, b: number) => { let best = 0; for (let y = Math.max(0, a); y < Math.min(h, b); y++) best = Math.max(best, edge[y]); return best; };
    for (let y = 0; y < h; y++) {
      const a = Math.max(0, y - 3), b = Math.min(h, y + 4);
      let sum = 0;
      for (let i = a; i < b; i++) sum += noise[i];
      scores[s * h + y] = Math.sqrt(most(y - 11, y - 4) * most(y + 5, y + 14)) / ((0.5 * sum) / (b - a) + 3);
    }
  });
  const found: Line[] = [], free = new Uint8Array(h).fill(1);
  while (found.length < GAPS) {
    let best = -1;
    for (let i = 0; i < scores.length; i++) if (free[i % h] && (best < 0 || scores[i] > scores[best])) best = i;
    if (best < 0) break;
    const y = best % h;
    found.push({ y: 2 * y + origin.y, slope: SLOPES[(best - y) / h] });
    free.fill(0, Math.max(0, y - GAP_DISTANCE + 1), y + GAP_DISTANCE);
  }
  return found;
}
