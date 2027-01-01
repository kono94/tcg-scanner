// Which printing a Yu-Gi-Oh! card is: the known printings of the matched artwork are scored on the
// image (contract yugioh-printing-v1; training/recognition/printing.py explains and measures it).
import type { RGBImage } from '../vision/image';

/** The part of the card kept for reading: x, y, width, height on the card warped to CARD. */
export const CARD = { width: 900, height: 1257 };
export const ZONE = { x: 30, y: 836, width: 830, height: 210 };
export const ROWS = 18, ROW_STEP = 10, ROW_HEIGHT = 40;
/** Strip columns relative to the zone. */
export const CODE_X = 490, EDITION_X = 0, STRIP_WIDTH = 340;
export const INPUT = { width: 408, height: 48 };

const MIN_MARGIN = 2, MAX_GAP = 5, EDGE_ROWS = 2, EDITION_ROWS = 3;
const REGIONS_NEW = ['EN', 'DE', 'FR', 'IT', 'ES', 'SP', 'PT'];
const REGIONS_OLD = ['', 'E', 'G', 'F', 'I', 'S', 'P', 'K', 'N', ...REGIONS_NEW];
const REGION_LANGUAGE: Record<string, string> = { '': 'en', EN: 'en', E: 'en', K: 'en', N: 'en', DE: 'de', G: 'de', FR: 'fr', F: 'fr',
  IT: 'it', I: 'it', ES: 'es', SP: 'es', S: 'es', PT: 'pt', P: 'pt' };
/** Edition (named like the price finish) -> its texts, and the gaps that accept it or rule it out. */
const EDITIONS = {
  '1st Edition': { texts: ['1. Auflage', '1st Edition', '1 Edition'], accept: 5, exclude: 16 },
  Limited: { texts: ['LIMITIERTE AUFLAGE', 'LIMITED EDITION'], accept: 24, exclude: 40 },
} as const;
export type Edition = keyof typeof EDITIONS | 'Unlimited';

/** What was read; null fields stay open. */
export interface PrintingReading {
  /** As printed, e.g. STON-DE014. */
  code: string | null;
  language: string | null;
  /** Height of the middle of the code's line on the card it was read from, 0..1; absent without a code. */
  line?: number;
  /** Collector number of a Pokémon card whose picture exists in several sets, e.g. 4/102; absent or null while open. */
  number?: string | null;
  edition: Edition | null;
  /** Reverse holo or not (Pokémon); absent or null while open. */
  reverse?: boolean | null;
  /** The versions `reverse` speaks about: a reader knows the reverse holo of its own sets only. */
  reverseOf?: string[];
}

/** Log probabilities of one strip: `steps` x `classes`. */
export interface Strip { data: Float32Array; steps: number; classes: number }
/** Reads the given rows of the code (right) or edition (left) column. */
export type ReadStrips = (column: 'code' | 'edition', rows: number[]) => Promise<Strip[]>;

/** Where the middle of a zone row lies on the card, 0..1. */
export const rowLine = (row: number) => (ZONE.y + row * ROW_STEP + ROW_HEIGHT / 2) / CARD.height;

/** Rows of one column of the zone as model input. */
export function stripTensor(zone: RGBImage, column: 'code' | 'edition', rows: readonly number[]): Float32Array {
  const x = column === 'code' ? CODE_X : EDITION_X;
  return stripsTensor(zone, rows.map((row) => ({ x, y: row * ROW_STEP })), { width: STRIP_WIDTH, height: ROW_HEIGHT }, INPUT);
}

/** Equal parts of an image as input of the text model: resized to `input` (bilinear), BGR, -1..1. */
export function stripsTensor(image: RGBImage, at: readonly { x: number; y: number }[], size: { width: number; height: number }, input: { width: number; height: number }): Float32Array {
  const { width: w, height: h } = input, plane = w * h, out = new Float32Array(at.length * 3 * plane);
  at.forEach(({ x: x0, y: y0 }, n) => {
    for (let y = 0; y < h; y++) {
      const v = Math.min(size.height - 1, Math.max(0, ((y + 0.5) * size.height) / h - 0.5)), top = Math.floor(v), fy = v - top, below = Math.min(size.height - 1, top + 1);
      for (let x = 0; x < w; x++) {
        const u = Math.min(size.width - 1, Math.max(0, ((x + 0.5) * size.width) / w - 0.5)), left = Math.floor(u), fx = u - left, right = Math.min(size.width - 1, left + 1);
        for (let c = 0; c < 3; c++) {
          const pixel = (yy: number, xx: number) => image.data[((y0 + yy) * image.width + x0 + xx) * 3 + 2 - c];
          const value = (pixel(top, left) * (1 - fx) + pixel(top, right) * fx) * (1 - fy) + (pixel(below, left) * (1 - fx) + pixel(below, right) * fx) * fy;
          out[(n * 3 + c) * plane + y * w + x] = value / 127.5 - 1;
        }
      }
    }
  });
  return out;
}

/**
 * One reading from several of the same card, whose corners were found a little differently each time.
 * The code of the first that has one; the edition needs two readings with that code that agree, and none that differ.
 */
export function combineReadings(readings: readonly PrintingReading[]): PrintingReading | null {
  const first = readings.find((r) => r.code) ?? readings[0];
  if (!first) return null;
  const editions = readings.filter((r) => r.code === first.code && r.edition).map((r) => r.edition);
  return { ...first, edition: first.code && editions.length > 1 && editions.every((e) => e === editions[0]) ? editions[0] : null };
}

function splitCode(code: string): [string, string, string] | null {
  const m = /^([A-Z0-9]+)-([A-Z]{1,2})?((?:SE|S|T)?\d+)$/.exec(code);
  return m ? [m[1], m[2] ?? '', m[3]] : null;
}

/** Set and number: the part of a code every language shares. */
export function printingKey(code: string): string {
  const p = splitCode(code);
  return p ? `${p[0]}-${p[2].replace(/^0+/, '')}` : code;
}

/** Every form an English catalog code is printed in, with its region letters. */
export function printedForms(code: string): Map<string, string> {
  const p = splitCode(code);
  return new Map(p ? (p[1].length < 2 ? REGIONS_OLD : REGIONS_NEW).map((r) => [`${p[0]}-${r}${p[2]}`, r]) : []);
}

const logAdd = (a: number, b: number) => (a > b ? a + Math.log1p(Math.exp(b - a)) : b === -Infinity ? a : b + Math.log1p(Math.exp(a - b)));

/** CTC log likelihood of a label sequence on one strip. */
export function ctcScore(strip: Strip, labels: readonly number[]): number {
  const n = 2 * labels.length + 1, { data, steps, classes } = strip;
  const at = (s: number) => (s % 2 ? labels[s >> 1] : 0);
  let a = new Float64Array(n).fill(-Infinity), next = new Float64Array(n);
  a[0] = data[0];
  if (n > 1) a[1] = data[at(1)];
  for (let t = 1; t < steps; t++) {
    for (let s = 0; s < n; s++) {
      let v = a[s];
      if (s > 0) v = logAdd(v, a[s - 1]);
      if (s > 1 && s % 2 && at(s) !== at(s - 2)) v = logAdd(v, a[s - 2]);
      next[s] = v + data[t * classes + at(s)];
    }
    [a, next] = [next, a];
  }
  return n > 1 ? logAdd(a[n - 1], a[n - 2]) : a[0];
}

/** Log likelihood of the best free reading of a strip. */
function freeScore({ data, steps, classes }: Strip): number {
  let sum = 0;
  for (let t = 0; t < steps; t++) {
    let best = -Infinity;
    for (let c = 0; c < classes; c++) best = Math.max(best, data[t * classes + c]);
    sum += best;
  }
  return sum;
}

export async function readPrinting(strips: ReadStrips, characters: readonly string[], codes: readonly string[]): Promise<PrintingReading & { row: number }> {
  const index = new Map(characters.map((c, i) => [c, i]));
  const labels = (text: string) => [...text].map((c) => index.get(c)!);
  const memo = { code: new Map<number, Strip>(), edition: new Map<number, Strip>() };
  const get = async (column: 'code' | 'edition', rows: number[]) => {
    const missing = rows.filter((r) => !memo[column].has(r));
    if (missing.length) (await strips(column, missing)).forEach((s, i) => memo[column].set(missing[i], s));
    return rows.map((r) => memo[column].get(r)!);
  };
  const every = Array.from({ length: ROWS }, (_, i) => i), half = every.filter((r) => r % 2 === 0);
  const forms = new Map(codes.flatMap((code) => [...printedForms(code)].map(([form, region]) => [form, { key: printingKey(code), language: REGION_LANGUAGE[region] }] as const)));

  const readCode = async (rows: number[]) => {
    const found = await get('code', rows);
    const peaks = [...forms].map(([form, f]) => {
      const seq = labels(form);
      let score = -Infinity, at = 0;
      found.forEach((s, i) => { const v = ctcScore(s, seq); if (v > score) { score = v; at = i; } });
      return { form, ...f, score, at };
    });
    if (!peaks.length) return null;
    const best = peaks.reduce((a, b) => (b.score > a.score ? b : a));
    const rival = (other: (p: (typeof peaks)[number]) => boolean) => peaks.reduce((m, p) => (other(p) ? Math.max(m, p.score) : m), -Infinity);
    if (best.score - rival((p) => p.key !== best.key) < MIN_MARGIN || freeScore(found[best.at]) - best.score > MAX_GAP) return null;
    const language = best.score - rival((p) => p.key === best.key && p.language !== best.language) >= MIN_MARGIN ? best.language : null;
    return { code: best.form, language, row: rows[best.at] };
  };
  const readEdition = async (rows: number[]): Promise<Edition | null> => {
    const found = await get('edition', rows);
    const gaps = Object.entries(EDITIONS).map(([name, e]) => {
      let score = -Infinity, at = 0;
      for (const text of e.texts) found.forEach((s, i) => { const v = ctcScore(s, labels(text)); if (v > score) { score = v; at = i; } });
      return { name: name as Edition, gap: freeScore(found[at]) - score, ...e };
    });
    const best = gaps.reduce((a, b) => (b.gap - b.accept < a.gap - a.accept ? b : a));
    return best.gap <= best.accept ? best.name : gaps.every((g) => g.gap >= g.exclude) ? 'Unlimited' : null;
  };

  // Every second row first; the ones between only while the code is open.
  const code = forms.size ? await readCode(half) ?? await readCode(every) : null;
  let edition = await readEdition(code ? every.filter((r) => Math.abs(r - code.row) <= EDITION_ROWS) : half);
  if (edition === 'Unlimited') {
    // Nothing found: it counts only on a readable card, away from the zone's edge, after a look at every row.
    const whole = code && code.row >= EDGE_ROWS && code.row < ROWS - EDGE_ROWS ? await readEdition(every) : null;
    edition = whole === 'Unlimited' ? whole : null; // the edition stands beside the code; elsewhere it may be effect text
  }
  return { code: code?.code ?? null, language: code?.language ?? null, edition, row: code?.row ?? -1 };
}
