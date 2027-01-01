// Which printing a Yu-Gi-Oh! card is: the known printings of the matched artwork are scored on the
// image (contract yugioh-printing-v2; training/recognition/printing.py explains and measures it).
import type { RGBImage } from '../vision/image';

/** The part of the card kept for reading: x, y, width, height on the card warped to CARD. */
export const CARD = { width: 900, height: 1257 };
export const ZONE = { x: 30, y: 690, width: 870, height: 356 };
/** The usual place: this many rows from here on, on a card whose corners are right. */
export const ROWS = 18, ROWS_TOP = 836, ROW_STEP = 10, ROW_HEIGHT = 40;
/** Strip columns on the card. */
export const CODE_X = 520, EDITION_X = 30, STRIP_WIDTH = 340;
/** The wide search for a code outside its usual place (wrong corners, tilted card): slanted strips over the whole zone. */
const WIDE_X = 560, WIDE_STEP = 20, SLOPES = [-0.07, 0.07], NEAR_SLOPES = [-0.14, -0.07, 0, 0.07, 0.14];
/** A line this steep at most connects the code and its edition. */
const MAX_SLOPE = 0.17;
/** A free reading that looks like a whole set code. */
const COMPLETE = /^[A-Z0-9]{3,4}-[A-Z]{0,2}\d{3}$/;
/** Letters read as the digits they look like, so IOC-090 and 10C-090 are the same code. */
const alike = (text: string) => text.replace(/[IOSBZ]/g, (c) => ({ I: '1', O: '0', S: '5', B: '8', Z: '2' })[c]!);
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
  /** The same for the edition, where it was seen on another height than the code. */
  editionLine?: number;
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
/** A strip on the card: its left edge, its top in the middle of its length, and how much its line falls per pixel. */
export interface Place { x: number; y: number; slope: number }
export type ReadStrips = (places: Place[]) => Promise<Strip[]>;

/** Where the middle of a strip lies on the card, 0..1. */
const lineOf = (place: Place) => (place.y + ROW_HEIGHT / 2) / CARD.height;

/** Strips of the zone as model input. */
export function stripTensor(zone: RGBImage, places: readonly Place[]): Float32Array {
  return stripsTensor(zone, places.map((p) => ({ x: p.x - ZONE.x, y: p.y - ZONE.y, slope: p.slope })), { width: STRIP_WIDTH, height: ROW_HEIGHT }, INPUT);
}

/** Equal parts of an image as input of the text model: resized to `input` (bilinear), BGR, -1..1. */
export function stripsTensor(image: RGBImage, at: readonly { x: number; y: number; slope?: number }[], size: { width: number; height: number }, input: { width: number; height: number }): Float32Array {
  const { width: w, height: h } = input, plane = w * h, out = new Float32Array(at.length * 3 * plane);
  at.forEach(({ x: x0, y: y0, slope = 0 }, n) => {
    for (let y = 0; y < h; y++) {
      const level = Math.min(size.height - 1, Math.max(0, ((y + 0.5) * size.height) / h - 0.5));
      for (let x = 0; x < w; x++) {
        const u = Math.min(size.width - 1, Math.max(0, ((x + 0.5) * size.width) / w - 0.5)), left = Math.floor(u), fx = u - left, right = Math.min(size.width - 1, left + 1);
        // A slanted strip follows its line, within the image; a level one stays within its own rows.
        const v = slope ? Math.min(image.height - 1 - y0, Math.max(-y0, level + slope * (u - (size.width - 1) / 2))) : level;
        const top = Math.floor(v), fy = v - top, below = Math.min(slope ? image.height - 1 - y0 : size.height - 1, top + 1);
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

export async function readPrinting(strips: ReadStrips, characters: readonly string[], codes: readonly string[]): Promise<PrintingReading> {
  const index = new Map(characters.map((c, i) => [c, i]));
  const labels = (text: string) => [...text].map((c) => index.get(c)!);
  const memo = new Map<string, Strip>(), name = (p: Place) => `${p.x}|${p.y}|${p.slope}`;
  const get = async (places: Place[]) => {
    const missing = places.filter((p) => !memo.has(name(p)));
    for (let i = 0; i < missing.length; i += ROWS) (await strips(missing.slice(i, i + ROWS))).forEach((s, k) => memo.set(name(missing[i + k]), s));
    return places.map((p) => memo.get(name(p))!);
  };
  const usual = (x: number) => (row: number): Place => ({ x, y: ROWS_TOP + row * ROW_STEP, slope: 0 });
  const every = Array.from({ length: ROWS }, (_, i) => i), half = every.filter((r) => r % 2 === 0);
  const forms = new Map(codes.flatMap((code) => [...printedForms(code)].map(([form, region]) => [form, { key: printingKey(code), language: REGION_LANGUAGE[region] }] as const)));

  const readCode = async (places: Place[], anywhere = false) => {
    const found = await get(places), texts = found.map((s) => freeText(s, characters)), readable = texts.map((t) => t.replace(/[^A-Z0-9-]/g, '').length >= 4);
    const peaks = [...forms].map(([form, f]) => {
      const seq = labels(form);
      let score = -Infinity, at = 0;
      found.forEach((s, i) => { const v = readable[i] ? ctcScore(s, seq) : -Infinity; if (v > score) { score = v; at = i; } });
      return { form, ...f, score, at };
    });
    if (!peaks.length || !readable.includes(true)) return { code: null, place: null };
    const best = peaks.reduce((a, b) => (b.score > a.score ? b : a));
    const rival = (other: (p: (typeof peaks)[number]) => boolean) => peaks.reduce((m, p) => (other(p) ? Math.max(m, p.score) : m), -Infinity);
    if (best.score - rival((p) => p.key !== best.key) < MIN_MARGIN || freeScore(found[best.at]) - best.score > MAX_GAP) return { code: null, place: places[best.at] };
    // A strip that cuts a code in half can fit another one. Where the place is not known, the strips that show it
    // must outnumber those that show a complete other code.
    if (anywhere) {
      const own = peaks.filter((p) => p.key === best.key), same = own.map((p) => labels(p.form)), names = new Set(own.map((p) => alike(p.form)));
      const shows = found.map((s, i) => readable[i] && freeScore(s) - Math.max(...same.map((l) => ctcScore(s, l))) <= MAX_GAP);
      if (shows.filter(Boolean).length <= texts.filter((t, i) => !shows[i] && COMPLETE.test(t) && !names.has(alike(t))).length) return { code: null, place: places[best.at] };
    }
    const language = best.score - rival((p) => p.key === best.key && p.language !== best.language) >= MIN_MARGIN ? best.language : null;
    return { code: best.form, language, place: places[best.at] };
  };
  const readEdition = async (places: Place[]): Promise<{ edition: Edition | null; place: Place }> => {
    const found = await get(places);
    const gaps = Object.entries(EDITIONS).map(([name, e]) => {
      let score = -Infinity, at = 0;
      for (const text of e.texts) found.forEach((s, i) => { const v = ctcScore(s, labels(text)); if (v > score) { score = v; at = i; } });
      return { name: name as Edition, gap: freeScore(found[at]) - score, place: places[at], ...e };
    });
    const best = gaps.reduce((a, b) => (b.gap - b.accept < a.gap - a.accept ? b : a));
    return { edition: best.gap <= best.accept ? best.name : gaps.every((g) => g.gap >= g.exclude) ? 'Unlimited' : null, place: best.place };
  };

  // The usual place: every second row first; the ones between only while the code is open.
  let code = await readCode(half.map(usual(CODE_X)));
  if (!code.code && forms.size) code = await readCode(every.map(usual(CODE_X)));
  if (!code.code && forms.size) {
    // A readable code counts wherever it stands: first above the usual place, where a tilted card has it, then
    // everywhere, then more closely around the best spot.
    const wide: Place[] = [];
    for (let y = ZONE.y; y + ROW_HEIGHT + 12 <= ZONE.y + ZONE.height; y += WIDE_STEP) for (const slope of SLOPES) wide.push({ x: WIDE_X, y, slope });
    let found = await readCode(wide.filter((p) => p.y < ROWS_TOP), true);
    if (!found.code) found = await readCode(wide, true);
    if (!found.code && found.place) {
      const { y } = found.place, near = [y - ROW_STEP, y, y + ROW_STEP].filter((v) => v >= ZONE.y).flatMap((v) => NEAR_SLOPES.map((slope): Place => ({ x: WIDE_X, y: v, slope })));
      found = await readCode([...wide, ...near.filter((p) => !wide.some((w) => name(w) === name(p)))], true);
    }
    if (found.code) {
      const { edition, place } = await readEdition(beside(found.place));
      return { code: found.code, language: found.language, line: lineOf(found.place), edition: edition === 'Unlimited' ? null : edition, ...(edition && edition !== 'Unlimited' ? { editionLine: lineOf(place) } : {}) };
    }
  }
  const row = code.code ? (code.place.y - ROWS_TOP) / ROW_STEP : -1;
  let { edition } = await readEdition((code.code ? every.filter((r) => Math.abs(r - row) <= EDITION_ROWS) : half).map(usual(EDITION_X)));
  if (edition === 'Unlimited') {
    // Nothing found: it counts only on a readable card, away from the edge of the usual place, after a look at every row.
    const whole = code.code && row >= EDGE_ROWS && row < ROWS - EDGE_ROWS ? (await readEdition(every.map(usual(EDITION_X)))).edition : null;
    edition = whole === 'Unlimited' ? whole : null; // the edition stands beside the code; elsewhere it may be effect text
  }
  return { code: code.code, language: code.code ? code.language : null, edition, ...(code.code ? { line: lineOf(code.place) } : {}) };
}

/** Where the edition can stand on a tilted card: every height whose line to the code is plausible, slanted like that line. */
function beside(code: Place): Place[] {
  const run = code.x - EDITION_X, places: Place[] = [];
  for (let y = ZONE.y; y + ROW_HEIGHT <= ZONE.y + ZONE.height; y += ROW_STEP) {
    const slope = (code.y - y) / run;
    if (Math.abs(slope) <= MAX_SLOPE) places.push({ x: EDITION_X, y, slope });
  }
  return places;
}

/** The most likely text of a strip, whatever it says. */
function freeText({ data, steps, classes }: Strip, characters: readonly string[]): string {
  let last = 0, text = '';
  for (let t = 0; t < steps; t++) {
    let best = 0;
    for (let c = 1; c < classes; c++) if (data[t * classes + c] > data[t * classes + best]) best = c;
    if (best && best !== last) text += characters[best];
    last = best;
  }
  return text;
}
