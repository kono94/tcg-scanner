// Which printing a Yu-Gi-Oh! card is: the known printings of the matched artwork are scored on the
// image (contract yugioh-printing-v3; training/recognition/printing.py explains and measures it).
import type { RGBImage } from '../vision/image';
import { REFERENCE_X, type Line, type TextBox } from './print-line';

/** The part of the card kept for reading: x, y, width, height on the card warped to CARD. */
export const CARD = { width: 900, height: 1257 };
export const ZONE = { x: 30, y: 690, width: 870, height: 356 };
const ROW_HEIGHT = 40, STRIP_WIDTH = 340, EDITION_X = 30;
/** A detected text this wide whose middle lies right of `from` can be the code. */
const CODE_TEXT = { min: 70, max: 270, from: 520, slope: 0.25 };
/** The gaps to read and how, tried in this order while the code is open: which, left edge of the strip, offsets. */
const GAP_STAGES = [{ from: 0, to: 3, x: 540, offsets: [0] }, { from: 0, to: 3, x: 560, offsets: [-5, 5] }, { from: 3, to: 6, x: 540, offsets: [0] }];
/** A code that is nearly accepted is read again closely around its strip: shifts of left edge, height and slope. */
const NEARLY = 10, CLOSER = [[-20, 0, 0], [-40, 0, 0], [0, -3, 0], [0, 3, 0], [-20, 0, -0.03], [-20, 0, 0.03]];
/** The print stands a little above the middle of the gap. */
const PRINT_OFFSET = -3;
const SAME_LINE = 10;
/** Where the line lies on a card with right corners; elsewhere the edition may be cut off. */
const USUAL = { from: 876, to: 1006, slope: 0.08 };
/** A free reading that looks like a whole set code. */
const COMPLETE = /^[A-Z0-9]{3,4}-[A-Z]{0,2}\d{3}$/;
/** Letters read as the digits they look like, so IOC-090 and 10C-090 are the same code. */
const alike = (text: string) => text.replace(/[IOSBZ]/g, (c) => ({ I: '1', O: '0', S: '5', B: '8', Z: '2' })[c]!);
export const INPUT = { width: 408, height: 48 };

const MIN_MARGIN = 2, MAX_GAP = 5;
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
  /** The same for the edition, where its text was seen. */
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
/** Where code and edition can stand: the detected texts, and the gaps between picture frame and text box, best first. */
export interface Spots { texts: readonly TextBox[]; gaps: readonly Line[] }

/** The strip whose middle runs along a line. */
const stripOn = (line: Line, x: number, offset = 0): Place =>
  ({ x, y: Math.floor(line.y + offset - ROW_HEIGHT / 2 + line.slope * (x + STRIP_WIDTH / 2 - REFERENCE_X) + 0.5), slope: line.slope });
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
        // A strip follows its line, within the image.
        const v = Math.min(image.height - 1 - y0, Math.max(-y0, level + slope * (u - (size.width - 1) / 2)));
        const top = Math.floor(v), fy = v - top, below = Math.min(image.height - 1 - y0, top + 1);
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

export async function readPrinting(strips: ReadStrips, characters: readonly string[], codes: readonly string[], { texts, gaps }: Spots): Promise<PrintingReading> {
  const index = new Map(characters.map((c, i) => [c, i]));
  const labels = (text: string) => [...text].map((c) => index.get(c)!);
  const memo = new Map<string, Strip>(), name = (p: Place) => `${p.x}|${p.y}|${p.slope}`;
  const get = async (places: readonly Place[]) => {
    const missing = places.filter((p) => !memo.has(name(p)));
    if (missing.length) (await strips(missing)).forEach((s, k) => memo.set(name(missing[k]), s));
    return places.map((p) => memo.get(name(p))!);
  };
  const forms = new Map(codes.flatMap((code) => [...printedForms(code)].map(([form, region]) => [form, { key: printingKey(code), language: REGION_LANGUAGE[region] }] as const)));

  const readCode = async (places: readonly Place[]) => {
    const found = await get(places), read = found.map((s) => freeText(s, characters)), readable = read.map((t) => t.replace(/[^A-Z0-9-]/g, '').length >= 4);
    const peaks = [...forms].map(([form, f]) => {
      const seq = labels(form);
      let score = -Infinity, at = 0;
      found.forEach((s, i) => { const v = readable[i] ? ctcScore(s, seq) : -Infinity; if (v > score) { score = v; at = i; } });
      return { form, ...f, score, at };
    });
    const open = { code: null, language: null, at: 0, nearly: false };
    if (!readable.includes(true)) return open;
    const best = peaks.reduce((a, b) => (b.score > a.score ? b : a)), gap = freeScore(found[best.at]) - best.score;
    const rival = (other: (p: (typeof peaks)[number]) => boolean) => peaks.reduce((m, p) => (other(p) ? Math.max(m, p.score) : m), -Infinity);
    const clear = best.score - rival((p) => p.key !== best.key) >= MIN_MARGIN;
    if (!clear || gap > MAX_GAP) return { ...open, at: best.at, nearly: clear && gap <= NEARLY };
    // A strip that cuts a code in half can fit another one: the strips that show it must outnumber those that show a complete other code.
    const own = peaks.filter((p) => p.key === best.key), same = own.map((p) => labels(p.form)), names = new Set(own.map((p) => alike(p.form)));
    const shows = found.map((s) => freeScore(s) - Math.max(...same.map((l) => ctcScore(s, l))) <= MAX_GAP);
    if (shows.filter(Boolean).length <= read.filter((t, i) => !shows[i] && COMPLETE.test(t) && !names.has(alike(t))).length) return { ...open, at: best.at, nearly: true };
    const language = best.score - rival((p) => p.key === best.key && p.language !== best.language) >= MIN_MARGIN ? best.language : null;
    return { code: best.form, language, at: best.at, nearly: false };
  };
  const readEdition = async (places: readonly Place[]): Promise<{ edition: Edition | null; place: Place }> => {
    const found = await get(places);
    const results = Object.entries(EDITIONS).map(([name, e]) => {
      let score = -Infinity, at = 0;
      for (const text of e.texts) found.forEach((s, i) => { const v = ctcScore(s, labels(text)); if (v > score) { score = v; at = i; } });
      return { name: name as Edition, gap: freeScore(found[at]) - score, place: places[at], ...e };
    });
    const best = results.reduce((a, b) => (b.gap - b.accept < a.gap - a.accept ? b : a));
    return { edition: best.gap <= best.accept ? best.name : results.every((g) => g.gap >= g.exclude) ? 'Unlimited' : null, place: best.place };
  };
  const seen = ({ edition, place }: { edition: Edition | null; place: Place }) => (edition && edition !== 'Unlimited' ? { edition, editionLine: lineOf(place) } : { edition: null });

  const tried: { place: Place; line: Line }[] = [];
  const add = (more: typeof tried) => more.forEach((m) => { if (!tried.some((t) => name(t.place) === name(m.place))) tried.push(m); });
  /** Reads these strips with all before; a code that is nearly accepted is looked at more closely. */
  const look = async (more: typeof tried) => {
    add(more);
    if (!tried.length) return null;
    let found = await readCode(tried.map((t) => t.place));
    if (found.nearly) {
      const { place: { x, y, slope }, line } = tried[found.at];
      add(CLOSER.map(([dx, dy, turn]) => ({ place: { x: x + dx, y: y + dy, slope: slope + turn }, line })));
      found = await readCode(tried.map((t) => t.place));
    }
    return found.code ? { code: found.code, language: found.language, ...tried[found.at] } : null;
  };
  const printed = (gap: Line): Line => ({ y: gap.y + PRINT_OFFSET, slope: gap.slope });
  let code: Awaited<ReturnType<typeof look>> = null;
  if (forms.size) {
    code = await look(texts.filter((t) => t.right - t.left >= CODE_TEXT.min && t.right - t.left <= CODE_TEXT.max && (t.left + t.right) / 2 > CODE_TEXT.from && Math.abs(t.slope) < CODE_TEXT.slope).map((t) => {
      const middle = (t.left + t.right) / 2, own = { y: t.y + t.slope * (REFERENCE_X - middle), slope: t.slope };
      // The gap around a text knows its slope better than the short text itself.
      const near = gaps.map(printed).find((g) => Math.abs(g.y - own.y) <= SAME_LINE);
      return { place: stripOn(own, Math.floor(Math.min(560, Math.max(480, middle - STRIP_WIDTH / 2)))), line: near ?? own };
    }));
    for (const { from, to, x, offsets } of GAP_STAGES) {
      if (code) break;
      code = await look(gaps.slice(from, to).flatMap((g) => offsets.map((d) => ({ place: stripOn(g, x, PRINT_OFFSET + d), line: printed(g) }))));
    }
  }
  if (!code) return { code: null, language: null, ...(gaps.length ? seen(await readEdition(gaps.slice(0, 3).map((g) => stripOn(printed(g), EDITION_X)))) : { edition: null }) };
  const { line } = code;
  let edition = await readEdition([stripOn(line, EDITION_X)]);
  if (!edition.edition || edition.edition === 'Unlimited') edition = await readEdition([0, -8, 8].map((d) => stripOn(line, EDITION_X, d)));
  // Nothing found: it counts only where an edition would have been seen, and no text was.
  const unlimited = edition.edition === 'Unlimited' && line.y >= USUAL.from && line.y <= USUAL.to && Math.abs(line.slope) <= USUAL.slope &&
    !texts.some((t) => t.left < EDITION_X + STRIP_WIDTH && Math.abs(t.y - line.y - line.slope * ((t.left + t.right) / 2 - REFERENCE_X)) <= SAME_LINE);
  return { code: code.code, language: code.language, line: lineOf(code.place), ...(unlimited ? { edition: 'Unlimited' as const } : seen(edition)) };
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
