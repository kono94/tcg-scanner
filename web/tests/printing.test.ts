import { describe, expect, it } from 'vitest';
import { BatchSession, type BatchBackend, type BatchRecord, type BatchStore } from '../src/batch/session';
import type { SavedCrops } from '../src/collection/crops';
import type { PriceService } from '../src/prices/service';
import { PageSession, type Recognizer } from '../src/session/page';
import { boxCorners } from '../src/vision/quad';
import { Catalog, type CatalogCard } from '../src/recognition/catalog';
import { needsUserFirst, type SavedCard, type SavedPage } from '../src/collection/store';
import { applyPrinting, closeUpTarget, decideMatch, printingCodes } from '../src/recognition/policy';
import { combineReadings, ctcScore, printedForms, printingKey, readPrinting, stripTensor, ZONE, type Place, type PrintingReading, type Spots, type Strip } from '../src/recognition/printing';
import { DETECTOR_INPUT, gaps, REFERENCE_X, textBoxes } from '../src/recognition/print-line';
import { summarizeValue, type Quote } from '../src/recognition/value';

const CHARS = ['', ...'0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-. abcdefghijklmnopqrstuvwxyz'];
/** A strip that spells `text` clearly: one step per character with a blank after each. */
function strip(text: string, strength = 12): Strip {
  const steps = Math.max(1, text.length * 2), classes = CHARS.length, data = new Float32Array(steps * classes);
  for (let t = 0; t < steps; t++) {
    const hot = text.length && t % 2 === 0 ? CHARS.indexOf(text[t / 2]) : 0;
    const rest = Math.log(Math.exp(-strength) / (classes - 1));
    for (let c = 0; c < classes; c++) data[t * classes + c] = c === hot ? Math.log(1 - Math.exp(-strength)) : rest;
  }
  return { data, steps, classes };
}
/** The height a strip reads at a place on the card. */
const at = (p: Place, x: number) => p.y + 20 + p.slope * (x - p.x - 170);
/** A card with its code on the right and its edition on the left, at these heights. */
const printed = (code: [number, string] | null, edition: [number, string] | null) => async (places: Place[]) =>
  places.map((p) => { const text = p.x > 300 ? code : edition; return strip(text && Math.abs(text[0] - at(p, p.x > 300 ? 780 : 130)) <= 9 ? text[1] : ''); });
const CODES = ['STON-EN014', 'DPKB-EN020', 'SDK-001'];
const USUAL: Spots = { texts: [], gaps: [{ y: 983, slope: 0 }, { y: 913, slope: 0 }] }; // the print stands at 910
const read = (code: [number, string] | null, edition: [number, string] | null, spots = USUAL) => readPrinting(printed(code, edition), CHARS, CODES, spots);

describe('printing reader', () => {
  it('scores label sequences like a full enumeration of the alignments', () => {
    const p = [[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.4, 0.4, 0.2]];
    const s: Strip = { data: Float32Array.from(p.flat().map(Math.log)), steps: 3, classes: 3 };
    const total = (want: string) => {
      let sum = 0;
      for (let i = 0; i < 27; i++) {
        const path = [Math.floor(i / 9), Math.floor(i / 3) % 3, i % 3];
        if (path.filter((c, t) => c && path[t - 1] !== c).join('') === want) sum += path.reduce((m, c, t) => m * p[t][c], 1);
      }
      return Math.log(sum);
    };
    for (const labels of [[1], [1, 2], [1, 1], [2, 1, 2], []]) expect(ctcScore(s, labels)).toBeCloseTo(total(labels.join('')), 5);
  });

  it('knows how one printing is numbered in other languages', () => {
    expect(printedForms('STON-EN014').get('STON-DE014')).toBe('DE');
    expect(printedForms('SDK-001').get('SDK-G001')).toBe('G');
    expect(printedForms('AST-107').has('AST-DE107')).toBe(true);
    expect(['STON-DE014', 'STON-EN014', 'SDK-G001', 'SOI-DESE1'].map(printingKey)).toEqual(['STON-14', 'STON-14', 'SDK-1', 'SOI-SE1']);
  });

  it('reads code, language and edition', async () => {
    expect(await read([910, 'STON-DE014'], [910, '1. Auflage'])).toMatchObject({ code: 'STON-DE014', language: 'de', edition: '1st Edition', line: expect.closeTo(910 / 1257, 3), editionLine: expect.closeTo(910 / 1257, 3) });
    expect(await read([907, 'SDK-G001'], [912, 'LIMITIERTE AUFLAGE'])).toMatchObject({ code: 'SDK-G001', language: 'de', edition: 'Limited' });
  });

  it('reads the detected text first, with few strips', async () => {
    const places: Place[] = [], card = printed([910, 'STON-DE014'], [910, '1. Auflage']);
    const spots: Spots = { ...USUAL, texts: [{ left: 700, right: 860, y: 911, slope: 0.01 }, { left: 60, right: 820, y: 960, slope: 0 }, { left: 70, right: 190, y: 910, slope: 0 }] };
    expect(await readPrinting(async (p) => { places.push(...p); return card(p); }, CHARS, CODES, spots)).toMatchObject({ code: 'STON-DE014', edition: '1st Edition' });
    expect(places.map((p) => p.x)).toEqual([560, 30]); // one strip each; neither the card text nor the edition is taken for the code
  });

  it('calls a card Unlimited only where an edition would have been visible', async () => {
    expect((await read([910, 'STON-DE014'], null)).edition).toBe('Unlimited');
    expect((await read([910, 'STON-DE014'], null, { ...USUAL, texts: [{ left: 70, right: 190, y: 908, slope: 0 }] })).edition).toBeNull(); // some text stands there
    expect((await read([780, 'STON-DE014'], null, { texts: [], gaps: [{ y: 783, slope: 0 }] })).edition).toBeNull(); // wrong corners: it may be cut off
    expect((await read([910, 'STON-DE014'], null, { texts: [], gaps: [{ y: 920, slope: -0.14 }] })).edition).toBeNull();
    expect((await read(null, null)).edition).toBeNull(); // nothing readable at all
    expect((await read([910, 'STON-DE014'], [970, '1. Auflage'])).edition).toBe('Unlimited'); // not its line: effect text can look like it
  });

  it('follows the line of a tilted card to its edition', async () => {
    const spots: Spots = { texts: [], gaps: [{ y: 769, slope: -0.14 }] }, line = (x: number) => 766 - 0.14 * (x - REFERENCE_X);
    expect(await read([line(780), 'SDK-G001'], [line(130), '1. Auflage'], spots)).toMatchObject({ code: 'SDK-G001', language: 'de', edition: '1st Edition', editionLine: expect.closeTo(line(200) / 1257, 2) });
  });

  it('does not take a cut-off code against strips that show a complete other one', async () => {
    const spots: Spots = { texts: [], gaps: [{ y: 913, slope: 0 }, { y: 943, slope: 0 }, { y: 883, slope: 0 }] };
    const mixed = (other: string) => readPrinting(async (places) => places.map((p) => strip(p.x < 300 ? '' : at(p, 780) === 910 ? 'SDK-001' : at(p, 780) > 870 ? other : '')), CHARS, ['SDK-001'], spots);
    expect((await mixed('SDK-007')).code).toBeNull();
    expect((await mixed('')).code).toBe('SDK-001');
  });

  it('reads the edition also where no code is readable', async () => {
    expect(await read([910, 'RA01-DE033'], [910, '1. Auflage'])).toMatchObject({ code: null, language: null, edition: '1st Edition' });
    expect((await read([910, 'STON-DE015'], null)).code).toBeNull();
    expect(await read([910, 'STON-DE014'], [910, '1. Auflage'], { texts: [], gaps: [] })).toEqual({ code: null, language: null, edition: null });
  });

  it('finds the gap between picture frame and text box on a tilted card', () => {
    // Picture, card, text box with lines of text; the whole card falls by 0.06 per pixel.
    const data = new Uint8Array(ZONE.width * ZONE.height * 3);
    for (let y = 0; y < ZONE.height; y++) for (let x = 0; x < ZONE.width; x++) {
      const v = y + ZONE.y - 0.06 * (x + ZONE.x - REFERENCE_X), text = v > 945 && v % 28 < 12 && x % 9 < 4;
      data.set(v < 880 ? [60, (x * 7) % 90, 70] : v < 920 ? [200, 120, 60] : text ? [40, 40, 40] : [240, 220, 190], (y * ZONE.width + x) * 3);
    }
    const [best] = gaps({ width: ZONE.width, height: ZONE.height, data }, ZONE);
    expect(Math.abs(best.y - 900)).toBeLessThanOrEqual(10);
    expect(best.slope).toBeCloseTo(0.06, 5);
  });

  it('turns the map of the text detector into texts on the card', () => {
    const { width, height } = DETECTOR_INPUT, map = new Float32Array(width * height);
    for (let x = 480; x <= 600; x++) for (let d = -4; d <= 4; d++) map[(150 + Math.round((x - 540) * 0.1) + d) * width + x] = 0.9;
    map[10 * width + 10] = 0.9; // a speck
    const boxes = textBoxes(map, ZONE, ZONE);
    expect(boxes).toHaveLength(1);
    expect(boxes[0].left).toBeCloseTo(30 + 480 * 870 / 640, 1); expect(boxes[0].right).toBeCloseTo(30 + 600 * 870 / 640, 1);
    expect(boxes[0].y).toBeCloseTo(690 + 150 * 356 / 256, 0); expect(boxes[0].slope).toBeCloseTo(0.1 * (356 / 256) / (870 / 640), 2);
  });

  it('follows a slanted line', () => {
    // Brightness falls with the distance to a line of slope 0.07 through the middle of the strip.
    const data = new Uint8Array(ZONE.width * ZONE.height * 3), x0 = 560 - ZONE.x, y0 = 100;
    for (let y = 0; y < ZONE.height; y++) for (let x = 0; x < ZONE.width; x++) data.fill(Math.max(0, 250 - 10 * Math.abs(y - (y0 + 19.5 + 0.07 * (x - x0 - 169.5)))), (y * ZONE.width + x) * 3, (y * ZONE.width + x) * 3 + 3);
    const middle = (slope: number) => { const t = stripTensor({ width: ZONE.width, height: ZONE.height, data }, [{ x: 560, y: ZONE.y + y0, slope }]); return [5, 200, 400].map((x) => (t[24 * 408 + x] + 1) * 127.5); };
    middle(0.07).forEach((v) => expect(v).toBeGreaterThan(235));
    expect(Math.min(...middle(0))).toBeLessThan(160);
  });
});

const entry = (id: string, family: string, kind?: 'artwork'): CatalogCard =>
  ({ id, game: 'yugioh', language: 'en', cardId: id.split(':')[2], name: family, family, finish: id.split(':')[3] ?? '', printing: '', kind });
const catalog = new Catalog([entry('yugioh:en:1', 'a', 'artwork'), entry('yugioh:en:STON-EN014:C', 'a'), entry('yugioh:en:RP01-EN020:C', 'a'),
  entry('yugioh:en:2', 'b', 'artwork'), entry('yugioh:en:STON-EN025:C', 'b'), entry('yugioh:en:RA01-EN001:SR', 'b'), entry('yugioh:en:RA01-EN001:UR', 'b'),
  entry('yugioh:en:3', 'c', 'artwork'), entry('yugioh:en:MRD-001:C', 'c')]);
const hits = (...s: [string, number][]) => s.map(([identity, score], row) => ({ identity: `yugioh:en:${identity}`, score, row }));
const saw = (code: string | null, edition: PrintingReading['edition'] = null): PrintingReading => ({ code, language: code ? 'de' : null, edition });
const apply = (h: ReturnType<typeof hits>, r: PrintingReading) => applyPrinting(decideMatch(h, catalog, { preferredLanguage: 'en' }), h, r, catalog, 'en');
const q = (amount: number, finishes?: Quote['finishes']): Quote => ({ amount, currency: 'EUR', basis: 'x', asOf: '2026-12-29', source: 's', ...(finishes ? { finish: 'Unlimited', finishes } : {}) });

describe('several readings of one card', () => {
  const r = (code: string | null, edition: PrintingReading['edition']): PrintingReading => ({ code, language: null, edition });
  it('takes a code from one reading, an edition only from two that agree', () => {
    expect(combineReadings([])).toBeNull();
    expect(combineReadings([r(null, '1st Edition'), r('A-DE001', '1st Edition')])).toMatchObject({ code: 'A-DE001', edition: null });
    expect(combineReadings([r('A-DE001', '1st Edition'), r('A-DE001', null), r('A-DE001', '1st Edition')])).toMatchObject({ edition: '1st Edition' });
    expect(combineReadings([r('A-DE001', '1st Edition'), r('A-DE001', 'Unlimited'), r('A-DE001', 'Unlimited')])).toMatchObject({ edition: null });
  });
});

describe('versions narrowed by the reading', () => {
  const clear = hits(['1', 0.8], ['2', 0.4]), close = hits(['1', 0.5], ['2', 0.48], ['3', 0.2]);

  it('looks for the printings of the closest artworks only', () => {
    expect(printingCodes(clear, catalog)).toEqual(['STON-EN014', 'RP01-EN020']);
    expect(printingCodes(close, catalog)).toEqual(['STON-EN014', 'RP01-EN020', 'STON-EN025', 'RA01-EN001']);
    expect(printingCodes([], catalog)).toEqual([]);
  });

  it('settles the printing, and an unclear match with it', () => {
    expect(apply(clear, saw('STON-DE014'))).toMatchObject({ kind: 'matched', preferred: { cardId: 'STON-EN014' }, observedLanguage: 'de', unresolved: [] });
    expect(decideMatch(close, catalog, { preferredLanguage: 'en' }).kind).toBe('match-unclear');
    expect(apply(close, saw('STON-DE025'))).toMatchObject({ kind: 'matched', top: { identity: 'yugioh:en:2' }, preferred: { cardId: 'STON-EN025' } });
  });

  it('keeps several rarities of one code open', () => {
    const d = apply(hits(['2', 0.8]), saw('RA01-DE001'));
    expect(d.kind === 'matched' && [d.plausible.length, d.preferred?.kind, d.unresolved]).toEqual([2, 'artwork', ['printing']]);
  });

  it('prices the edition that was read, and keeps the potential while it is open', () => {
    const prices = new Map([['yugioh:en:STON-EN014:C', q(2, [{ finish: '1st Edition', amount: 90 }])], ['yugioh:en:RP01-EN020:C', q(1)]]);
    const value = (r: PrintingReading) => { const d = apply(clear, r); if (d.kind !== 'matched') throw new Error('no match'); return summarizeValue(d, prices); };
    expect(value(saw('STON-DE014', '1st Edition'))).toMatchObject({ likely: { amount: 90, assumed: false }, potential: null, cue: null });
    expect(value(saw('STON-DE014', 'Unlimited'))).toMatchObject({ likely: { amount: 2, assumed: false }, potential: null, cue: null });
    expect(value(saw('STON-DE014'))).toMatchObject({ likely: { amount: 2, assumed: true }, potential: { amount: 90 }, cue: { kind: 'check-variant' } });
    // The edition alone rules out the Unlimited price of a printing sold in both, not other printings.
    expect(value(saw(null, 'Unlimited'))).toMatchObject({ likely: { amount: 1 }, potential: { amount: 2 }, cue: null });
  });
});

describe('close-up of a saved card', () => {
  const near = hits(['1', 0.5], ['2', 0.48]);
  const target = (identity: string | null, checkedByUser = false) => closeUpTarget({ identity: identity && `yugioh:en:${identity}`, checkedByUser }, near, catalog).codes;

  it('looks for the printings of the known artwork, else of the closest ones', () => {
    expect(target('2')).toEqual(['STON-EN025', 'RA01-EN001']);
    expect(target('STON-EN014:C')).toEqual(['STON-EN014', 'RP01-EN020']);
    expect(target(null)).toEqual(['STON-EN014', 'RP01-EN020', 'STON-EN025', 'RA01-EN001']);
  });

  it('keeps a printing the user chose', () => {
    expect(target('STON-EN014:C', true)).toEqual(['STON-EN014']);
  });

  it('puts the cards with the most at stake first', () => {
    const card = (number: number, amount: number | null): SavedCard => ({ number, identity: null, name: null, cardId: null, state: 'needs-attention', languageAssumed: false, checkedByUser: false, thumb: null,
      value: amount === null ? null : { currency: 'EUR', preferred: 1, low: 1, high: 1, cue: true, potential: { id: 'x', finish: null, amount, converted: false } } });
    const page = { key: 'p', cards: [card(1, null), card(2, 30), card(3, 90)] } as unknown as SavedPage;
    expect(needsUserFirst([page]).map((n) => n.card.number)).toEqual([3, 2, 1]);
  });
});

describe('reading during a scan', () => {
  const prices: PriceService = { description: 'test', quotes: async (ids) => new Map(ids.map((id) => [id, id.includes('STON-EN014') ? q(2) : q(50)])) } as PriceService;
  const box = { cx: 200, cy: 200, w: 220, h: 160, angle: Math.PI / 2, score: 0.9 };
  const detected = { width: 1000, height: 800, boxes: [box], quads: [boxCorners(box)], ms: 1 };
  const bitmap = () => ({ width: 1000, height: 800, close() {} }) as unknown as ImageBitmap;
  const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0)); };
  const found = hits(['1', 0.8], ['2', 0.3]), quality = { shortSide: 200, glare: 0 };

  const single = (readPrinting: Recognizer['readPrinting']) => {
    const session = new PageSession({ detect: async () => detected, recognize: async () => ({ hits: found, quality, ms: { rectify: 1, embed: 1, search: 1 } }), readPrinting, release() {} },
      { catalog, prices, preferredLanguage: () => 'en' });
    return session;
  };
  const chosen = (s: PageSession) => { const d = s.page.instances[0].decision; return d?.kind === 'matched' ? d.preferred?.cardId : d?.kind; };

  it('settles the printing and its price in single mode', async () => {
    const asked: string[][] = [];
    const s = single(async (_source, codes) => { asked.push(codes); return saw('STON-DE014'); });
    await s.capture(bitmap());
    await settle();
    expect(asked).toEqual([['STON-EN014', 'RP01-EN020']]); // once
    expect(chosen(s)).toBe('STON-EN014');
    expect(s.page.instances[0].value).toMatchObject({ likely: { amount: 2 }, potential: null });
  });

  it('stays open when the reader fails, and never overrides the user', async () => {
    const broken = single(async () => { throw new Error('no model'); });
    await broken.capture(bitmap());
    await settle();
    expect(broken.page.instances[0]).toMatchObject({ state: 'confirmed', value: { potential: { amount: 50 } } });

    let answer!: (r: PrintingReading) => void;
    const late = single(() => new Promise((resolve) => { answer = resolve; }));
    await late.capture(bitmap());
    await settle();
    late.choose(late.page.instances[0].id, 'yugioh:en:RP01-EN020:C', true);
    answer(saw('STON-DE014'));
    await settle();
    expect(chosen(late)).toBe('RP01-EN020');
  });

  it('reads the stored strip in batch mode', async () => {
    let pages: SavedPage[] = [], batch: BatchRecord | null = null;
    const crops = new Map<string, SavedCrops>(), blob = (tag: string) => ({ tag }) as unknown as Blob, read: Blob[] = [];
    const store: BatchStore = {
      loadPages: () => structuredClone(pages), writePage: (p) => { pages = [...pages.filter((x) => x.key !== p.key), p]; return true; },
      patchCard: (key, n, patch) => { Object.assign(pages.find((p) => p.key === key)!.cards.find((c) => c.number === n)!, patch); return true; },
      removeCard() {}, putCrops: async (k, n, c) => { crops.set(`${k}#${n}`, c); return true; }, getCrops: async (k, n) => crops.get(`${k}#${n}`) ?? null,
      removeCrops: async () => {}, thumbUrl: async () => 'data:', loadBatch: () => batch, saveBatch: (b) => { batch = b; }, sessionId: () => 's',
    };
    const backend: BatchBackend = { detect: async () => detected, release() {}, failure: () => null, search: async () => found,
      extract: async (_id, _quad, zone) => ({ canonical: blob('c'), display: blob('d'), thumb: blob('t'), quality, ...(zone ? { zone: blob('zone') } : {}) }),
      readPrinting: async (zone) => { read.push(zone); return saw('STON-DE014', '1st Edition'); } };
    const session = new BatchSession(backend, store, { catalog, prices, preferredLanguage: () => 'en', bundleVersion: 'v1', games: () => ['yugioh'] });
    await session.capture(bitmap());
    await settle();
    expect(read).toEqual([{ tag: 'zone' }]);
    expect(pages[0].cards[0]).toMatchObject({ state: 'confirmed', identity: 'yugioh:en:STON-EN014:C', reading: { code: 'STON-DE014', language: 'de', edition: '1st Edition' } });
  });
});
