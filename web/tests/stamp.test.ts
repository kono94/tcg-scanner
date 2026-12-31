import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { BatchSession, type BatchBackend, type BatchStore } from '../src/batch/session';
import type { SavedPage } from '../src/collection/store';
import type { PriceService } from '../src/prices/service';
import { Catalog, type CatalogCard } from '../src/recognition/catalog';
import { applyPrinting, cardMarks, decideMatch } from '../src/recognition/policy';
import { stampReader, stampRegion, type StampPlace, type StampTemplate } from '../src/recognition/stamp';
import { finishRead, quoteForCard, summarizeValue, type Quote } from '../src/recognition/value';
import { PageSession } from '../src/session/page';
import { boxCorners } from '../src/vision/quad';

const folder = join(import.meta.dirname, '../../models/printing-reader'), parity = join(folder, 'pokemon-stamp-parity.json');

describe.skipIf(!existsSync(parity))('1st Edition stamp', () => {
  let read: ReturnType<typeof stampReader>;
  // A skipped describe still runs its body, so the file is read in a hook.
  beforeAll(() => { read = stampReader(JSON.parse(readFileSync(join(folder, 'pokemon-stamp.json'), 'utf8')) as StampTemplate); });

  it('scores and decides like the Python reader', () => {
    const rows = JSON.parse(readFileSync(parity, 'utf8')) as { card: string; place: StampPlace; window: string; score: number; edition: string | null }[];
    expect(new Set(rows.map((r) => r.place)).size).toBe(3);
    expect(new Set(rows.map((r) => r.edition)).size).toBe(3);
    for (const r of rows) {
      const { width, height } = stampRegion(r.place), got = read({ width, height, data: new Uint8Array(Buffer.from(r.window, 'base64')) }, r.place);
      expect(Math.abs(got.score - r.score), r.card).toBeLessThan(0.002);
      expect(got.edition, r.card).toBe(r.edition);
    }
  });

  it('rules the stamp out only on an evenly lit, correctly framed card', () => {
    const { width, height } = stampRegion('left');
    const part = (inner: number, border: number) => { // the yellow border is `border` pixels wide
      const data = new Uint8Array(width * height * 3).fill(inner);
      for (let y = 0; y < height; y++) for (let x = 0; x < border; x++) data.set([235, 200, 60], (y * width + x) * 3);
      return { width, height, data };
    };
    expect(read(part(120, 20), 'left').edition).toBe('Unlimited');
    expect(read(part(255, 20), 'left').edition).toBeNull(); // blown out
    expect(read(part(120, 0), 'left').edition).toBeNull(); // cut off
    expect(read(part(120, 50), 'left').edition).toBeNull(); // framed too wide
  });
});

const card = (language: string, cardId: string, more: Partial<CatalogCard> = {}): CatalogCard =>
  ({ id: `pokemon:${language}:${cardId}`, game: 'pokemon', language, cardId, name: cardId, family: `pokemon:${cardId}`, finish: 'unknown', printing: 'unknown', ...more });
const catalog = new Catalog([
  ...['en', 'de'].flatMap((l) => [card(l, 'base1-17', { reprint: 'base1-17', stamp: 'left' }), card(l, 'base4-21', { reprint: 'base1-17' })]),
  card('en', 'neo1-9', { stamp: 'left' }), card('en', 'sv1-1')]);
const hits = (...rows: [string, number][]) => rows.map(([id, score], row) => ({ identity: `pokemon:en:${id}`, score, row }));
const stamped = { code: null, language: null, edition: '1st Edition' as const }, plain = { ...stamped, edition: 'Unlimited' as const };
const quote = (amount: number, finish?: string, finishes?: [string, number][]): Quote => ({ amount, currency: 'EUR', basis: '', asOf: '', source: '', ...(finish ? { finish } : {}),
  ...(finishes ? { finishes: finishes.map(([f, a]) => ({ finish: f, amount: a })) } : {}) });
const base = quote(10, 'Normal', [['Shadowless', 40], ['1st Edition', 300]]), lugia = quote(321, 'Unlimited Holofoil', [['1st Edition Holofoil', 1219]]);
const quotes = new Map([['pokemon:en:base1-17', base], ['pokemon:de:base1-17', base], ['pokemon:en:base4-21', quote(4)], ['pokemon:de:base4-21', quote(4)], ['pokemon:en:neo1-9', lugia]]);
const decide = (found: ReturnType<typeof hits>, preferredLanguage = 'en') => decideMatch(found, catalog, { preferredLanguage, languageFromSetting: true });

describe('edition of a Pokémon card', () => {
  it('looks only at cards that can carry the stamp, their reprints included', () => {
    expect(cardMarks(decide(hits(['neo1-9', 0.8])), catalog)).toEqual(['left']);
    expect(cardMarks(decide(hits(['base4-21', 0.8], ['base1-17', 0.79])), catalog)).toEqual(['left']);
    expect(cardMarks(decide(hits(['sv1-1', 0.8])), catalog)).toEqual([]);
    expect(cardMarks(decide(hits(['neo1-9', 0.1])), catalog)).toEqual([]);
  });

  it('rules out the sets without a 1st Edition when the stamp is found', () => {
    const found = hits(['base4-21', 0.8], ['base1-17', 0.79]), before = decide(found, 'de');
    expect(before).toMatchObject({ preferred: { id: 'pokemon:de:base4-21' }, unresolved: ['finish', 'printing'] });
    const m = applyPrinting(before, found, stamped, catalog, 'de');
    if (m.kind !== 'matched') throw new Error(m.kind);
    expect(m.preferred?.id).toBe('pokemon:de:base1-17');
    expect(m.plausible.map((c) => c.id)).toEqual(['pokemon:de:base1-17']);
    expect(m.unresolved).toEqual(['finish']);
    expect(summarizeValue(m, quotes)).toMatchObject({ likely: { amount: 300, finish: '1st Edition', assumed: false }, potential: null, cue: null });
  });

  it('drops only the 1st Edition when there is no stamp', () => {
    const found = hits(['base1-17', 0.8], ['base4-21', 0.79]), m = applyPrinting(decide(found), found, plain, catalog, 'en');
    if (m.kind !== 'matched') throw new Error(m.kind);
    expect(m.plausible).toHaveLength(2);
    expect(summarizeValue(m, quotes)).toMatchObject({ likely: { amount: 10 }, potential: { amount: 40, finish: 'Shadowless' }, finishes: ['Normal', 'Shadowless', '1st Edition'] });
  });

  it('knows the holo names of both editions', () => {
    expect(quoteForCard(lugia, null, stamped)).toMatchObject({ amount: 1219, finish: '1st Edition Holofoil' });
    expect(quoteForCard(lugia, null, plain)).toMatchObject({ amount: 321, finish: 'Unlimited Holofoil' });
    expect(quoteForCard(lugia, '1st Edition Holofoil', plain)?.amount).toBe(1219); // the user's choice wins
    expect(finishRead(['Normal', 'Shadowless', '1st Edition'], plain)).toBeUndefined();
    expect(finishRead(['1st Edition', 'Limited'], plain)).toBeUndefined();
    expect(quoteForCard(quote(5, '1st Edition', [['Limited', 9]]), null, plain)?.amount).toBe(5);
  });
});

describe('reading the stamp during a scan', () => {
  const prices = { description: 'test', quotes: async (ids: string[]) => new Map(ids.map((id) => [id, quotes.get(id) ?? null])) } as unknown as PriceService;
  const box = { cx: 200, cy: 200, w: 220, h: 160, angle: Math.PI / 2, score: 0.9 }, quality = { shortSide: 200, glare: 0 };
  const detected = { width: 1000, height: 800, boxes: [box], quads: [boxCorners(box)], ms: 1 };
  const bitmap = () => ({ width: 1000, height: 800, close() {} }) as unknown as ImageBitmap;
  const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0)); };
  const found = hits(['neo1-9', 0.8], ['sv1-1', 0.3]);

  it('settles the price in single mode', async () => {
    const asked: string[] = [];
    const s = new PageSession({ detect: async () => detected, recognize: async () => ({ hits: found, quality, ms: { rectify: 1, embed: 1, search: 1 } }), readMark: async (_s, place) => { asked.push(String(place)); return stamped; }, release() {} },
      { catalog, prices, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    await settle();
    expect(asked).toEqual(['left']);
    expect(s.page.instances[0].value).toMatchObject({ likely: { amount: 1219, assumed: false }, cue: null });
  });

  it('does not look on a card that reaches the edge of the image', async () => {
    const asked: string[] = [];
    const s = new PageSession({ detect: async () => detected, recognize: async () => ({ hits: found, quality: { ...quality, cut: true }, ms: { rectify: 1, embed: 1, search: 1 } }), readMark: async (_s, place) => { asked.push(String(place)); return plain; }, release() {} },
      { catalog, prices, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    await settle();
    expect(asked).toEqual([]);
    expect(s.page.instances[0].value).toMatchObject({ potential: { amount: 1219 } });
  });

  it('reads the stored display crop in batch mode', async () => {
    let pages: SavedPage[] = [];
    const blob = (tag: string) => ({ tag }) as unknown as Blob, read: Blob[] = [];
    const store: BatchStore = {
      loadPages: () => structuredClone(pages), writePage: (p) => { pages = [p]; return true; },
      patchCard: (_key, n, patch) => { Object.assign(pages[0].cards.find((c) => c.number === n)!, patch); return true; },
      removeCard() {}, putCrops: async () => true, getCrops: async () => ({ canonical: blob('c'), display: blob('d') }),
      removeCrops: async () => {}, thumbUrl: async () => 'data:', loadBatch: () => null, saveBatch: () => {}, sessionId: () => 's',
    };
    const backend: BatchBackend = { detect: async () => detected, release() {}, failure: () => null, search: async () => found,
      extract: async () => ({ canonical: blob('c'), display: blob('d'), thumb: blob('t'), quality }), readMark: async (display) => { read.push(display); return plain; } };
    await new BatchSession(backend, store, { catalog, prices, preferredLanguage: () => 'en', bundleVersion: 'v1', games: () => ['pokemon'] }).capture(bitmap());
    await settle();
    expect(read).toEqual([{ tag: 'd' }]);
    expect(pages[0].cards[0]).toMatchObject({ state: 'confirmed', reading: { edition: 'Unlimited' }, checkVariant: false });
  });
});
