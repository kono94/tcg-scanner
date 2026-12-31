import { describe, expect, it } from 'vitest';
import { Catalog, type CatalogCard } from '../src/recognition/catalog';
import { applyPrinting, cardMarks, decideMatch, lastingReading, readMarks, userChoiceMatch } from '../src/recognition/policy';
import { reverseFromPattern } from '../src/recognition/foil-pattern';
import { logoTensor, LOGO_INPUT, LOGO_REGION, reverseFromLogo } from '../src/recognition/set-logo';
import { evidenceFor, finishRead, quoteForCard, summarizeValue, type Quote, doubtText, formatQuote, quoteInFinish } from '../src/recognition/value';

const card = (cardId: string, more: Partial<CatalogCard> = {}): CatalogCard =>
  ({ id: `pokemon:en:${cardId}`, game: 'pokemon', language: 'en', cardId, name: cardId, family: `pokemon:${cardId}`, finish: 'unknown', printing: 'unknown', ...more });
const catalog = new Catalog([card('ex7-69', { reverse: 'set-logo' }), card('ex9-4', { reverse: 'set-logo' }), card('ex5-3')]);
const quote = (amount: number, finish: string, finishes: [string, number][]): Quote =>
  ({ amount, currency: 'EUR', basis: '', asOf: '', source: '', finish, finishes: finishes.map(([f, a]) => ({ finish: f, amount: a })) });
const common = quote(1, 'Normal', [['Reverse Holofoil', 24]]), rare = quote(90, 'Holofoil', [['Reverse Holofoil', 12]]), three = quote(18, 'Normal', [['Holofoil', 180], ['Reverse Holofoil', 47]]);
const reading = (reverse: boolean | null) => ({ code: null, language: null, edition: null, reverse });
const hits = (id: string, score = 0.8) => [{ identity: `pokemon:en:${id}`, score, row: 0 }];
const match = (id: string, reverse: boolean | null) => {
  const found = hits(id), m = applyPrinting(decideMatch(found, catalog, { preferredLanguage: 'en', languageFromSetting: true }), found, reading(reverse), catalog, 'en');
  if (m.kind !== 'matched') throw new Error(m.kind);
  return m;
};

describe('reverse holo', () => {
  it('looks for the set logo only on cards whose reverse holo carries one', () => {
    const mark = (id: string) => cardMarks(decideMatch(hits(id), catalog, { preferredLanguage: 'en', languageFromSetting: true }), catalog);
    expect([mark('ex7-69'), mark('ex5-3')]).toEqual([['set-logo'], []]);
  });

  it('leaves an unclear logo open', () => {
    expect([0.99, 0.9, 0.5, 0.1, 0.03, 0].map(reverseFromLogo)).toEqual([true, true, null, null, false, false]);
  });

  it('prices the version that was seen', () => {
    const value = (reverse: boolean | null) => summarizeValue(match('ex7-69', reverse), new Map([['pokemon:en:ex7-69', common]]));
    expect(value(true)).toMatchObject({ likely: { amount: 24, finish: 'Reverse Holofoil', assumed: false }, potential: null, cue: null });
    expect(value(false)).toMatchObject({ likely: { amount: 1, finish: 'Normal', assumed: false }, potential: null, cue: null });
    expect(value(null)).toMatchObject({ likely: { amount: 1, assumed: true }, potential: { amount: 24, finish: 'Reverse Holofoil' }, cue: { kind: 'check-variant' } });
  });

  it('keeps normal and holo open when only the reverse holo is ruled out', () => {
    expect(quoteForCard(three, null, reading(false))).toMatchObject({ amount: 18, finishes: [{ finish: 'Holofoil', amount: 180 }] });
    expect(finishRead(['Normal', 'Holofoil', 'Reverse Holofoil'], reading(false))).toBeUndefined();
    expect(finishRead(['Normal', 'Holofoil', 'Reverse Holofoil'], reading(true))).toBe('Reverse Holofoil');
    expect(quoteForCard(three, 'Holofoil', reading(true))?.amount).toBe(180); // the user's choice wins
  });

  it('warns when the open finish is worth far less than the shown price', () => {
    const drop = (reverse: boolean | null) => summarizeValue(match('ex9-4', reverse), new Map([['pokemon:en:ex9-4', rare]])).drop;
    expect(drop(null)).toMatchObject({ amount: 12, finish: 'Reverse Holofoil' });
    expect([drop(true), drop(false)]).toEqual([null, null]);
  });

  it('ignores a finish the market does not list and keeps what was read when another version is chosen', () => {
    const only = quote(3, 'Normal', []);
    expect(quoteForCard(only, null, reading(true))?.amount).toBe(3);
    expect(lastingReading({ ...reading(true), code: 'X' })).toEqual(reading(true));
    expect(lastingReading(reading(null))).toBeUndefined();
    expect(userChoiceMatch(catalog, 'pokemon:en:ex9-4', hits('ex7-69'), 'en', true).reading).toBeUndefined();
  });
});

describe('foil pattern of Legendary Collection', () => {
  const shared = (cardId: string, more: Partial<CatalogCard> = {}) => card(cardId, { reprint: 'base1-15', ...more });
  const old = new Catalog([shared('base1-15', { stamp: 'left' }), shared('base4-18'), shared('xy12-1'), shared('lc-18', { reverse: 'foil-pattern' })]);
  const quotes = new Map([['pokemon:en:base1-15', quote(150, 'Holofoil', [])], ['pokemon:en:base4-18', quote(60, 'Holofoil', [])], ['pokemon:en:xy12-1', quote(9, 'Holofoil', [['Reverse Holofoil', 30]])],
    ['pokemon:en:lc-18', quote(94, 'Holofoil', [['Reverse Holofoil', 436]])]]);
  const found = (lc: number) => [['base4-18', 0.8], ['xy12-1', 0.75], ['lc-18', lc]].map(([id, score], row) => ({ identity: `pokemon:en:${id}`, score: score as number, row }));
  const decide = (lc: number, reverse?: boolean | null) => {
    const hits = found(lc), d = decideMatch(hits, old, { preferredLanguage: 'en', languageFromSetting: true }), m = reverse === undefined ? d : applyPrinting(d, hits, reading(reverse), old, 'en');
    if (m.kind !== 'matched') throw new Error(m.kind);
    return m;
  };

  it('is looked for on every card with that picture, before the stamp', () => {
    expect(cardMarks(decide(0.79), old)).toEqual(['foil-pattern']);
    expect(cardMarks(decide(0.3), old)).toEqual(['foil-pattern']); // the foil itself makes the right set look less alike
    const hits = [{ identity: 'pokemon:en:base1-15', score: 0.8, row: 0 }];
    expect(cardMarks(decideMatch(hits, old, { preferredLanguage: 'en', languageFromSetting: true }), old)).toEqual(['foil-pattern', 'left']);
  });

  it('settles set and finish against the older sets', () => {
    const hits = [['base4-18', 0.8], ['lc-18', 0.3]].map(([id, score], row) => ({ identity: `pokemon:en:${id}`, score: score as number, row }));
    const m = applyPrinting(decideMatch(hits, old, { preferredLanguage: 'en', languageFromSetting: true }), hits, reading(true), old, 'en');
    if (m.kind !== 'matched') throw new Error(m.kind);
    expect([m.preferred?.id, m.unresolved]).toEqual(['pokemon:en:lc-18', ['finish']]);
    expect(m.plausible.filter((c) => !c.cardId.startsWith('xy12')).map((c) => c.id)).toEqual(['pokemon:en:lc-18']);
  });

  it('keeps a later set with its own reverse holos possible', () => {
    const m = decide(0.79, true), value = summarizeValue(m, quotes);
    expect(m.plausible.map((c) => c.id).sort()).toEqual(['pokemon:en:lc-18', 'pokemon:en:xy12-1']);
    expect(m.unresolved).toContain('printing');
    expect(value).toMatchObject({ likely: { amount: 9 }, potential: { id: 'pokemon:en:lc-18', amount: 436, finish: 'Reverse Holofoil' } });
  });

  it('rules out only that reverse holo when it is absent', () => {
    expect(summarizeValue(decide(0.79), quotes).potential).toMatchObject({ amount: 436 });
    expect(summarizeValue(decide(0.79, false), quotes)).toMatchObject({ likely: { amount: 60 }, potential: { id: 'pokemon:en:lc-18', amount: 94, finish: 'Holofoil' } });
    const m = decide(0.79, false), evidence = evidenceFor('pokemon:en:xy12-1', m.reading);
    expect(quoteForCard(quotes.get('pokemon:en:xy12-1')!, null, evidence)?.finishes).toHaveLength(1); // its own reverse holo stays possible
  });

  it('leaves an unclear pattern open and reads no stamp after a reverse holo', async () => {
    expect([0.95, 0.5, 0.01].map(reverseFromPattern)).toEqual([true, null, false]);
    const asked: string[] = [], answers = { 'foil-pattern': reading(false), left: { ...reading(null), edition: 'Unlimited' as const } };
    const read = (first: boolean) => readMarks(['foil-pattern', 'left'], async (m) => { asked.push(String(m)); return m === 'foil-pattern' ? reading(first) : answers.left; });
    expect(await read(false)).toMatchObject({ reverse: false, edition: 'Unlimited' });
    expect(await read(true)).toMatchObject({ reverse: true, edition: null });
    expect(asked).toEqual(['foil-pattern', 'left', 'foil-pattern']);
    expect(await readMarks(['left'], async () => { throw new Error('capture released'); })).toBeNull();
  });
});

it('shrinks the logo corner to the model input', () => {
  const { width, height } = LOGO_REGION, data = new Uint8Array(width * height * 3).map((_, i) => [10, 120, 240][i % 3]);
  const tensor = logoTensor({ width, height, data });
  expect(tensor).toHaveLength(LOGO_INPUT.width * LOGO_INPUT.height * 3);
  expect([...tensor.slice(0, 3)]).toEqual([10, 120, 240]);
});

describe('a price the shops disagree on', () => {
  it('is shown as a range with its reason, and a chosen other finish has its own price', () => {
    const q: Quote = { amount: 0.4, high: 113, currency: 'EUR', basis: '', asOf: '', source: '', finish: 'Normal', finishes: [{ finish: 'Reverse Holofoil', amount: 17 }] };
    expect(formatQuote(q)).toBe('€0.40–€113');
    expect(doubtText(q)).toContain('disagree');
    expect(formatQuote(quoteInFinish(q, 'Reverse Holofoil')!)).toBe('€17');
    expect(doubtText({ unverified: true })).toContain('Not confirmed');
    expect(doubtText({})).toBeNull();
  });
});
