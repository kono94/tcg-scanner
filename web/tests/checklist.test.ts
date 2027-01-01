import { describe, expect, it } from 'vitest';
import { applyAnswers, checklist, KEEP_OPEN, type Answers, type Checklist } from '../src/recognition/checklist';
import { Catalog, type CatalogCard } from '../src/recognition/catalog';
import { applyPrinting, decideMatch, type MatchResult } from '../src/recognition/policy';
import type { PrintingReading } from '../src/recognition/printing';
import type { Quote } from '../src/recognition/value';

const quote = (amount: number, finish?: string, others: Record<string, number> = {}): Quote => ({ amount, currency: 'EUR', basis: 'test', asOf: '2026-12-31', source: 'test', finish,
  ...(Object.keys(others).length ? { finishes: Object.entries(others).map(([f, a]) => ({ finish: f, amount: a })) } : {}) });
const art: CatalogCard = { id: 'yugioh:en:art:shien', game: 'yugioh', language: 'en', cardId: 'art', name: 'Great Shogun Shien', family: 'f', finish: 'unknown', printing: 'unknown', kind: 'artwork' };
const printing = (cardId: string, finish: string): CatalogCard => ({ id: `yugioh:en:${cardId}:${finish}`, game: 'yugioh', language: 'en', cardId, name: art.name, family: 'f', finish, printing: `Set ${cardId}` });
const SR = printing('STON-EN013', 'Super Rare'), UTR = printing('STON-EN013', 'Ultimate Rare'), OLD = printing('GLD1-EN010', 'Common');
const shien = new Map([[SR.id, quote(3.83, 'Unlimited', { '1st Edition': 4.19 })], [UTR.id, quote(35.47, 'Unlimited', { '1st Edition': 94.07 })], [OLD.id, quote(0.5)]]);

function match(cards: CatalogCard[], reading: PrintingReading | null, catalog = new Catalog(cards)): { found: MatchResult; catalog: Catalog } {
  const hits = [{ identity: cards[0].id, score: 0.9, row: 0 }], m = decideMatch(hits, catalog, { preferredLanguage: 'en', languageFromSetting: true });
  return { catalog, found: (reading ? applyPrinting(m, hits, reading, catalog, 'en') : m) as MatchResult };
}
const fact = (l: Checklist, key: string) => l.facts.find((f) => f.key === key)!;
const lines = (l: Checklist) => l.facts.map((f) => `${f.label}: ${f.state} ${f.text}${f.note ? ` (${f.note})` : ''}`);

describe('the lines of a scanned card', () => {
  const { found, catalog } = match([art, SR, UTR, OLD], { code: 'STON-DE013', language: 'de', edition: null });
  const at = (answers: Answers) => checklist(found, answers, shien, catalog);

  it('asks for the rarity first, then for the edition', () => {
    const l = at({});
    expect(lines(l)).toEqual(['Set code: sure STON-DE013', 'Language: sure German', 'Rarity: open Still open', 'Edition: open Still open']);
    expect(l.ask).toEqual(['rarity', 'edition']);
    expect([l.low, l.high]).toEqual([3.83, 94.07]);
    expect(fact(l, 'rarity').choices.map((c) => `${c.label} ${c.price}`)).toEqual(['Super Rare €3.83', 'Ultimate Rare €35 or €94']);
    expect(fact(l, 'edition').question).toBe('Does it say “1. Auflage”?');
  });

  it('does not ask for an edition that hardly changes the price, but lets the user change it', () => {
    const l = at({ rarity: 'Super Rare' });
    expect(l.ask).toEqual([]);
    expect(lines(l).slice(2)).toEqual(['Rarity: sure Super Rare', 'Edition: assumed Unlimited (only €0.36 apart)']);
    expect([l.low, l.high]).toEqual([3.83, 3.83]);
    expect(fact(l, 'edition').choices.map((c) => c.label)).toEqual(['Yes, 1st Edition', 'No, Unlimited']);
    expect(at({ rarity: 'Super Rare', edition: '1st Edition' }).low).toBe(4.19);
  });

  it('settles with both answers, and the answers set the version that is saved', () => {
    const answers = { rarity: 'Ultimate Rare', edition: '1st Edition' }, l = at(answers);
    expect([l.ask, l.kept, l.low, l.high]).toEqual([[], [], 94.07, 94.07]);
    expect(applyAnswers(found, answers, shien, catalog)).toMatchObject({ preferred: { id: UTR.id }, finish: '1st Edition', unresolved: [] });
  });

  it('keeps the price range when the user cannot tell, and still asks the rest', () => {
    const l = at({ rarity: KEEP_OPEN });
    expect([l.ask, l.kept]).toEqual([['edition'], ['rarity']]);
    const both = at({ rarity: KEEP_OPEN, edition: KEEP_OPEN });
    expect([both.ask, both.kept, both.low, both.high]).toEqual([[], ['rarity', 'edition'], 3.83, 94.07]);
    expect(applyAnswers(found, { rarity: KEEP_OPEN }, shien, catalog)).toMatchObject({ preferred: { id: art.id }, finish: undefined });
    // The question is gone once another answer makes it pointless.
    expect(at({ rarity: 'Super Rare', edition: KEEP_OPEN }).kept).toEqual([]);
  });

  it('asks nothing while prices are missing', () => {
    const l = checklist(found, {}, null, catalog);
    expect([l.ask, l.low]).toEqual([[], null]);
    expect(lines(l)[2]).toBe('Rarity: unknown Not known');
  });

  it('shows a missing edition text as a conclusion, not as something read', () => {
    const m = match([art, SR, UTR], { code: 'STON-DE013', language: 'de', edition: 'Unlimited' });
    const l = checklist(m.found, { rarity: 'Ultimate Rare' }, shien, m.catalog);
    expect(lines(l)[3]).toBe('Edition: assumed Unlimited (no edition text seen)');
    expect(fact(l, 'edition').choices.length).toBe(2);
    expect(checklist(m.found, { rarity: 'Ultimate Rare', edition: '1st Edition' }, shien, m.catalog).low).toBe(94.07);
  });

  it('asks for an unread set code only when the sets differ in price', () => {
    const m = match([art, SR, UTR, OLD], null), l = checklist(m.found, {}, shien, m.catalog);
    expect(l.ask[0]).toBe('code');
    expect(fact(l, 'language')).toMatchObject({ state: 'unknown', text: 'Not read' });
    expect(fact(l, 'code').choices.map((c) => c.label)).toEqual(['GLD1-EN010', 'STON-EN013']);
    const cheap = new Map([[SR.id, quote(1)], [UTR.id, quote(2)], [OLD.id, quote(0.5)]]), c = checklist(m.found, {}, cheap, m.catalog);
    expect(c.ask).toEqual([]);
    expect(lines(c).slice(0, 3)).toEqual(['Set code: assumed Not read (only €1.50 apart)', 'Language: unknown Not read', 'Rarity: unknown Not known']);
  });
});

describe('Pokémon and One Piece cards', () => {
  const card = (language: string, cardId: string, extra: Partial<CatalogCard> = {}): CatalogCard => ({ id: `pokemon:${language}:${cardId}`, game: 'pokemon', language, cardId, name: 'Pikachu', family: `p:${cardId}`, finish: 'unknown', printing: 'unknown', ...extra });

  it('assumes the language of the settings and lets the user name another one', () => {
    const en = card('en', 'x-1'), de = card('de', 'x-1'), { found, catalog } = match([en, de], null);
    const quotes = new Map([[en.id, quote(2)], [de.id, quote(3)]]), l = checklist(found, {}, quotes, catalog);
    expect(lines(l)).toEqual(['Number: sure x-1', 'Language: assumed English (from your settings)']);
    expect(fact(l, 'language').choices.map((c) => `${c.label} ${c.price}`)).toEqual(['English €2.00', 'German €3.00']);
    expect(checklist(found, { language: 'de' }, quotes, catalog)).toMatchObject({ low: 3, high: 3, ask: [] });
    expect(applyAnswers(found, { language: 'de' }, quotes, catalog)).toMatchObject({ preferred: { id: de.id }, languageEvidence: 'user' });
  });

  it('asks for the reverse holo and the 1st Edition stamp only when they matter', () => {
    const c = card('en', 'base1-4', { stamp: 'left' }), { found, catalog } = match([c], null);
    const ask = (q: Quote) => checklist(found, {}, new Map([[c.id, q]]), catalog);
    expect(ask(quote(300, 'Unlimited Holofoil', { '1st Edition Holofoil': 5000 })).facts.at(-1)).toMatchObject({ label: 'Edition', state: 'open', question: 'Does it have the 1st Edition stamp?' });
    expect(ask(quote(20, 'Holofoil', { 'Reverse Holofoil': 3 })).facts.at(-1)).toMatchObject({ label: 'Version', state: 'open', question: 'Is it a reverse holo?' });
    expect(lines(ask(quote(0.1, 'Normal', { 'Reverse Holofoil': 0.3 }))).at(-1)).toBe('Version: assumed Normal (only €0.20 apart)');
    expect(ask(quote(0.1)).facts.map((f) => f.key)).toEqual(['code', 'language']);
  });

  it('asks which set a reprinted picture is from', () => {
    const a = card('en', 'base1-4', { reprint: 'r', number: '4/102' }), b = card('en', 'base4-4', { reprint: 'r', number: '4/130' }), catalog = new Catalog([a, b]);
    const found = decideMatch([{ identity: a.id, score: 0.9, row: 0 }, { identity: b.id, score: 0.89, row: 1 }], catalog, { preferredLanguage: 'en', languageFromSetting: true }) as MatchResult;
    const quotes = new Map([[a.id, quote(300)], [b.id, quote(80)]]), l = checklist(found, {}, quotes, catalog);
    expect(l.ask).toEqual(['code']);
    expect(fact(l, 'code').choices.map((c) => [c.label, c.hint, c.price])).toEqual([['4/130', 'base4-4', '€80'], ['4/102', 'base1-4', '€300']]);
    expect(applyAnswers(found, { code: 'base4-4' }, quotes, catalog).preferred?.id).toBe(b.id);
  });

  it('keeps a price the shops disagree on as a range without asking', () => {
    const c = card('en', 'x-2'), { found, catalog } = match([c], null);
    expect(checklist(found, {}, new Map([[c.id, { ...quote(3), high: 30 }]]), catalog)).toMatchObject({ ask: [], low: 3, high: 30 });
  });
});

it('asks for the rarity when a valuable one stands beside one without a price', () => {
  const { found, catalog } = match([art, SR, UTR], { code: 'STON-DE013', language: 'de', edition: null });
  const ask = (amount: number) => checklist(found, {}, new Map<string, Quote | null>([[SR.id, null], [UTR.id, quote(amount)]]), catalog);
  expect(ask(40).ask).toEqual(['rarity']);
  expect(fact(ask(40), 'rarity').choices.map((c) => c.price)).toEqual(['€40', 'no price']);
  expect(ask(2).ask).toEqual([]);
});
