import { describe, expect, it } from 'vitest';
import { Catalog, type CatalogCard } from '../src/recognition/catalog';
import { containGap, readNumber } from '../src/recognition/collector-number';
import { applyPrinting, cardMarks, decideMatch, lastingReading } from '../src/recognition/policy';
import type { PrintingReading, Strip } from '../src/recognition/printing';

const CHARS = ['', ...'0123456789/ ab'], DIGITS = new Set([...'0123456789'].map((d) => CHARS.indexOf(d)));
/** A strip that clearly shows `text`; characters listed in `unsure` are as likely as their alternative. */
function strip(text: string, unsure: Record<number, string> = {}): Strip {
  const steps = 2 * text.length + 1, data = new Float32Array(steps * CHARS.length).fill(Math.log(1e-4));
  for (let t = 0; t < steps; t++) data[t * CHARS.length + (t % 2 ? CHARS.indexOf(text[t >> 1]) : 0)] = Math.log(0.9);
  for (const [i, other] of Object.entries(unsure)) data[(2 * +i + 1) * CHARS.length + CHARS.indexOf(other)] = Math.log(0.89);
  return { data, steps, classes: CHARS.length };
}
const labels = (text: string) => [...text].map((c) => CHARS.indexOf(c));
const number = (text: string, left = false) => ({ text, left });

describe('reading a collector number', () => {
  it('finds the number inside other text, but not inside a longer number', () => {
    expect(containGap(strip('ab 4/102 b'), labels('4/102'), DIGITS)).toBeCloseTo(0, 4);
    expect(containGap(strip('ab 14/102'), labels('4/102'), DIGITS)).toBeGreaterThan(5);
    expect(containGap(strip('4/1020'), labels('4/102'), DIGITS)).toBeGreaterThan(5);
    expect(containGap(strip('11/110'), labels('11/110'), DIGITS)).toBeCloseTo(0, 4);
  });

  it('answers only when one number is clear', async () => {
    const read = (s: Strip, ...numbers: string[]) => readNumber(async () => [strip('ab'), s], CHARS, numbers.map((n) => number(n))).then((r) => r.number);
    expect(await read(strip('4/102'), '4/102', '4/130', '3/110')).toBe('4/102');
    expect(await read(strip('4/102', { 2: '1', 3: '3' }), '4/102', '4/132')).toBeNull(); // the two fit alike
    expect(await read(strip('7/75'), '4/102', '4/130')).toBeNull(); // another card
    expect(await read(strip('4/102'))).toBeNull();
  });

  it('reads each side only for the numbers printed there', async () => {
    const asked: boolean[] = [];
    const r = await readNumber(async (left) => { asked.push(left); return [strip(left ? '022/131' : 'ab')]; }, CHARS, [number('022/131', true), number('134/165', true)]);
    expect([r.number, asked]).toEqual(['022/131', [true]]);
  });

  it('looks between the rows only while no number is clear', async () => {
    const asked: number[][] = [];
    const r = await readNumber(async (_, rows) => { asked.push(rows); return rows.map((y) => strip(y === 3 ? '4/102' : 'ab')); }, CHARS, [number('4/102'), number('4/130')]);
    expect([r.number, asked]).toEqual(['4/102', [[0, 2, 4, 6, 8], [1, 3, 5, 7]]]);
  });
});

describe('the number settles the set', () => {
  const card = (cardId: string, more: Partial<CatalogCard> = {}, language = 'en'): CatalogCard => ({ id: `pokemon:${language}:${cardId}`, game: 'pokemon', language, cardId, name: 'Charizard', family: `pokemon:${cardId}`,
    finish: 'unknown', printing: 'unknown', reprint: 'base1-4', ...more });
  const catalog = new Catalog([card('base1-4', { number: '4/102', stamp: 'left' }), card('base4-4', { number: '4/130' }), card('lc-3', { number: '3/110', reverse: 'foil-pattern' }), card('xy12-11', { number: '11/108' }),
    card('sv1-1', { reprint: undefined }), card('ex1-1', { reprint: 'ex1-1', number: '1/109' })]);
  const match = (...found: [string, number][]) => {
    const hits = found.map(([id, score], row) => ({ identity: `pokemon:en:${id}`, score, row })), d = decideMatch(hits, catalog, { preferredLanguage: 'en', languageFromSetting: true });
    const read = (more: Partial<PrintingReading>) => {
      const m = applyPrinting(d, hits, { code: null, language: null, edition: null, ...more }, catalog, 'en');
      if (m.kind !== 'matched') throw new Error(m.kind);
      return m;
    };
    return { d, read };
  };

  it('is looked for only when the picture exists in several sets', () => {
    const marks = cardMarks(match(['base4-4', 0.8]).d, catalog);
    expect(marks[0]).toEqual({ numbers: [number('4/130'), number('4/102'), number('3/110'), number('11/108')] });
    expect(marks.slice(1)).toEqual(['foil-pattern']);
    expect(cardMarks(match(['sv1-1', 0.8]).d, catalog)).toEqual([]);
    expect(cardMarks(match(['ex1-1', 0.8]).d, catalog)).toEqual([]);
  });

  it('corrects a picture match that chose the wrong set', () => {
    const m = match(['base4-4', 0.8], ['base1-4', 0.4]).read({ number: '4/102' });
    expect([m.preferred?.id, m.plausible.map((c) => c.cardId), m.unresolved.includes('printing')]).toEqual(['pokemon:en:base1-4', ['base1-4'], false]);
    expect(m.reading?.number).toBe('4/102');
  });

  it('overrules marks the named card cannot have', () => {
    const base2 = match(['base4-4', 0.8], ['lc-3', 0.79]);
    expect(base2.read({ number: '4/130', edition: '1st Edition', reverse: true })).toMatchObject({ preferred: { cardId: 'base4-4' }, reading: { number: '4/130', edition: null } });
    expect(base2.read({ number: '4/130', reverse: true }).plausible.map((c) => c.cardId)).toEqual(['base4-4']);
    expect(base2.read({ number: '3/110', reverse: true })).toMatchObject({ preferred: { cardId: 'lc-3' }, reading: { number: '3/110', reverse: true, reverseOf: ['pokemon:en:lc-3'] } });
    expect(base2.read({ number: '4/102', edition: '1st Edition' })).toMatchObject({ preferred: { cardId: 'base1-4' }, reading: { number: '4/102', edition: '1st Edition' } });
  });

  it('does not stay when another version is chosen', () => {
    expect(lastingReading({ code: null, language: null, edition: null, number: '4/102' })).toBeUndefined();
    expect(lastingReading({ code: null, language: null, edition: '1st Edition', number: '4/102' })?.number).toBeUndefined();
  });
});
