import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { pickSeries, seriesOf, shardOf, valueSeries, type Holding, type PriceSeries } from '../src/prices/history';
import { LIVE_PRICES, SnapshotPriceService } from '../src/prices/service';
import { layout, trendText, valueNote } from '../src/ui/price-chart';

const snapshot = (date: string, amount: number, extra: object = {}) => ({
  schema_version: 2, snapshot_date: date, fx: { USD_EUR: 0.9, date, source: 'test' },
  markets: {
    EUR: { currency: 'EUR', source: 'Cardmarket', as_of: { cardmarket: '2026-12-22' }, quotes: { a: { amount, basis: 'cardmarket:avg30', avg7: 2 } } },
    USD: { currency: 'USD', source: 'TCGplayer', quotes: { a: { amount: 9, basis: 'tcgplayer:Normal', converted: { from: 'EUR', rate: 1.1, date, source: 'test' } } } },
  },
  ...extra,
});

let files: Record<string, unknown>;
let requests: string[];

beforeEach(() => {
  requests = [];
  vi.stubGlobal('fetch', async (url: string) => {
    requests.push(url);
    if (files[url] instanceof Error) throw files[url];
    return { ok: url in files, status: url in files ? 200 : 404, json: async () => files[url] };
  });
});
afterEach(() => vi.unstubAllGlobals());

describe('served prices', () => {
  const service = (now = () => 0, market = 'EUR') => new SnapshotPriceService({ url: 'bundled.json', date: '2026-12-20' }, () => market, LIVE_PRICES, now);
  const amount = async (s: SnapshotPriceService) => (await s.quotes(['a'])).get('a')?.amount;

  it('uses the served prices, with the date of their provider', async () => {
    files = { [LIVE_PRICES]: snapshot('2026-12-23', 5), 'bundled.json': snapshot('2026-12-20', 1) };
    const s = service();
    expect((await s.quotes(['a', 'b'])).get('a')).toMatchObject({ amount: 5, currency: 'EUR', asOf: '2026-12-22', avg7: 2 });
    expect((await s.quotes(['b'])).get('b')).toBeNull();
    expect(requests).toEqual([LIVE_PRICES]);
  });

  it('passes on every finish, with the rate of converted ones', async () => {
    const file = snapshot('2026-12-23', 5);
    Object.assign(file.markets.EUR.quotes.a, { finish: 'Unlimited', finishes: { 'Reverse Holofoil': { amount: 7 }, '1st Edition': { amount: 80, converted: true } } });
    files = { [LIVE_PRICES]: file };
    expect((await service().quotes(['a'])).get('a')).toMatchObject({ amount: 5, finish: 'Unlimited',
      finishes: [{ finish: 'Reverse Holofoil', amount: 7 }, { finish: '1st Edition', amount: 80, converted: { from: 'USD', rate: 0.9 } }] });
  });

  it('dates a converted price by the snapshot, not by the provider', async () => {
    files = { [LIVE_PRICES]: snapshot('2026-12-23', 5) };
    expect((await service(() => 0, 'USD').quotes(['a'])).get('a')).toMatchObject({ asOf: '2026-12-23', converted: { from: 'EUR' } });
  });

  it.each([
    ['missing', undefined], ['unreachable', new Error('offline')], ['not a snapshot', { hello: 1 }], ['older than the bundle', snapshot('2026-12-01', 5)],
  ])('falls back to the bundled prices when the served ones are %s', async (_name, live) => {
    files = { 'bundled.json': snapshot('2026-12-20', 1), ...(live ? { [LIVE_PRICES]: live } : {}) };
    expect(await amount(service())).toBe(1);
  });

  it('tries again after both sources failed', async () => {
    files = {};
    const s = service();
    await expect(s.quotes(['a'])).rejects.toThrow();
    files = { [LIVE_PRICES]: snapshot('2026-12-23', 5) };
    expect(await amount(s)).toBe(5);
  });

  it('refreshes an app that stays open, and keeps its prices when that fails', async () => {
    let now = 0;
    files = { [LIVE_PRICES]: snapshot('2026-12-23', 5) };
    const s = service(() => now);
    expect(await amount(s)).toBe(5);
    files = { [LIVE_PRICES]: snapshot('2026-12-24', 6) };
    now = 3600_000;
    expect(await s.refresh()).toBe(false);
    now = 7 * 3600_000;
    expect(await s.refresh()).toBe(true);
    expect(await amount(s)).toBe(6);
    now = 14 * 3600_000;
    files = {};
    expect(await s.refresh()).toBe(false);
    expect(await amount(s)).toBe(6);
  });

  it('loads a card\'s history from its shard once', async () => {
    const id = 'pokemon:en:swsh3-136';
    const url = `/prices/history/${shardOf(id, 512)}.json`;
    files = {
      [LIVE_PRICES]: snapshot('2026-12-23', 5, { history: { shards: 512, since: '2026-12-01' } }),
      [url]: { dates: { 'cardmarket-pokemon': ['2026-12-01', '2026-12-23'] }, cards: { [id]: { 'cardmarket-pokemon': [100, 150] } } },
    };
    const s = service();
    expect(await s.history(id)).toMatchObject({ currency: 'EUR', points: [{ date: '2026-12-01', amount: 1 }, { date: '2026-12-23', amount: 1.5 }] });
    await s.history(id);
    expect(requests.filter((u) => u === url)).toHaveLength(1);
    files = { 'bundled.json': snapshot('2026-12-20', 1) };
    expect(await service().history(id)).toBeNull();
  });

  it('adds up the histories of many cards, each shard once, and tries again after a failure', async () => {
    const ids = Array.from({ length: 200 }, (_, i) => `pokemon:en:c${i}`);
    const url = (id: string) => `/prices/history/${shardOf(id, 64)}.json`;
    const shards: Record<string, { dates: object; cards: Record<string, object> }> = {};
    for (const id of ids) {
      shards[url(id)] ??= { dates: { 'cardmarket-pokemon': ['2026-12-16', '2026-12-23'] }, cards: {} };
      shards[url(id)].cards[id] = { 'cardmarket-pokemon': [100, 150] };
    }
    const latest = { [LIVE_PRICES]: snapshot('2026-12-23', 5, { history: { shards: 64, since: '2026-12-16' } }) };
    const cards = [...ids, ids[0]].map((id) => ({ id, amount: 1.5, converted: false }));
    const s = service();
    files = { ...latest, ...shards, [url(ids[0])]: new Error('offline') };
    await expect(s.valueHistory(cards)).rejects.toThrow('offline');
    files = { ...latest, ...shards };
    expect(await s.valueHistory(cards)).toMatchObject({ currency: 'EUR', cards: 201, late: 0,
      points: [{ date: '2026-12-16', amount: 201 }, { date: '2026-12-23', amount: 301.5 }] });
    const seen = requests.length;
    await s.valueHistory(cards);
    expect(requests).toHaveLength(seen);
    files = { 'bundled.json': snapshot('2026-12-20', 1) };
    expect(await service().valueHistory(cards)).toBeNull();
  });
});

describe('price history', () => {
  const series = (currency: string, ...dates: string[]): PriceSeries => ({ currency, market: currency, points: dates.map((date) => ({ date, amount: 1 })) });

  it('finds the same shard as the price job', () => {
    // tests/test_card_prices.py pins the same values.
    expect(['pokemon:en:swsh3-136', 'onepiece:en:OP01-120_p1'].map((id) => shardOf(id, 512))).toEqual([496, 428]);
  });

  it('skips days without a price', () => {
    const shard = { dates: { 'cardmarket-pokemon': ['2026-12-01', '2026-12-02', '2026-12-03'], 'tcgplayer-pokemon': ['2026-12-01'] },
      cards: { a: { 'cardmarket-pokemon': [100, null, 150], 'tcgplayer-pokemon': [100] } } };
    expect(seriesOf(shard, 'a')).toEqual([{ currency: 'EUR', market: 'Cardmarket', points: [{ date: '2026-12-01', amount: 1 }, { date: '2026-12-03', amount: 1.5 }] },
      { currency: 'USD', market: 'TCGplayer', points: [{ date: '2026-12-01', amount: 1 }] }]);
    expect(seriesOf(shard, 'b')).toEqual([]);
  });

  it('shows the other market while the selected one has only a few prices', () => {
    const days = (n: number) => Array.from({ length: n }, (_, i) => new Date(Date.UTC(2026, 0, 1 + i)).toISOString().slice(0, 10));
    const usd = series('USD', ...days(150));
    // Two prices far apart are not a history yet.
    expect(pickSeries([series('EUR', '2025-01-01', '2026-01-01'), usd], 'EUR')).toBe(usd);
    const eur = series('EUR', ...days(8));
    expect(pickSeries([eur, usd], 'EUR')).toBe(eur);
    const few = series('EUR', ...days(3));
    expect(pickSeries([few, series('USD', ...days(4))], 'EUR')).toBe(few);
    expect(pickSeries([usd], 'EUR')).toBe(usd);
    expect(pickSeries([], 'EUR')).toBeNull();
    expect(pickSeries([series('EUR', '2026-12-23')], 'EUR')).toBeNull();
  });

  it('spaces chart points by date and keeps a flat series in the middle', () => {
    const [a, b, c] = layout([{ date: '2026-12-01', amount: 1 }, { date: '2026-12-02', amount: 3 }, { date: '2026-12-11', amount: 2 }]);
    expect((b.x - a.x) / (c.x - a.x)).toBeCloseTo(0.1);
    expect(b.y).toBeLessThan(c.y);
    expect(c.y).toBeLessThan(a.y);
    expect(new Set(layout([{ date: '2026-12-01', amount: 2 }, { date: '2026-12-02', amount: 2 }]).map((p) => p.y))).toEqual(new Set([42]));
  });

  it('words the 7-day trend', () => {
    expect(trendText(2, 2.5, 'EUR')).toBe('7-day average €2.50 · ▲ 25%');
    expect(trendText(2, 1.5, 'EUR')).toBe('7-day average €1.50 · ▼ 25%');
    expect(trendText(2, 2.02, 'EUR')).toBe('7-day average €2.02 · steady');
    expect(trendText(2, undefined, 'EUR')).toBeNull();
  });
});

describe('value history', () => {
  const DAYS = Array.from({ length: 10 }, (_, i) => `2026-12-${String(i + 10)}`);
  const line = (currency: string, amounts: (number | null)[], days = DAYS): PriceSeries => ({ currency, market: currency === 'EUR' ? 'Cardmarket' : 'TCGplayer',
    points: amounts.flatMap((amount, i) => (amount === null ? [] : [{ date: days[i], amount }])) });
  const held = (id: string, amount: number, converted = false): Holding => ({ id, amount, converted });
  const value = (cards: Holding[], histories: Record<string, PriceSeries[]>, rate: number | null = 0.5) => valueSeries(cards, new Map(Object.entries(histories)), 'EUR', rate);
  const flat = (n: number) => DAYS.map(() => n);

  it('counts every copy and ends at the current value', () => {
    const v = value([held('a', 3), held('a', 3), held('b', 10)], { a: [line('EUR', [1, 1, 1, 1, 1, 2, 2, 2, 2, 3])], b: [line('EUR', flat(10))] })!;
    expect(v).toMatchObject({ currency: 'EUR', market: 'Cardmarket', cards: 3, late: 0 });
    expect(v.points.map((p) => p.amount)).toEqual([12, 12, 12, 12, 12, 14, 14, 14, 14, 16]);
  });

  it('never moves because a price is missing: gaps keep the last price, new cards their first one', () => {
    const v = value([held('a', 10), held('new', 4)], { a: [line('EUR', [10, null, null, 10, 10, 10, 10, 10, 10, 10])], new: [line('EUR', [...DAYS.slice(0, 7).map(() => null), 5, 4, 4])] })!;
    expect(v.points.map((p) => p.amount)).toEqual([15, 15, 15, 15, 15, 15, 14, 14]);
    expect(v.late).toBe(1);
  });

  it('starts once half of the value has a price', () => {
    const v = value([held('old', 1), held('new', 9)], { old: [line('EUR', flat(1))], new: [line('EUR', [null, null, null, null, null, null, 8, 8, 8, 9])] })!;
    expect(v.points).toEqual([{ date: DAYS[6], amount: 9 }, { date: DAYS[7], amount: 9 }, { date: DAYS[8], amount: 9 }, { date: DAYS[9], amount: 10 }]);
    expect(v.late).toBe(0);
  });

  it('converts cards without a price in the shown market at today\'s rate', () => {
    const v = value([held('a', 10), held('usd', 2, true), held('stale', 3, true)], { a: [line('EUR', flat(10))], usd: [line('USD', flat(4))],
      // No longer priced in the selected market: the current amount comes from the other one, and so does the history.
      stale: [line('EUR', [50]), line('USD', flat(6))] })!;
    expect(v).toMatchObject({ currency: 'EUR', market: 'Cardmarket' });
    expect(new Set(v.points.map((p) => p.amount))).toEqual(new Set([15]));
  });

  it('uses the market that has the history of most of the value, also as the only currency', () => {
    const histories = { a: [line('EUR', [9, 10], DAYS.slice(8)), line('USD', DAYS.map((_, i) => 10 + i))], de: [line('EUR', [3, 4], DAYS.slice(8))] };
    const v = value([held('a', 10), held('de', 4)], histories)!;
    expect(v).toMatchObject({ currency: 'USD', market: 'TCGplayer', cards: 2, late: 1 });
    expect(v.points[0].amount).toBe(10 + 3 / 0.5);
    expect(v.points[9].amount).toBe(19 + 4 / 0.5);
    expect(value([held('a', 4), held('de', 10)], histories)).toMatchObject({ currency: 'EUR', points: [{ amount: 12 }, { amount: 14 }] });
    // Without an exchange rate the currencies cannot be compared.
    expect(value([held('a', 10), held('de', 4)], histories, null)).toMatchObject({ currency: 'EUR', points: [{ amount: 12 }, { amount: 14 }] });
  });

  it('is empty until there are two prices for most of the value', () => {
    expect(value([held('a', 1)], {})).toBeNull();
    expect(value([held('a', 1)], { a: [line('EUR', [1])] })).toBeNull();
    expect(value([held('a', 9), held('b', 1)], { a: [line('EUR', [9], DAYS.slice(9))], b: [line('EUR', flat(1))] })).toBeNull();
    expect(value([], {})).toBeNull();
  });

  it('explains the line', () => {
    const s = { currency: 'USD', market: 'TCGplayer', points: [], cards: 12, late: 3 };
    expect(valueNote(s, 'EUR')).toBe('The 12 cards counted in this value, at past prices. 3 have no price that far back and count at the first known one. Shown in USD because there are too few EUR prices yet.');
    expect(valueNote({ ...s, cards: 1, late: 0 }, 'USD')).toBe('The card counted in this value, at past prices.');
  });
});
