import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { pickSeries, seriesOf, shardOf, type PriceSeries } from '../src/prices/history';
import { LIVE_PRICES, SnapshotPriceService } from '../src/prices/service';
import { layout, trendText } from '../src/ui/price-chart';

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
});

describe('price history', () => {
  const series = (currency: string, ...dates: string[]): PriceSeries => ({ currency, market: currency, points: dates.map((date) => ({ date, amount: 1 })) });

  it('finds the same shard as the price job', () => {
    // tests/test_card_prices.py pins the same values.
    expect(['pokemon:en:swsh3-136', 'onepiece:en:OP01-120_p1'].map((id) => shardOf(id, 512))).toEqual([496, 428]);
  });

  it('skips days without a price and needs two points', () => {
    const shard = { dates: { 'cardmarket-pokemon': ['2026-12-01', '2026-12-02', '2026-12-03'], 'tcgplayer-pokemon': ['2026-12-01'] },
      cards: { a: { 'cardmarket-pokemon': [100, null, 150], 'tcgplayer-pokemon': [100] } } };
    expect(seriesOf(shard, 'a')).toEqual([{ currency: 'EUR', market: 'Cardmarket', points: [{ date: '2026-12-01', amount: 1 }, { date: '2026-12-03', amount: 1.5 }] }]);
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
