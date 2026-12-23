// Price history written by the weekly price job (deploy/scanner/price-service/card_prices.py):
// static JSON shards, loaded only when a price chart is open.
import { convertAmount } from '../recognition/value';

export interface HistoryInfo {
  shards: number;
  since: string;
}

export interface PricePoint {
  date: string;
  amount: number;
}

export interface PriceSeries {
  currency: string;
  /** Name of the market, for the chart's caption. */
  market: string;
  points: PricePoint[];
}

/** One physical card of a collection, with its current price in the selected market. */
export interface Holding {
  id: string;
  amount: number;
  /** The selected market has no own price: the amount comes from the other one. */
  converted: boolean;
}

/** What a set of cards was worth over time. */
export interface ValueSeries extends PriceSeries {
  cards: number;
  /** Cards whose first known price is later than the first point; they count at that price until then. */
  late: number;
}

/** Amounts are cents; null where a day has no price. */
interface Shard {
  dates: Record<string, string[]>;
  cards: Record<string, Record<string, (number | null)[]>>;
}

const HISTORY_URL = '/prices/history/';
/** Prices are weekly, so this is about two months of a new series. */
const MIN_POINTS = 8;
/** Shard downloads at a time: a large collection needs hundreds. */
const PARALLEL_LOADS = 16;

const MARKETS: Record<string, { currency: string; market: string }> = {
  cardmarket: { currency: 'EUR', market: 'Cardmarket' },
  tcgplayer: { currency: 'USD', market: 'TCGplayer' },
  ygoprodeck: { currency: 'USD', market: 'YGOPRODeck' },
};

/** FNV-1a over the identity's UTF-8 bytes; must match shard_of in card_prices.py. */
export function shardOf(id: string, shards: number): number {
  let h = 0x811c9dc5;
  for (const byte of new TextEncoder().encode(id)) h = Math.imul(h ^ byte, 0x01000193) >>> 0;
  return h % shards;
}

export function seriesOf(shard: Shard, id: string): PriceSeries[] {
  return Object.entries(shard.cards[id] ?? {}).flatMap(([source, amounts]) => {
    const market = MARKETS[source.split('-')[0]];
    if (!market) return [];
    const points = amounts.flatMap((amount, i) => (amount === null ? [] : [{ date: shard.dates[source][i], amount: amount / 100 }]));
    return points.length ? [{ ...market, points }] : [];
  });
}

/** The selected market's series; the other market's while the selected one has only a few prices. One price is no history. */
export function pickSeries(all: readonly PriceSeries[], currency: string): PriceSeries | null {
  const series = all.filter((s) => s.points.length > 1);
  const own = series.find((s) => s.currency === currency);
  if (own && own.points.length >= MIN_POINTS) return own;
  const fullest = [...series].sort((a, b) => b.points.length - a.points.length)[0];
  return fullest && (!own || fullest.points.length >= MIN_POINTS) ? fullest : own ?? null;
}

/**
 * Today's cards at past prices, in one currency. The line uses the market that holds the history of
 * most of the value; a card without prices there is converted at today's rate. It starts once half of
 * the value has a price, and a card whose first price is later counts at that price until then, so
 * the line only moves with prices. Null when there is no history yet.
 */
export function valueSeries(holdings: readonly Holding[], histories: ReadonlyMap<string, readonly PriceSeries[]>, selected: string, usdToEur: number | null): ValueSeries | null {
  const picked = holdings.map((h) => ({ amount: h.amount, series: pickSeries(histories.get(h.id) ?? [], selected) }));
  const weight = new Map<string, number>();
  for (const { amount, series } of picked) if (series) weight.set(series.currency, (weight.get(series.currency) ?? 0) + amount);
  if (!weight.size) return null;
  const currency = usdToEur ? [...weight].sort((a, b) => b[1] - a[1])[0][0] : selected;

  const cards = holdings.map((h) => {
    const all = histories.get(h.id) ?? [];
    const own = all.find((s) => s.currency === currency), other = all.find((s) => s.currency !== currency);
    const series = currency === selected && h.converted ? other : own ?? other;
    const points = (series?.points ?? []).flatMap((p) => {
      const amount = convertAmount(p.amount, series!.currency, currency, usdToEur);
      return amount === null ? [] : [{ date: p.date, amount }];
    });
    return { weight: h.amount, points, fallback: convertAmount(h.amount, selected, currency, usdToEur) ?? 0 };
  });
  const dates = [...new Set(cards.flatMap((c) => c.points.map((p) => p.date)))].sort();
  const half = holdings.reduce((sum, h) => sum + h.amount, 0) / 2;
  const next = cards.map(() => 0);
  const points: PricePoint[] = [];
  for (const date of dates) {
    let total = 0, known = 0;
    cards.forEach((c, i) => {
      while (next[i] < c.points.length && c.points[next[i]].date <= date) next[i]++;
      if (next[i]) known += c.weight;
      total += (c.points[next[i] - 1] ?? c.points[0])?.amount ?? c.fallback;
    });
    if (points.length || known >= half) points.push({ date, amount: Math.round(total * 100) / 100 });
  }
  if (points.length < 2) return null;
  const markets = new Set(picked.flatMap(({ series }) => (series?.currency === currency ? [series.market] : [])));
  return {
    currency, market: [...markets].join(' + '), points, cards: cards.length,
    late: cards.filter((c) => !c.points.length || c.points[0].date > points[0].date).length,
  };
}

/** Loads the shards of the wanted cards and keeps those cards' series only: all shards together are large. */
export class HistoryLoader {
  private cards = new Map<string, PriceSeries[]>();
  private readonly loading = new Map<number, Promise<Shard>>();

  async load(ids: Iterable<string>, info: HistoryInfo): Promise<ReadonlyMap<string, readonly PriceSeries[]>> {
    const cards = this.cards;
    const wanted = new Map<number, string[]>();
    for (const id of new Set(ids)) {
      if (cards.has(id)) continue;
      const n = shardOf(id, info.shards);
      wanted.set(n, [...(wanted.get(n) ?? []), id]);
    }
    const queue = [...wanted];
    const worker = async () => {
      for (let job = queue.pop(); job; job = queue.pop()) {
        const [n, own] = job;
        const shard = await this.shard(n);
        for (const id of own) cards.set(id, seriesOf(shard, id));
      }
    };
    await Promise.all(Array.from({ length: Math.min(PARALLEL_LOADS, queue.length) }, worker));
    return cards;
  }

  private shard(n: number): Promise<Shard> {
    let shard = this.loading.get(n);
    if (!shard) {
      shard = fetch(`${HISTORY_URL}${n}.json`, { cache: 'no-cache' }).then((r) => {
        if (!r.ok) throw new Error(`Price history unavailable (${r.status})`);
        return r.json() as Promise<Shard>;
      }).finally(() => this.loading.delete(n));
      this.loading.set(n, shard);
    }
    return shard;
  }

  clear() {
    this.cards = new Map();
  }
}
