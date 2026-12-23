// Price history written by the weekly price job (deploy/scanner/price-service/card_prices.py):
// static JSON shards, loaded only when a card's details are open.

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

/** Amounts are cents; null where a day has no price. */
interface Shard {
  dates: Record<string, string[]>;
  cards: Record<string, Record<string, (number | null)[]>>;
}

const HISTORY_URL = '/prices/history/';
/** Prices are weekly, so this is about two months of a new series. */
const MIN_POINTS = 8;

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
    return points.length > 1 ? [{ ...market, points }] : [];
  });
}

/** The selected market's series; the other market's while the selected one has only a few prices. */
export function pickSeries(series: readonly PriceSeries[], currency: string): PriceSeries | null {
  const own = series.find((s) => s.currency === currency);
  if (own && own.points.length >= MIN_POINTS) return own;
  const fullest = [...series].sort((a, b) => b.points.length - a.points.length)[0];
  return fullest && (!own || fullest.points.length >= MIN_POINTS) ? fullest : own ?? null;
}

export class HistoryLoader {
  private readonly shards = new Map<number, Promise<Shard>>();

  async series(id: string, info: HistoryInfo): Promise<PriceSeries[]> {
    const n = shardOf(id, info.shards);
    let shard = this.shards.get(n);
    if (!shard) {
      shard = fetch(`${HISTORY_URL}${n}.json`, { cache: 'no-cache' }).then((r) => {
        if (!r.ok) throw new Error(`Price history unavailable (${r.status})`);
        return r.json() as Promise<Shard>;
      });
      this.shards.set(n, shard);
      shard.catch(() => this.shards.delete(n));
    }
    return seriesOf(await shard, id);
  }

  clear() {
    this.shards.clear();
  }
}
