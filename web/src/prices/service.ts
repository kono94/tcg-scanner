// Replaceable price service. Lookups are independent of recognition and never run in the camera loop.
import type { Conversion, Quote } from '../recognition/value';
import { HistoryLoader, pickSeries, valueSeries, type HistoryInfo, type Holding, type PriceSeries, type ValueSeries } from './history';

export interface PriceService {
  /** Quotes per identity; null means no quote (unknown, never zero). */
  quotes(ids: readonly string[], signal?: AbortSignal): Promise<Map<string, Quote | null>>;
  readonly description: string;
  /** Currency of the quotes returned now (the selected market). */
  currency?(): string;
  /** USD->EUR rate recorded with the snapshot, if any. */
  usdToEur?(): Promise<number | null>;
}

type QuoteTable = Record<string, {
  amount: number; basis: string; avg7?: number; converted?: Conversion; high?: number; unverified?: boolean;
  /** Finish or edition of `amount`, and the other ones the card is sold in (only when there are several). */
  finish?: string; finishes?: Record<string, { amount: number; converted?: boolean }>;
}>;

interface Market {
  currency: string;
  source: string;
  /** Date of each provider's prices, by the first part of a quote's basis. */
  as_of?: Record<string, string>;
  quotes: QuoteTable;
}

/** Schema 2 (deploy/scanner/price-service/card_prices.py): USD and EUR markets. */
interface SnapshotFile {
  schema_version: number;
  snapshot_date: string;
  markets: Record<string, Market>;
  fx?: { USD_EUR: number; date: string; source: string };
  history?: HistoryInfo;
}

/** Served by the weekly price job next to the app. */
export const LIVE_PRICES = '/prices/latest.json';
const LIVE_TIMEOUT_MS = 20_000;
const REFRESH_AFTER_MS = 6 * 3600_000;

async function fetchSnapshot(url: string, init?: RequestInit): Promise<SnapshotFile> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error(`Price snapshot unavailable (${r.status})`);
  const f = (await r.json()) as SnapshotFile;
  if (f.schema_version !== 2 || !f.snapshot_date || !f.markets) throw new Error('Unknown price snapshot format');
  return f;
}

/**
 * Today's prices from the server, or the snapshot in the model bundle when the server has none
 * (local development, a failed request) or an older one. Loaded lazily; `refresh` updates an app
 * that stays open for days.
 */
export class SnapshotPriceService implements PriceService {
  private file: Promise<SnapshotFile> | null = null;
  private loadedAt = 0;
  private readonly histories = new HistoryLoader();
  description = 'Price snapshot';

  constructor(
    private readonly bundled: { url: string; date?: string },
    private readonly market: () => string = () => 'EUR',
    private readonly live: string | null = LIVE_PRICES,
    // Wall clock: performance.now() may stand still while the device sleeps.
    private readonly now: () => number = () => Date.now(),
  ) {}

  private table(f: SnapshotFile): Market {
    return f.markets[this.market()] ?? Object.values(f.markets)[0];
  }

  private async fetchLive(): Promise<SnapshotFile> {
    if (!this.live) throw new Error('No live prices');
    const f = await fetchSnapshot(this.live, { cache: 'no-cache', signal: AbortSignal.timeout(LIVE_TIMEOUT_MS) });
    if (this.bundled.date && f.snapshot_date < this.bundled.date) throw new Error('Live prices are older than the bundle');
    return f;
  }

  private load(): Promise<SnapshotFile> {
    if (!this.file) {
      this.loadedAt = this.now();
      const file = this.fetchLive().catch(() => fetchSnapshot(this.bundled.url));
      this.file = file;
      file.then((f) => this.describe(f), () => { if (this.file === file) this.file = null; });
    }
    return this.file;
  }

  private describe(f: SnapshotFile) {
    this.description = `${this.table(f).source}, ${f.snapshot_date}`;
  }

  /** Reload prices loaded hours ago. True when newer prices are in use now; failures keep the current ones. */
  async refresh(): Promise<boolean> {
    if (!this.file || this.now() - this.loadedAt < REFRESH_AFTER_MS) return false;
    this.loadedAt = this.now();
    try {
      const [current, fresh] = await Promise.all([this.file, this.fetchLive()]);
      if (fresh.snapshot_date <= current.snapshot_date) return false;
      this.file = Promise.resolve(fresh);
      this.histories.clear();
      this.describe(fresh);
      return true;
    } catch {
      return false;
    }
  }

  currency(): string {
    return this.market();
  }

  async usdToEur(): Promise<number | null> {
    return (await this.load()).fx?.USD_EUR ?? null;
  }

  async quotes(ids: readonly string[], signal?: AbortSignal): Promise<Map<string, Quote | null>> {
    const file = await this.load();
    signal?.throwIfAborted();
    const t = this.table(file);
    this.describe(file);
    // Finishes are converted from TCGplayer only: Cardmarket has no editions.
    const rate: Conversion = { from: 'USD', rate: file.fx?.USD_EUR ?? 1, date: file.fx?.date ?? file.snapshot_date, source: file.fx?.source ?? '' };
    return new Map(ids.map((id) => {
      const q = t.quotes[id];
      if (!q) return [id, null];
      const asOf = (!q.converted && t.as_of?.[q.basis.split(':')[0]]) || file.snapshot_date;
      const finishes = Object.entries(q.finishes ?? {}).map(([finish, f]) => ({ finish, amount: f.amount, ...(f.converted ? { converted: rate } : {}) }));
      return [id, { amount: q.amount, currency: t.currency, basis: q.basis, asOf, source: t.source, avg7: q.avg7, converted: q.converted,
        ...(q.high ? { high: q.high } : {}), ...(q.unverified ? { unverified: true } : {}),
        ...(finishes.length ? { finish: q.finish, finishes } : {}) }];
    }));
  }

  /** Price series of one version in the selected market, else in the other one; null when there is none. */
  async history(id: string): Promise<PriceSeries | null> {
    const { history } = await this.load();
    return history ? pickSeries((await this.histories.load([id], history)).get(id) ?? [], this.market()) : null;
  }

  /** What these cards were worth over time; null when there is no history yet. */
  async valueHistory(holdings: readonly Holding[]): Promise<ValueSeries | null> {
    const { history, fx } = await this.load();
    if (!history) return null;
    return valueSeries(holdings, await this.histories.load(holdings.map((h) => h.id), history), this.market(), fx?.USD_EUR ?? null);
  }
}
