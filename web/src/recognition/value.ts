// Value status, preferred estimate and plausible-versions range (docs/MATCH_AND_VALUE_POLICY.md).
// Missing prices are unknown, never zero. Ranges are envelopes, not confidence intervals.
import type { CatalogCard } from './catalog';
import type { MatchResult } from './policy';
import type { PrintingReading } from './printing';

/** A quote estimated from the other market's price at a recorded exchange rate. */
export interface Conversion {
  from: string;
  rate: number;
  date: string;
  source: string;
}

/** Another finish or edition the same catalog card is sold in. */
export interface FinishPrice {
  finish: string;
  amount: number;
  converted?: Conversion;
}

export interface Quote {
  amount: number;
  currency: string;
  basis: string;
  asOf: string;
  source: string;
  /** The shops disagree and it is open which price belongs to this card: it is worth `amount` to `high`. */
  high?: number;
  /** The shop product could not be confirmed and there is no second price to compare. */
  unverified?: boolean;
  /** Average of the last 7 days, where the market publishes one. */
  avg7?: number;
  /** Set when this market had no own price for the version. */
  converted?: Conversion;
  /** Finish or edition `amount` stands for, when the card is sold in several. */
  finish?: string;
  /** The other finishes and editions. Which one a scanned card is stays open until read or chosen. */
  finishes?: FinishPrice[];
}

/** One sellable version of a card with its price. */
export interface VersionPrice {
  id: string;
  finish: string | null;
  amount: number;
  converted: boolean;
}

export interface ValueSettings {
  /** An alternative at or above this amount can be materially valuable. */
  valuableAmount: number;
  /** Alternative/preferred ratio that counts as a material spread. */
  spreadRatio: number;
}

/** Defaults need evaluation; they are product placeholders. */
export const DEFAULT_VALUE_SETTINGS: ValueSettings = { valuableAmount: 20, spreadRatio: 3 };

export type ValueCue =
  | { kind: 'check-variant'; alternative: CatalogCard; finish: string | null; amount: number }
  | { kind: 'variant-unpriced'; alternative: CatalogCard }
  | null;

export interface ValueSummary {
  status: 'known' | 'partial' | 'unknown';
  currency: string | null;
  preferred: Quote | null;
  /** Price of the version the evidence supports; with the version open, the cheapest one, marked `assumed`. */
  likely: (VersionPrice & { assumed: boolean }) | null;
  /** The most expensive version not ruled out, when it is worth more than the likely one. */
  potential: VersionPrice | null;
  /** A finish of the shown version that is still open and would be worth far less than its price. */
  drop: VersionPrice | null;
  /** Finishes and editions of the shown version, the assumed one first; empty when there is no choice. */
  finishes: string[];
  /** Range over the catalog versions, each in the finish its quote stands for. */
  low: number | null;
  /** Null when any plausible version is unpriced: the upper bound is unknown. */
  high: number | null;
  priced: number;
  plausible: number;
  rangeIncomplete: boolean;
  cue: ValueCue;
  asOf: string | null;
  source: string | null;
  /** Some priced version's quote is converted from the other currency. */
  converted: boolean;
}

const FINISH_NAMES: Record<string, string> = {
  Normal: 'Normal', Holofoil: 'Holo', Foil: 'Foil', 'Reverse Holofoil': 'Reverse holo', Limited: 'Limited Edition',
  '1st Edition': '1st Edition', '1st Edition Holofoil': '1st Edition holo', Unlimited: 'Unlimited', 'Unlimited Holofoil': 'Unlimited holo',
};

export function finishName(finish: string): string {
  return FINISH_NAMES[finish] ?? finish;
}

/** The quote of one finish; null when that finish has no price. Without a finish the quote stays open. */
export function quoteInFinish(quote: Quote | null, finish: string | null | undefined): Quote | null {
  if (!quote || !finish) return quote;
  const { finishes, ...own } = quote;
  if (quote.finish === finish) return own;
  const other = finishes?.find((f) => f.finish === finish);
  return other ? { ...own, amount: other.amount, finish, avg7: undefined, high: undefined, converted: other.converted } : null;
}

/** What was read on the card that rules finishes out. */
export type FinishEvidence = Pick<PrintingReading, 'edition' | 'reverse'>;

/** What a reading says about one version: a reverse holo is only known among the versions its reader knows. */
export function evidenceFor(id: string, read: PrintingReading | undefined): FinishEvidence | undefined {
  return read && { edition: read.edition, reverse: read.reverseOf && !read.reverseOf.includes(id) ? null : read.reverse };
}

/** The quote of a chosen finish, else of the finishes that fit what was read on the card; several stay open. */
export function quoteForCard(quote: Quote | null, finish: string | null | undefined, read: FinishEvidence | undefined): Quote | null {
  if (!quote || finish || !read) return quoteInFinish(quote, finish);
  const all = [quote.finish, ...(quote.finishes ?? []).map((f) => f.finish)].filter((f): f is string => !!f);
  const left = finishesLeft(all, read);
  if (left.length === all.length) return quote;
  const first = quoteInFinish(quote, left[0])!, finishes = quote.finishes!.filter((f) => f.finish !== left[0] && left.includes(f.finish));
  return finishes.length ? { ...first, finishes } : first;
}

const isReverse = (finish: string) => finish.startsWith('Reverse');
const isEdition = (finish: string) => finish.startsWith('1st Edition') || finish === 'Limited';

/** The listed finishes that fit what was read, in their order. Evidence no listed finish fits is left aside. */
function finishesLeft(finishes: readonly string[], { edition, reverse }: FinishEvidence): string[] {
  let left = [...finishes];
  const keep = (fits: (f: string) => boolean) => { const some = left.filter(fits); if (some.length) left = some; };
  if (edition) keep(left.includes(edition) ? (f) => f === edition : edition === 'Unlimited' ? (f) => !isEdition(f) : (f) => f.startsWith(edition));
  if (typeof reverse === 'boolean') keep((f) => isReverse(f) === reverse);
  return left;
}

/** The one listed finish that fits what was read on the card; undefined when nothing was read or several fit. */
export function finishRead(finishes: readonly string[], read: FinishEvidence | undefined): string | undefined {
  const left = read && (read.edition || typeof read.reverse === 'boolean') ? finishesLeft(finishes, read) : [];
  return left.length === 1 ? left[0] : undefined;
}

/** Every sellable version behind a quote, the one it stands for first. */
export function versionPrices(id: string, q: Quote): VersionPrice[] {
  return [{ id, finish: q.finish ?? null, amount: q.amount, converted: !!q.converted },
    ...(q.finishes ?? []).map((f) => ({ id, finish: f.finish, amount: f.amount, converted: !!f.converted }))];
}

/** The most expensive of `options` when it would change the value materially compared to `base`. */
export function materialVersion(options: readonly VersionPrice[], base: number | null, settings = DEFAULT_VALUE_SETTINGS): VersionPrice | null {
  const top = highest(options);
  return top && top.amount >= settings.valuableAmount && (base === null || top.amount >= base * settings.spreadRatio) ? top : null;
}

/** The cheapest other finish of a valuable quote when it would change the value materially. */
export function materialDrop(id: string, quote: Quote, settings = DEFAULT_VALUE_SETTINGS): VersionPrice | null {
  const [own, ...others] = versionPrices(id, quote);
  const low = others.reduce<VersionPrice | null>((best, o) => (!best || o.amount < best.amount ? o : best), null);
  return low && own.amount >= settings.valuableAmount && own.amount >= low.amount * settings.spreadRatio ? low : null;
}

export function highest(options: readonly VersionPrice[]): VersionPrice | null {
  return options.reduce<VersionPrice | null>((best, o) => (!best || o.amount > best.amount ? o : best), null);
}

export function summarizeValue(match: MatchResult, quotes: ReadonlyMap<string, Quote | null>, settings = DEFAULT_VALUE_SETTINGS): ValueSummary {
  const versions = match.plausible;
  const quoteOf = (c: CatalogCard) => quoteForCard(quotes.get(c.id) ?? null, match.finish, evidenceFor(c.id, match.reading));
  const priced = versions.map((c) => ({ card: c, quote: quoteOf(c) })).filter((v): v is { card: CatalogCard; quote: Quote } => v.quote !== null);
  const currencies = new Set(priced.map((p) => p.quote.currency));
  if (currencies.size > 1) throw new Error('Mixed currencies need an explicit conversion');
  const amounts = priced.map((p) => p.quote.amount);
  const complete = priced.length === versions.length;
  const preferred = match.preferred ? quoteOf(match.preferred) : null;
  const languageOpen = match.unresolved.includes('language');
  const options = priced.flatMap((p) => versionPrices(p.card.id, p.quote));
  const cheapest = priced.reduce<{ card: CatalogCard; quote: Quote } | null>((best, p) => (!best || p.quote.amount < best.quote.amount ? p : best), null);
  const shown = preferred ? { card: match.preferred!, quote: preferred } : cheapest;
  const likely = shown && { ...versionPrices(shown.card.id, shown.quote)[0], assumed: versions.length > 1 && (!preferred || match.unresolved.includes('printing')) || !!shown.quote.finishes?.length };
  const top = highest(options);
  // The spread is measured from the assumed version's price, else (an artwork whose printing is
  // open) from the cheapest priced version; with a single price there is nothing to compare.
  const base = preferred?.amount ?? (priced.length > 1 || versions.length === 1 ? cheapest?.quote.amount ?? null : null);
  const others = options.filter((o) => !preferred || o.id !== match.preferred!.id || o.finish !== (preferred.finish ?? null));
  let cue: ValueCue = null;
  const valuable = versions.length > 1 || options.length > 1 ? materialVersion(others, base, settings) : null;
  if (valuable) cue = { kind: 'check-variant', alternative: versions.find((c) => c.id === valuable.id)!, finish: valuable.finish, amount: valuable.amount };
  else if (languageOpen) {
    const unpriced = versions.find((c) => c.id !== match.preferred?.id && !quotes.get(c.id));
    if (unpriced) cue = { kind: 'variant-unpriced', alternative: unpriced };
  }
  // Only a single version offers a choice of finish: another printing may come in other finishes.
  const open = match.preferred && versions.some((c) => c.id === match.preferred!.id) ? match.preferred : versions.length === 1 ? versions[0] : null;
  const listed = open && quotes.get(open.id);
  return {
    status: priced.length === 0 ? 'unknown' : complete ? 'known' : 'partial',
    currency: priced[0]?.quote.currency ?? null,
    preferred,
    likely,
    potential: top && likely && top.amount > likely.amount ? top : null,
    drop: shown && materialDrop(shown.card.id, shown.quote, settings),
    finishes: listed?.finishes?.length ? versionPrices(open!.id, listed).flatMap((v) => v.finish ?? []) : [],
    low: amounts.length ? Math.min(...amounts) : null,
    high: complete && amounts.length ? Math.max(...amounts) : null,
    priced: priced.length,
    plausible: versions.length,
    rangeIncomplete: !complete,
    cue,
    asOf: priced[0]?.quote.asOf ?? null,
    source: priced[0]?.quote.source ?? null,
    converted: priced.some((p) => p.quote.converted),
  };
}

/** An amount in another currency at the snapshot's exchange rate; null without a rate. */
export function convertAmount(amount: number, from: string, to: string, usdToEur: number | null): number | null {
  if (from === to) return amount;
  if (!usdToEur) return null;
  return from === 'USD' && to === 'EUR' ? amount * usdToEur : from === 'EUR' && to === 'USD' ? amount / usdToEur : null;
}

export function formatMoney(amount: number, currency: string, estimated = false): string {
  const symbol = currency === 'USD' ? '$' : currency === 'EUR' ? '€' : currency + ' ';
  const digits = amount < 10 ? 2 : 0;
  return (estimated ? '≈' : '') + symbol + amount.toFixed(digits);
}

/** The preferred estimate, marked with ≈ when converted from the other currency; a range when the shops disagree. */
export function formatQuote(q: Pick<Quote, 'amount' | 'currency' | 'high'> & { converted?: unknown }): string {
  const amount = formatMoney(q.amount, q.currency, !!q.converted);
  return q.high ? `${amount}–${formatMoney(q.high, q.currency)}` : amount;
}

/** Why a price is open although the card is known; null when it is not. */
export function doubtText(q: { high?: number; unverified?: boolean }): string | null {
  return q.high ? 'The shops disagree on this card. Its price lies in this range.' : q.unverified ? 'Not confirmed that this price belongs to exactly this card.' : null;
}

export function formatRange(v: ValueSummary): string {
  if (v.low === null || !v.currency) return 'Value unknown';
  const low = formatMoney(v.low, v.currency, v.converted);
  if (v.high === null) return `${low} – unknown`;
  return v.high === v.low ? low : `${low}–${formatMoney(v.high, v.currency)}`;
}
