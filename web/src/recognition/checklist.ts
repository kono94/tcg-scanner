// What is known about a matched card, line by line, and which questions are left for the user
// (docs/MATCH_AND_VALUE_POLICY.md). A line is asked only when the answer changes the price noticeably.
import { isArtwork, languageName, type Catalog, type CatalogCard } from './catalog';
import type { MatchResult } from './policy';
import { DEFAULT_VALUE_SETTINGS, evidenceFor, finishName, formatMoney, quoteForCard, versionPrices, type Quote } from './value';
import { stampRegion, STAMP_CARD } from './stamp';

/** In the order they are asked. 'edition' also covers the finishes of Pokémon cards. */
export const FACTS = ['code', 'language', 'rarity', 'edition'] as const;
export type FactKey = (typeof FACTS)[number];
/** The user looked and could not tell. */
export const KEEP_OPEN = '?';
export type Answers = Partial<Record<FactKey, string>>;
type Quotes = ReadonlyMap<string, Quote | null>;

/**
 * 'sure': read on the card, named by the user, or the only possibility. 'assumed': not seen, but the
 * answer hardly changes the price or follows from a setting. 'open': the user decides.
 * 'unknown': nothing known, and nothing to decide.
 */
export type FactState = 'sure' | 'assumed' | 'open' | 'unknown';

export interface FactChoice {
  value: string;
  label: string;
  price: string;
  hint: string | null;
  low: number | null;
}

export interface Fact {
  key: FactKey;
  label: string;
  state: FactState;
  text: string;
  note: string | null;
  question: string;
  /** More than one: the line can be changed. */
  choices: FactChoice[];
  answered: boolean;
  /** Part of the card (0..1) that shows it. */
  spot: Spot | null;
}

export interface Spot { x: number; y: number; width: number; height: number }

export interface Checklist {
  facts: Fact[];
  /** Questions for the user, in order. */
  ask: FactKey[];
  /** Questions the user could not answer. */
  kept: FactKey[];
  /** Price range of what is still possible, after the assumptions; null while nothing is priced. */
  low: number | null;
  high: number | null;
  currency: string | null;
  converted: boolean;
}

interface Option {
  card: CatalogCard;
  finish: string | null;
  low: number | null;
  high: number | null;
}

const YUGIOH = 'yugioh';

/** How a rarity looks, for the ones that are told apart at a glance. */
const RARITY_LOOK: Record<string, string> = {
  Common: 'No shine at all', Rare: 'Silver name', 'Super Rare': 'Plain name, shiny picture', 'Ultra Rare': 'Gold name, shiny picture',
  'Secret Rare': 'Rainbow name, glittering picture', 'Ultimate Rare': 'Gold name, raised picture', 'Ghost Rare': 'Pale, ghostly picture',
  'Starfoil Rare': 'Stars all over the card', 'Shatterfoil Rare': 'Broken-glass pattern', 'Mosaic Rare': 'Pattern of small squares',
};

const spotOf = (card: { width: number; height: number }, r: Spot): Spot => ({ x: r.x / card.width, y: r.y / card.height, width: r.width / card.width, height: r.height / card.height });
/** Yu-Gi-Oh!: below the picture, edition on the left and set code on the right. */
/** Code and edition of a Yu-Gi-Oh! card stand on one line; the outline may include a sleeve, so the line that was read decides. */
const yugiohSpots = (line = 0.709, editionLine = line): { code: Spot; edition: Spot } => ({ code: { x: 0.665, y: line - 0.025, width: 0.27, height: 0.05 }, edition: { x: 0.04, y: editionLine - 0.0265, width: 0.36, height: 0.053 } });

const valueOf: Record<FactKey, (o: Option) => string | null> = {
  code: (o) => o.card.cardId,
  language: (o) => o.card.language,
  rarity: (o) => (o.card.finish === 'unknown' || o.card.finish === 'n/a' ? null : o.card.finish),
  edition: (o) => o.finish,
};

const known = (answers: Answers, key: FactKey) => (answers[key] === KEEP_OPEN ? undefined : answers[key]);
const distinct = (options: readonly Option[], key: FactKey) => [...new Set(options.map(valueOf[key]))].filter((v): v is string => v !== null);

/** The same card in its other languages. An artwork's other entries are its printings, not translations. */
function translations(card: CatalogCard, catalog: Catalog): CatalogCard[] {
  const family = catalog.family(card.id);
  return family.some(isArtwork) ? [] : family;
}

/** Every version whose price the checklist can need. */
export function checklistIds(found: MatchResult, catalog: Catalog): string[] {
  return [...new Set(found.plausible.flatMap((c) => [c, ...translations(c, catalog)]).map((c) => c.id))];
}

/** The catalog versions that fit the answers. An answer no version fits is left aside. */
function cardsFor(found: MatchResult, answers: Answers, catalog: Catalog): CatalogCard[] {
  let cards = [...found.plausible];
  const keep = (key: FactKey) => {
    const want = known(answers, key);
    if (!want) return;
    const own = cards.filter((c) => valueOf[key]({ card: c, finish: null, low: null, high: null }) === want);
    if (own.length) cards = own;
    else if (key === 'language') {
      const other = [...new Set(cards.flatMap((c) => translations(c, catalog)))].filter((c) => c.language === want);
      if (other.length) cards = other;
    }
  };
  for (const key of ['language', 'code', 'rarity'] as const) keep(key);
  return cards;
}

/** What can be sold as this card: every version in every finish that fits the answers and what was read. */
function optionsFor(found: MatchResult, answers: Answers, quotes: Quotes, catalog: Catalog, withReading = true): Option[] {
  const finish = known(answers, 'edition');
  const options = cardsFor(found, answers, catalog).flatMap((card): Option[] => {
    const own = quotes.get(card.id) ?? null;
    const q = finish || !withReading ? own : quoteForCard(own, null, evidenceFor(card.id, found.reading));
    return q ? versionPrices(card.id, q).map((v, i) => ({ card, finish: v.finish, low: v.amount, high: i === 0 && q.high ? q.high : v.amount }))
      : [{ card, finish: null, low: null, high: null }];
  });
  const fits = finish ? options.filter((o) => o.finish === finish) : [];
  return fits.length ? fits : options;
}

/** The decision after the user's answers; the answers a changed earlier one made impossible no longer count. */
export function applyAnswers(found: MatchResult, answers: Answers, quotes: Quotes | null, catalog: Catalog): MatchResult {
  const plausible = cardsFor(found, answers, catalog), language = known(answers, 'language'), want = known(answers, 'edition');
  const finish = want && (!quotes || optionsFor(found, answers, quotes, catalog).some((o) => o.finish === want)) ? want : undefined;
  const preferred = plausible.length === 1 ? plausible[0]
    : found.preferred && (isArtwork(found.preferred) || plausible.includes(found.preferred)) ? found.preferred : plausible[0] ?? null;
  const open = { printing: new Set(plausible.map((c) => `${c.cardId}|${c.finish}`)).size > 1, language: new Set(plausible.map((c) => c.language)).size > 1 };
  return {
    ...found, plausible, preferred, finish: finish ?? found.finish,
    ...(language ? { observedLanguage: language, languageEvidence: 'user' as const, languageAssumed: false, languageFallback: false } : {}),
    unresolved: found.unresolved.filter((u) => (u === 'printing' || u === 'language' ? open[u] : true)),
  };
}

const range = (options: readonly Option[]) => {
  const priced = options.filter((o) => o.low !== null);
  return priced.length ? { low: Math.min(...priced.map((o) => o.low!)), high: Math.max(...priced.map((o) => o.high!)) } : null;
};

/** Options that differ in this fact and the later ones only. */
function groups(options: readonly Option[], key: FactKey): Option[][] {
  const earlier = FACTS.slice(0, FACTS.indexOf(key)), by = new Map<string, Option[]>();
  for (const o of options) {
    const at = earlier.map((k) => valueOf[k](o)).join('|');
    by.set(at, [...(by.get(at) ?? []), o]);
  }
  return [...by.values()];
}

/**
 * How far the prices of two answers are apart at most; null when there are no two prices to compare.
 * A set or rarity without a price may be cheap, so a valuable one beside it still counts.
 */
function gapOf(options: readonly Option[], key: FactKey): number | null {
  let gap: number | null = null;
  for (const group of groups(options, key)) {
    const ranges = distinct(group, key).flatMap((v) => range(group.filter((o) => valueOf[key](o) === v)) ?? []);
    if (ranges.length === 1 && (key === 'code' || key === 'rarity') && distinct(group, key).length > 1) ranges.push({ low: 0, high: 0 });
    if (ranges.length < 2) continue;
    const spread = (at: 'low' | 'high') => Math.max(...ranges.map((r) => r[at])) - Math.min(...ranges.map((r) => r[at]));
    gap = Math.max(gap ?? 0, spread('low'), spread('high'));
  }
  return gap;
}

/** The value taken without asking: what the price stands for by default, else the cheapest. */
function assumedOption(group: readonly Option[], key: FactKey, found: MatchResult): Option {
  const own = found.preferred && !isArtwork(found.preferred) ? group.find((o) => o.card.id === found.preferred!.id) : undefined;
  if (own) return own; // the first finish of a quote is the one its price stands for
  const cheapest = group.reduce((best, o) => (o.low !== null && (best.low === null || o.low < best.low) ? o : best));
  return key === 'edition' ? group.find((o) => o.card.id === cheapest.card.id) ?? cheapest : cheapest;
}

function priceText(options: readonly Option[], currency: string | null, askGap: number): string {
  const r = range(options);
  if (!r || !currency) return 'no price';
  const money = (n: number) => formatMoney(n, currency);
  if (r.high - r.low < askGap) return money(r.low);
  const amounts = [...new Set(options.flatMap((o) => (o.low === null ? [] : [o.low, o.high!])))];
  return amounts.length === 2 ? `${money(r.low)} or ${money(r.high)}` : `${money(r.low)} to ${money(r.high)}`;
}

/**
 * The lines of a matched card. `found` is the scanner's own result (or the card the user picked);
 * without quotes nothing can be asked yet.
 */
export function checklist(found: MatchResult, answers: Answers, quotes: Quotes | null, catalog: Catalog, settings = DEFAULT_VALUE_SETTINGS): Checklist {
  const prices: Quotes = quotes ?? new Map(), { askGap } = settings;
  const first = found.preferred ?? found.plausible[0], game = first?.game ?? '', yugioh = game === YUGIOH, reading = found.reading;
  const currency = [...prices.values()].find((q) => q)?.currency ?? null;
  const possible = optionsFor(found, answers, prices, catalog);
  let left = possible;
  const language = found.observedLanguage ?? known(answers, 'language') ?? (yugioh ? null : left[0]?.card.language ?? null);
  // A result that names one version stands for it while prices are missing.
  const settled = !!found.preferred && !isArtwork(found.preferred);
  const facts: Fact[] = [], ask: FactKey[] = [], kept: FactKey[] = [];

  for (const key of FACTS) {
    const values = distinct(left, key), gap = values.length > 1 ? gapOf(left, key) : null, answer = answers[key];
    const open = gap !== null && gap >= askGap;
    let state: FactState = values.length === 1 ? 'sure' : 'unknown';
    if (open) {
      state = 'open';
      (answer === KEEP_OPEN ? kept : ask).push(key);
    } else if (gap !== null || (values.length > 1 && settled)) {
      state = 'assumed';
      left = groups(left, key).flatMap((group) => {
        const value = valueOf[key](assumedOption(group, key, found));
        return group.filter((o) => valueOf[key](o) === value);
      });
    } else if (key === 'rarity' && !known(answers, 'rarity') && distinct(possible, 'rarity').length > 1) state = 'unknown'; // it follows from a set code nobody read
    const answered = !!known(answers, key) && values.length === 1 && values[0] === answer;
    const others = optionsFor(found, { ...answers, [key]: undefined }, prices, catalog, key !== 'edition');
    const shown = key === 'language' && !yugioh ? [...new Set([...distinct(others, key), ...found.plausible.flatMap((c) => translations(c, catalog)).map((c) => c.language)])] : distinct(others, key);
    const choices = shown.map((value): FactChoice => {
      const fits = key === 'language' ? optionsFor(found, { ...answers, language: value }, prices, catalog) : others.filter((o) => valueOf[key](o) === value);
      return { value, price: quotes ? priceText(fits, currency, askGap) : '', low: range(fits)?.low ?? null, ...choiceText(key, value, shown, fits[0]?.card) };
    }).sort((a, b) => Number(b.label.startsWith('Yes,')) - Number(a.label.startsWith('Yes,')) || (a.low ?? Infinity) - (b.low ?? Infinity));
    const now = state === 'assumed' ? distinct(left, key) : state === 'unknown' ? [] : values;
    const fact = describe(key, { state, answered, value: now.length === 1 ? now[0] : null, gap });
    if (fact) facts.push({ key, choices, answered, ...fact });
  }
  const total = range(left);
  return { facts, ask, kept, low: total?.low ?? null, high: total?.high ?? null, currency,
    converted: left.some((o) => !!prices.get(o.card.id)?.converted) };

  function describe(key: FactKey, at: { state: FactState; answered: boolean; value: string | null; gap: number | null }): Omit<Fact, 'key' | 'choices' | 'answered'> | null {
    const { answered, value, gap } = at;
    let { state } = at;
    let note: string | null = state === 'assumed' && gap !== null ? (possible.some((o) => o.low === null) ? null : gap === 0 ? 'same price' : `only ${formatMoney(gap, currency!)} apart`) : null;
    const card = left[0]?.card;
    if (key === 'code') {
      const number = !yugioh && (reading?.number ?? card?.number);
      const read = yugioh && !answered ? reading?.code : null;
      const text = state === 'open' ? 'Still open' : read ?? (!value ? 'Not read' : number || value);
      if (state === 'assumed' && yugioh) return { label: 'Set code', state, text: 'Not read', note, question: 'Which set code is on it?', spot: yugiohSpots(reading?.line).code };
      if (state === 'sure' && yugioh && !read && !answered) note = 'only one known';
      return { label: yugioh ? 'Set code' : 'Number', state, text, note, question: yugioh ? 'Which set code is on it?' : 'Which number is on it?',
        spot: yugioh ? yugiohSpots(reading?.line).code : card?.number ? { x: card.numberLeft ? 0.02 : 0.56, y: 0.915, width: 0.42, height: 0.06 } : null };
    }
    if (key === 'language') {
      const line = { label: 'Language', question: 'Which language is it?', spot: null };
      if (state === 'open') return { ...line, state, text: 'Still open', note };
      if (yugioh && !found.observedLanguage && !answered) return { ...line, state: 'unknown', text: 'Not read', note: null };
      if (!answered && !found.observedLanguage && found.languageEvidence !== 'user') {
        const others = card ? translations(card, catalog).length > 1 : false;
        if (state === 'sure' && others) { state = 'assumed'; note = found.languageEvidence === 'setting' ? 'from your settings' : null; }
      }
      const text = yugioh ? found.observedLanguage ?? value : value;
      return { ...line, state, text: text ? languageName(text) : 'Not known', note: state === 'assumed' ? note : found.languageFallback && !answered ? `no ${languageName(found.preferredLanguage)} one` : null };
    }
    if (key === 'rarity') {
      if (!yugioh) return null;
      const only = state === 'sure' && !answered;
      return { label: 'Rarity', state, text: state === 'open' ? 'Still open' : value ?? 'Not known', note: only ? 'only one in this set' : note, question: 'Which rarity is it?', spot: null };
    }
    const stamp = !yugioh ? card?.stamp : undefined;
    const spot = yugioh ? yugiohSpots(reading?.line, reading?.editionLine).edition : stamp ? spotOf(STAMP_CARD, stampRegion(stamp)) : null;
    const all = distinct(optionsFor(found, { ...answers, edition: undefined }, prices, catalog, false), 'edition');
    const line = { label: yugioh || (all.length > 0 && all.every((f) => /^(1st|Unlimited|Limited)/.test(f))) ? 'Edition' : 'Version', question: editionQuestion(all), spot };
    if (state === 'open') return { ...line, state, text: 'Still open', note };
    const edition = reading?.edition ?? null, reverse = card ? evidenceFor(card.id, reading)?.reverse : null;
    if (!answered && (edition || typeof reverse === 'boolean')) {
      const text = value ? finishName(value) : edition ? finishName(edition) : reverse ? 'Reverse holo' : 'Not a reverse holo';
      if (state === 'assumed') return { ...line, state, text, note };
      // No edition text and no foil pattern is a conclusion, not something read.
      const seen = reverse === true || (!!edition && edition !== 'Unlimited');
      if (state === 'sure' && !seen && all.length < 2) return { ...line, state: 'assumed', text, note: 'no mark seen' };
      return { ...line, state: seen ? 'sure' : 'assumed', text, note: seen ? null : edition ? (yugioh ? 'no edition text seen' : 'no stamp seen') : 'no reverse foil seen' };
    }
    if (value) return { ...line, state, text: finishName(value), note: state === 'sure' && !answered ? 'only one sold' : note };
    return yugioh ? { ...line, state: 'unknown', text: 'Not read', note: null } : null;
  }

  function editionQuestion(all: readonly string[]): string {
    if (all.length !== 2) return 'Which version is it?';
    if (all.some((f) => f.startsWith('1st'))) return yugioh ? `Does it say “${language === 'de' ? '1. Auflage' : '1st Edition'}”?` : 'Does it have the 1st Edition stamp?';
    if (all.includes('Limited')) return `Does it say “${language === 'de' ? 'Limitierte Auflage' : 'Limited Edition'}”?`;
    return all.some((f) => f.startsWith('Reverse')) ? 'Is it a reverse holo?' : 'Which version is it?';
  }

  function choiceText(key: FactKey, value: string, all: readonly string[], card: CatalogCard | undefined): { label: string; hint: string | null } {
    if (key === 'language') return { label: languageName(value), hint: null };
    if (key === 'rarity') return { label: value, hint: RARITY_LOOK[value] ?? null };
    if (key === 'code') return card?.number ? { label: card.number, hint: value } : { label: value, hint: card && card.printing !== 'unknown' ? card.printing : null };
    const marked = (f: string) => /^(1st|Limited)/.test(f) ? 2 : f.startsWith('Reverse') ? 1 : 0, name = finishName(value);
    if (all.length !== 2 || marked(all[0]) === marked(all[1])) return { label: name, hint: null };
    return { label: `${marked(value) > marked(all.find((f) => f !== value)!) ? 'Yes' : 'No'}, ${name}`, hint: null };
  }
}
