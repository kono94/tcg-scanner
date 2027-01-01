// Match decision and preferred-language resolution (docs/MATCH_AND_VALUE_POLICY.md).
// Retrieval identifies an artwork family; language/printing stay unresolved unless observed.
import { Catalog, isArtwork, isBack, versionsOf, type CatalogCard } from './catalog';
import type { Hit } from './gallery';
import { printingKey, type PrintingReading } from './printing';
import type { PrintedNumber } from './collector-number';
import type { StampPlace } from './stamp';

export interface MatchThresholds {
  /** Minimum cosine similarity of the best hit. */
  minScore: number;
  /** Minimum gap to the best hit outside the matched artwork family. */
  minMargin: number;
  /** False until thresholds come from an independent calibration set. */
  calibrated: boolean;
}

/** Placeholder defaults. Not calibrated and not chosen from test results. */
export const DEFAULT_THRESHOLDS: MatchThresholds = { minScore: 0.45, minMargin: 0.05, calibrated: false };

/**
 * A same-art reprint stays possible while its reference scores this close to the best one.
 * Uncalibrated: wide on purpose, because dropping a valuable reprint costs more than an extra check.
 */
export const REPRINT_GAP = 0.1;

/** What tells versions of a card apart: one of these collector numbers, the 1st Edition stamp at its place, or what a reverse holo is told by. */
export type CardMark = { numbers: PrintedNumber[] } | StampPlace | NonNullable<CatalogCard['reverse']>;

export interface BackThresholds {
  /** Minimum cosine similarity of the best card-back reference. */
  minScore: number;
  /** Minimum gap from the best card-back hit to the best real-card hit. */
  minMargin: number;
  calibrated: boolean;
}

/**
 * Uncalibrated defaults for card backs (scripts/release/evaluate_card_backs.py, 2026-10-17): the 298
 * real front crops scored at most 0.34 against a back row and the closest card references (Poké
 * Ball trainers) 0.57, while held-out real back scans and synthetic photo-like back views scored
 * at least 0.77 with a margin of at least 0.35 to the best card. Few, partly synthetic positives
 * and no phone captures: not a calibrated operating point.
 */
export const DEFAULT_BACK_THRESHOLDS: BackThresholds = { minScore: 0.65, minMargin: 0.1, calibrated: false };

/** 'setting': the user scoped the app to one card language (EN or DE) in Settings. */
export type LanguageEvidence = 'observed' | 'not-read' | 'user' | 'setting';

export interface MatchResult {
  kind: 'matched';
  top: Hit;
  /** Best hit from a different artwork family, used for the margin. */
  competitor: Hit | null;
  margin: number;
  /** Every catalog version compatible with the matched artwork (plausible candidates). */
  plausible: CatalogCard[];
  observedLanguage: string | null;
  languageEvidence: LanguageEvidence;
  preferredLanguage: string;
  /**
   * Preferred compatible interpretation. When the wanted language has no version of this artwork
   * (e.g. no German One Piece), the matched version stands in (`languageFallback`), so a matched
   * card always has a version to price. Null only for an empty family.
   */
  preferred: CatalogCard | null;
  /** The wanted language has no version of this artwork; `preferred` is the matched one instead. */
  languageFallback: boolean;
  languageAssumed: boolean;
  unresolved: string[];
  /** Finish or edition of `preferred` the user chose; absent while it is open. */
  finish?: string;
  /** Set code, language and edition read on the card. */
  reading?: PrintingReading;
  thresholds: MatchThresholds;
}

export interface NoMatch {
  kind: 'not-found' | 'match-unclear';
  top: Hit | null;
  competitor: Hit | null;
  margin: number;
  thresholds: MatchThresholds;
}

/** The crop shows a card back: not a card match, never priced or counted as a card. */
export interface BackResult {
  kind: 'back';
  /** Best card-back hit (identity `back:<game>`). */
  top: Hit;
  game: string;
  /** Best real-card hit, used for the margin. */
  competitor: Hit | null;
  margin: number;
  thresholds: BackThresholds;
}

export type MatchDecision = MatchResult | NoMatch | BackResult;

export interface MatchOptions {
  preferredLanguage: string;
  /** Language read from the card (OCR or user); null when not established. */
  observedLanguage?: string | null;
  /** The user collects one language: that version is the card (not an assumption among alternatives). */
  languageFromSetting?: boolean;
  thresholds?: MatchThresholds;
  backThresholds?: BackThresholds;
}

export function decideMatch(hits: readonly Hit[], catalog: Catalog, options: MatchOptions): MatchDecision {
  const thresholds = options.thresholds ?? DEFAULT_THRESHOLDS;
  const top = hits[0] ?? null;
  if (!top) return { kind: 'not-found', top: null, competitor: null, margin: 0, thresholds };
  const topCard = catalog.get(top.identity);
  if (isBack(topCard)) {
    // A back is never a card match: either a confident back, or unresolved.
    const back = options.backThresholds ?? DEFAULT_BACK_THRESHOLDS;
    const competitor = hits.find((h) => !isBack(catalog.get(h.identity))) ?? null;
    const margin = competitor ? top.score - competitor.score : top.score;
    if (top.score >= back.minScore && margin >= back.minMargin) {
      return { kind: 'back', top, game: topCard!.game, competitor, margin, thresholds: back };
    }
    return { kind: top.score < thresholds.minScore ? 'not-found' : 'match-unclear', top, competitor, margin, thresholds };
  }
  const family = catalog.family(top.identity);
  const reprints = catalog.reprints(top.identity);
  const familyIds = new Set([...family, ...reprints].map((c) => c.id));
  // Ambiguity is measured against the next distinct artwork, not another version of the same one.
  const competitor = hits.find((h) => !familyIds.has(h.identity)) ?? null;
  const margin = competitor ? top.score - competitor.score : top.score;
  if (top.score < thresholds.minScore) return { kind: 'not-found', top, competitor, margin, thresholds };
  if (margin < thresholds.minMargin) return { kind: 'match-unclear', top, competitor, margin, thresholds };

  const observed = options.observedLanguage ?? null;
  const wanted = observed ?? options.preferredLanguage;
  if (isArtwork(topCard)) {
    // The artwork is the match; which printing it is stays open, so every printing is plausible.
    const printings = versionsOf(family);
    return {
      kind: 'matched', top, competitor, margin, plausible: printings,
      observedLanguage: observed, languageEvidence: observed ? 'observed' : 'not-read', preferredLanguage: options.preferredLanguage,
      preferred: topCard!, languageFallback: !family.some((c) => c.language === wanted), languageAssumed: false,
      unresolved: printings.length > 1 ? ['printing'] : [], thresholds,
    };
  }
  const inWanted = family.find((c) => c.language === wanted) ?? null;
  const languages = new Set(family.map((c) => c.language));
  const preferred = inWanted ?? catalog.get(top.identity) ?? family[0] ?? null;
  const languageFallback = inWanted === null;
  const scoped = !observed && !!options.languageFromSetting && inWanted !== null;
  const unresolved: string[] = [];
  if (!observed && !scoped && languages.size > 1) unresolved.push('language');
  if (family.some((c) => c.finish === 'unknown')) unresolved.push('finish');
  // The artwork does not tell its reprints apart: those the image fits nearly as well stay possible.
  const near = new Set(hits.filter((h) => top.score - h.score <= REPRINT_GAP).map((h) => catalog.get(h.identity)?.family));
  const possible = reprints.filter((c) => near.has(c.family) && (!scoped || c.language === preferred!.language));
  if (possible.length) unresolved.push('printing');
  return {
    kind: 'matched', top, competitor, margin,
    plausible: [...(scoped ? [preferred!] : family), ...possible],
    observedLanguage: observed,
    languageEvidence: observed ? 'observed' : scoped ? 'setting' : 'not-read',
    preferredLanguage: options.preferredLanguage,
    preferred,
    languageFallback,
    // Without observed language, a preferred-language interpretation is an assumption, not a detection.
    // A fallback is no assumption when the artwork exists in a single language only.
    languageAssumed: !observed && !scoped && preferred !== null && (!languageFallback || languages.size > 1),
    unresolved,
    thresholds,
  };
}

/** Artworks this close to the best one may still turn out right when their code is read. */
const READING_GAP = 0.15, READING_ARTWORKS = 3;

function readableArtworks(hits: readonly Hit[], catalog: Catalog): Hit[] {
  if (!hits.length || !isArtwork(catalog.get(hits[0].identity))) return [];
  const seen = new Set<string>();
  return hits.filter((h) => {
    const card = catalog.get(h.identity);
    if (!card || !isArtwork(card) || hits[0].score - h.score > READING_GAP || seen.has(card.family)) return false;
    seen.add(card.family);
    return true;
  }).slice(0, READING_ARTWORKS);
}

/** Catalog codes to look for on the card: every printing of the closest artworks. Empty when there is nothing to read. */
export function printingCodes(hits: readonly Hit[], catalog: Catalog): string[] {
  return [...new Set(readableArtworks(hits, catalog).flatMap((h) => versionsOf(catalog.family(h.identity)).map((c) => c.cardId)))];
}

/**
 * Narrow a decision by what was read on the card. A code needs the artwork to agree (it was only
 * looked for among the closest ones), so it also settles an unclear match. A German or old code
 * stands for the English printing with the same set and number; several rarities of it stay open.
 */
export function applyPrinting(decision: MatchDecision, hits: readonly Hit[], reading: PrintingReading, catalog: Catalog, preferredLanguage: string): MatchDecision {
  if (decision.kind === 'back') return decision;
  if (reading.code) {
    const key = printingKey(reading.code);
    for (const hit of readableArtworks(hits, catalog)) {
      const family = catalog.family(hit.identity), printings = versionsOf(family).filter((c) => !isArtwork(c) && printingKey(c.cardId) === key);
      if (!printings.length) continue;
      const ids = new Set(family.map((c) => c.id));
      const competitor = hits.find((h) => !ids.has(h.identity)) ?? null;
      return { kind: 'matched', top: hit, competitor, margin: competitor ? hit.score - competitor.score : hit.score, plausible: printings,
        observedLanguage: reading.language, languageEvidence: reading.language ? 'observed' : 'not-read', preferredLanguage,
        preferred: printings.length === 1 ? printings[0] : catalog.get(hit.identity)!, languageFallback: false, languageAssumed: false,
        unresolved: printings.length > 1 ? ['printing'] : [], reading, thresholds: decision.thresholds };
    }
  }
  if (decision.kind !== 'matched') return decision;
  const numbered = reading.number ? withNumber(decision, reading, catalog) : decision;
  const m = reading.edition ? withEdition(numbered, reading) : numbered;
  return typeof reading.reverse === 'boolean' ? withReverse(m, reading, catalog) : m;
}

/** The number settles which of the cards with this picture it is, also one the image fits less well. */
function withNumber(decision: MatchResult, reading: PrintingReading, catalog: Catalog): MatchResult {
  const languages = new Set(decision.plausible.map((c) => c.language)), same = samePicture(decision, catalog).filter((c) => c.number === reading.number);
  const cards = same.some((c) => languages.has(c.language)) ? same.filter((c) => languages.has(c.language)) : same;
  if (!cards.length) return decision;
  return { ...decision, plausible: cards, preferred: cards.find((c) => c.language === decision.preferred?.language) ?? cards[0],
    unresolved: decision.unresolved.filter((u) => u !== 'printing'), reading: { code: null, language: null, edition: null, number: reading.number } };
}

/** Every version of the matched picture in all sets. */
function samePicture(decision: MatchResult, catalog: Catalog): CatalogCard[] {
  return [...new Set([...decision.plausible, ...catalog.family(decision.top.identity), ...catalog.reprints(decision.top.identity)])];
}

function withEdition(decision: MatchResult, reading: PrintingReading): MatchResult {
  const edition = { ...decision, reading: { ...reading, code: null } };
  const stamped = decision.plausible.filter((c) => c.stamp);
  // The number named a card that was never printed with the stamp.
  if (decision.reading?.number && !stamped.length) return decision;
  if (reading.edition !== '1st Edition' || !stamped.length) return edition;
  // The stamp rules out the sets that were never printed with it (Base Set 2).
  const preferred = decision.preferred?.stamp ? decision.preferred : stamped.find((c) => c.language === decision.preferred?.language) ?? stamped[0];
  return { ...edition, plausible: stamped, preferred,
    unresolved: decision.unresolved.filter((u) => u !== 'printing' || stamped.some((c) => c.family !== preferred.family)) };
}

/** Pokémon sets from before reverse holos existed. */
const NO_REVERSE_HOLOS = /^(base\d|basep|gym\d|neo\d)-/;

function withReverse(decision: MatchResult, reading: PrintingReading, catalog: Catalog): MatchResult {
  const seen = (cards: readonly CatalogCard[]) => ({ ...decision, reading: { ...reading, code: null, reverseOf: cards.map((c) => c.id) } });
  const settled = !!decision.reading?.number;
  const own = [...new Set([...decision.plausible, ...(settled ? [] : catalog.family(decision.top.identity))])].filter((c) => c.reverse);
  if (settled && !own.length) return decision;
  if (!reading.reverse || !patterned(decision, catalog).length) return seen(own);
  // The older sets with the same picture had no reverse holos. A later one did (XY Evolutions), and its
  // foil was never tested against this reader, so it stays possible,
  // and is assumed when the picture did not match this set best: the user is asked instead of shown a high price.
  const cards = patterned(decision, catalog), later = decision.plausible.filter((c) => !cards.includes(c) && !NO_REVERSE_HOLOS.test(c.cardId));
  const plausible = [...cards, ...later], preferred = plausible.find((c) => c.id === decision.preferred?.id) ?? later[0] ?? cards.find((c) => c.language === decision.preferred?.language) ?? cards[0];
  return { ...seen(cards), plausible, preferred, unresolved: decision.unresolved.filter((u) => u !== 'printing' || later.length > 0) };
}

/** The versions of a matched picture whose reverse holo has the foil pattern, less similar reprints included. */
function patterned(decision: MatchResult, catalog: Catalog): CatalogCard[] {
  const own = decision.plausible.filter((c) => c.reverse === 'foil-pattern');
  return own.length || decision.reading?.number ? own : catalog.reprints(decision.top.identity).filter((c) => c.reverse === 'foil-pattern');
}

/** Which marks to look for on a matched card, in this order; empty when none of its versions has one. */
export function cardMarks(decision: MatchDecision, catalog: Catalog): CardMark[] {
  if (decision.kind !== 'matched') return [];
  const card = decision.preferred ?? catalog.get(decision.top.identity);
  const reverse = patterned(decision, catalog).length ? 'foil-pattern' : card?.reverse, stamp = card?.stamp ?? decision.plausible.find((c) => c.stamp)?.stamp;
  const versions = samePicture(decision, catalog), numbers = new Map(versions.flatMap((c) => (c.number ? [[c.number, { text: c.number, left: !!c.numberLeft }]] : [])));
  // Only a picture that exists more than once needs its number.
  const reprinted = numbers.size > 0 && new Set(versions.map((c) => c.cardId)).size > 1;
  return [...(reprinted ? [{ numbers: [...numbers.values()] }] : []), ...(reverse ? [reverse] : []), ...(stamp ? [stamp] : [])];
}

/** Reads the marks one after the other; a reverse holo ends it, because no 1st Edition card is one. */
export async function readMarks(marks: readonly CardMark[], read: (mark: CardMark) => Promise<PrintingReading | null>): Promise<PrintingReading | null> {
  let known = null as PrintingReading | null;
  for (const mark of marks) {
    const one = await read(mark).catch(() => null);
    if (one) known = { code: null, language: null, number: one.number ?? known?.number ?? null, edition: one.edition ?? known?.edition ?? null, reverse: one.reverse ?? known?.reverse ?? null };
    if (known?.reverse) break;
  }
  return known;
}

/** What a reading says about the physical card whatever its printing: it stays when another version is chosen. */
export function lastingReading(reading: PrintingReading | undefined): PrintingReading | undefined {
  return reading && (reading.edition || typeof reading.reverse === 'boolean') ? { ...reading, code: null, line: undefined, editionLine: undefined, number: undefined } : undefined;
}

/**
 * Hits to read a saved card's close-up against: its known artwork, else the closest ones. A printing
 * the user chose is the only code looked for. Empty when a close-up cannot settle anything.
 */
export function closeUpTarget(saved: { identity: string | null; checkedByUser: boolean }, hits: readonly Hit[], catalog: Catalog): { hits: Hit[]; codes: string[] } {
  const card = saved.identity ? catalog.get(saved.identity) : undefined;
  const artwork = card && catalog.family(card.id).find(isArtwork);
  if (card && !artwork) return { hits: [], codes: [] };
  const own = artwork ? [{ identity: artwork.id, score: 1, row: 0 }] : [...hits];
  return { hits: own, codes: card && saved.checkedByUser && !isArtwork(card) ? [card.cardId] : printingCodes(own, catalog) };
}

/** The card shown for a match: the preferred interpretation, else the visual top hit. */
export function displayCard(match: MatchResult, catalog: Catalog): CatalogCard | undefined {
  return match.preferred ?? catalog.get(match.top.identity);
}

/**
 * A result the user picked. Picking the artwork confirms the card; the language counts as
 * confirmed only when the user picked a language version explicitly, otherwise the other
 * language versions stay plausible. Machine evidence stays separate (`top` keeps the
 * retrieval hit for that entry when there was one).
 */
export function userChoiceMatch(catalog: Catalog, identity: string, hits: readonly Hit[], preferredLanguage: string,
  languageConfirmed: boolean, thresholds: MatchThresholds = DEFAULT_THRESHOLDS): MatchResult {
  const card = catalog.get(identity);
  if (!card) throw new Error(`Unknown catalog entry ${identity}`);
  if (isBack(card)) throw new Error(`${identity} is a card back, not a card`);
  const versions = catalog.family(identity);
  const family = new Set(versions.map((c) => c.id));
  const languageOpen = !languageConfirmed && new Set(versions.map((c) => c.language)).size > 1;
  // A printing has no gallery row of its own: its artwork's hit is the retrieval evidence.
  const top = hits.find((h) => h.identity === identity) ?? hits.find((h) => family.has(h.identity)) ?? { identity, row: -1, score: NaN };
  const competitor = hits.find((h) => !family.has(h.identity)) ?? null;
  if (isArtwork(card)) {
    const printings = versionsOf(versions);
    return {
      kind: 'matched', top, competitor, margin: competitor && Number.isFinite(top.score) ? top.score - competitor.score : NaN,
      plausible: printings, observedLanguage: null, languageEvidence: 'not-read', preferredLanguage,
      preferred: card, languageFallback: false, languageAssumed: false,
      unresolved: printings.length > 1 ? ['printing'] : [], thresholds,
    };
  }
  return {
    kind: 'matched', top, competitor, margin: competitor && Number.isFinite(top.score) ? top.score - competitor.score : NaN,
    plausible: languageOpen ? versions : [card],
    observedLanguage: languageOpen ? null : card.language, languageEvidence: languageOpen ? 'not-read' : 'user', preferredLanguage,
    preferred: card, languageFallback: false, languageAssumed: languageOpen,
    unresolved: [...(languageOpen ? ['language'] : []), ...(card.finish === 'unknown' ? ['finish'] : [])], thresholds,
  };
}

export interface Candidate {
  family: string;
  /** Representative entry shown for the artwork: preferred language when available. */
  card: CatalogCard;
  /** Every catalog entry with this artwork (language versions). */
  versions: CatalogCard[];
  score: number;
}

/** Distinct artwork candidates from a hit list, best first. */
export function candidates(hits: readonly Hit[], catalog: Catalog, preferredLanguage: string, limit = 6, preferGame: string | null = null): Candidate[] {
  const out: Candidate[] = [];
  const seen = new Set<string>();
  for (const h of hits) {
    const card = catalog.get(h.identity);
    if (!card || isBack(card) || seen.has(card.family)) continue;
    seen.add(card.family);
    const versions = catalog.family(h.identity);
    out.push({ family: card.family, card: isArtwork(card) ? card : versions.find((v) => v.language === preferredLanguage) ?? card, versions, score: h.score });
  }
  // Display order only: cards of the expected game first (score order within each group). This
  // never changes the match decision; other games stay available further along.
  if (preferGame) out.sort((a, b) => Number(b.card.game === preferGame) - Number(a.card.game === preferGame));
  return out.slice(0, limit);
}

/** The game most cards resolved to (for candidate display order); null without a clear majority. */
export function dominantGame(games: readonly (string | null | undefined)[]): string | null {
  const counts = new Map<string, number>();
  for (const g of games) if (g) counts.set(g, (counts.get(g) ?? 0) + 1);
  const ranked = [...counts].sort((a, b) => b[1] - a[1]);
  if (!ranked.length || (ranked[1] && ranked[1][1] * 2 > ranked[0][1])) return null;
  return ranked[0][0];
}
