// Page session: one immutable capture, a variable-length list of physical card instances,
// a single bounded recognizer and explicit per-card states (docs/SCANNER_UX.md).
import { Catalog } from '../recognition/catalog';
import type { Hit } from '../recognition/gallery';
import { applyPrinting, cardMarks, decideMatch, lastingReading, printingCodes, readMarks, type CardMark, userChoiceMatch, type BackThresholds, type MatchDecision, type MatchResult, type MatchThresholds } from '../recognition/policy';
import type { PrintingReading } from '../recognition/printing';
import { summarizeValue, type Quote, type ValueSettings, type ValueSummary } from '../recognition/value';
import { applyAnswers, checklist, KEEP_OPEN, checklistIds, type Answers, type Checklist, type FactKey } from '../recognition/checklist';
import type { PriceService } from '../prices/service';
import type { Quality, RecognitionStep } from '../inference/protocol';
import type { Quad } from '../vision/image';
import { portraitQuad, readingOrder, type OrientedBox } from '../vision/quad';

/**
 * 'back': the crop shows a card back. Terminal like 'confirmed', but not a card: never priced,
 * reviewed, counted as ready/attention or saved to the collection.
 */
export type CardState = 'queued' | 'recognizing' | 'verifying' | 'confirmed' | 'needs-attention' | 'skipped' | 'back';
/** 'read': set code, collector number, edition or foil are read on the matched card. */
export type Step = 'rectify' | 'embed' | 'search' | 'verify' | 'read';
export type AttentionReason = 'glare' | 'move-closer' | 'not-found' | 'match-unclear' | 'timeout' | 'error';
export type ValueState = 'idle' | 'loading' | 'ready' | 'failed';

export interface CardInstance {
  id: string;
  /** Physical-instance number in reading order, stable within the capture. */
  number: number;
  box: OrientedBox;
  /** Card outline: predicted corners, or the rotated box; capture source pixels, TL, TR, BR, BL. */
  quad: Quad;
  state: CardState;
  /** The running step; null while nothing runs for this card (also 'verifying' while it waits to be read). */
  step: Step | null;
  revision: number;
  queuedAt: number;
  startedAt: number | null;
  /** The closest catalog cards are known; the card may still have to be read. */
  matchedAt: number | null;
  settledAt: number | null;
  crop: ImageBitmap | null;
  /** The scanner's own result, or the card the user picked. */
  found: MatchDecision | null;
  /** What the user answered about the version; `decision` is `found` narrowed by it. */
  answers: Answers;
  /** Prices of every version in question; null until they are loaded. */
  quotes: ReadonlyMap<string, Quote | null> | null;
  decision: MatchDecision | null;
  quality: Quality | null;
  reason: AttentionReason | null;
  value: ValueSummary | null;
  valueState: ValueState;
  ms: { rectify: number; embed: number; search: number } | null;
  /** Full retrieval shortlist, kept for the compare view. */
  hits: Hit[] | null;
  /** Set when the user confirmed or corrected the result; machine evidence stays in `hits`. */
  userChoice: { identity: string | null; at: number } | null;
}

export type PageStatus = 'empty' | 'detecting' | 'processing' | 'settled' | 'failed';

export interface PageState {
  /** Persistent collection session that owned this capture when pixels were acquired. */
  scanSessionId?: string;
  generation: number;
  pageNumber: number;
  captureId: number | null;
  /** Candidate revision of this page; a repeat capture replaces the previous candidate. */
  revision: number;
  captureSize: { width: number; height: number } | null;
  capturedAt: number | null;
  status: PageStatus;
  instances: CardInstance[];
  /** Detections beyond the explicit resource limit; surfaced, never silently dropped. */
  overLimit: number;
  detectMs: number | null;
  error: string | null;
  savedRevision: number | null;
}

export interface RecognitionJob {
  captureId: number;
  instanceId: string;
  revision: number;
  quad: Quad;
  /** Search only these games' gallery rows (null: all). */
  games: string[] | null;
}

export interface RecognitionOutput {
  hits: Hit[];
  quality: Quality;
  ms: { rectify: number; embed: number; search: number };
}

/** Inference backend (worker client in the app, fakes in tests). */
export interface Recognizer {
  /** `quads` (same order as boxes) are the predicted card corners. */
  detect(captureId: number, bitmap: ImageBitmap): Promise<{ width: number; height: number; boxes: OrientedBox[]; quads: Quad[]; ms: number }>;
  recognize(job: RecognitionJob, onStep: (step: RecognitionStep, crop?: ImageBitmap) => void): Promise<RecognitionOutput>;
  /** Set code and edition among `codes`; null when the bundle has no reader. */
  readPrinting?(source: { captureId: number; quad: Quad }, codes: string[]): Promise<PrintingReading | null>;
  readMark?(source: { captureId: number; quad: Quad }, mark: CardMark): Promise<PrintingReading | null>;
  release(captureId: number): void;
}

export interface SessionOptions {
  catalog: Catalog;
  prices: PriceService;
  preferredLanguage: () => string;
  /** Games the user expects (search scope); null: all games in the bundle. */
  games?: () => string[] | null;
  thresholds?: MatchThresholds;
  backThresholds?: BackThresholds;
  valueSettings?: ValueSettings;
  /** Per-card budget before an explicit timeout state. */
  cardTimeoutMs?: number;
  /** Budget for reading one card; without a reading its version stays open. */
  readTimeoutMs?: number;
  /** How long a page whose cards are done waits for their prices, which decide what the user has to check. */
  priceWaitMs?: number;
  /** Explicit resource limit on instances per capture. */
  maxInstances?: number;
  now?: () => number;
}

const GLARE_LIMIT = 0.08; // uncalibrated heuristic
const MIN_SHORT_SIDE = 80; // capture pixels, uncalibrated

/** Why an unmatched card needs the user (null when matched). Shared with batch recognition. */
export function attentionReason(decision: MatchDecision, quality: Quality | null): AttentionReason | null {
  if (decision.kind === 'matched' || decision.kind === 'back') return null;
  return quality && quality.glare > GLARE_LIMIT ? 'glare'
    : quality && quality.shortSide < MIN_SHORT_SIDE ? 'move-closer'
      : decision.kind === 'match-unclear' ? 'match-unclear' : 'not-found';
}

class Stale extends Error {}

/** A matched card that still has to be read before its result is final. */
interface ReadJob { id: string; revision: number; read: () => Promise<PrintingReading | null> }

export class PageSession {
  page: PageState;
  private captureCounter = 0;
  private queue: string[] = [];
  private toRead: ReadJob[] = [];
  /** A reading of this capture took too long: the rest of the page is not held up by it. */
  private readerLate = false;
  private running = false;
  private listeners = new Set<() => void>();
  private readonly now: () => number;

  constructor(private readonly recognizer: Recognizer, private readonly options: SessionOptions) {
    this.now = options.now ?? (() => performance.now());
    this.page = this.emptyPage(1, 1);
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit() {
    for (const fn of this.listeners) fn();
  }

  private emptyPage(generation: number, pageNumber: number): PageState {
    return { generation, pageNumber, captureId: null, revision: 0, captureSize: null, capturedAt: null, status: 'empty',
      instances: [], overLimit: 0, detectMs: null, error: null, savedRevision: null };
  }

  get busy(): boolean {
    return this.page.status === 'detecting' || this.page.status === 'processing';
  }

  instance(id: string): CardInstance | undefined {
    return this.page.instances.find((i) => i.id === id);
  }

  /** Start a batch on one immutable capture. Replaces this page's candidate result revision. */
  async capture(bitmap: ImageBitmap): Promise<void> {
    if (this.busy) {
      bitmap.close();
      throw new Error('A batch is already active');
    }
    const generation = this.page.generation;
    const captureId = ++this.captureCounter;
    if (this.page.captureId !== null) this.recognizer.release(this.page.captureId);
    for (const i of this.page.instances) i.crop?.close();
    this.queue = [];
    this.toRead = [];
    this.readerLate = false;
    this.page = { ...this.page, captureId, revision: this.page.revision + 1, captureSize: { width: bitmap.width, height: bitmap.height },
      capturedAt: this.now(), status: 'detecting', instances: [], overLimit: 0, detectMs: null, error: null };
    this.emit();
    let detected;
    try {
      detected = await this.recognizer.detect(captureId, bitmap);
    } catch (err) {
      if (this.page.generation !== generation || this.page.captureId !== captureId) return;
      this.page = { ...this.page, status: 'failed', error: (err as Error).message };
      this.emit();
      return;
    }
    if (this.page.generation !== generation || this.page.captureId !== captureId) return;
    const limit = this.options.maxInstances ?? 48;
    const ordered = readingOrder(detected.boxes.map((box, i) => ({ box, corners: detected.quads[i] })));
    const t = this.now();
    const instances = ordered.slice(0, limit).map(({ box, corners }, i): CardInstance => ({
      id: `${captureId}:${i + 1}`, number: i + 1, box, quad: portraitQuad(corners),
      state: 'queued', step: null, revision: 0, queuedAt: t, startedAt: null, matchedAt: null, settledAt: null, crop: null,
      found: null, answers: {}, quotes: null, decision: null, quality: null, reason: null, value: null, valueState: 'idle', ms: null, hits: null, userChoice: null,
    }));
    this.page = { ...this.page, instances, overLimit: Math.max(0, ordered.length - limit), detectMs: detected.ms,
      status: instances.length ? 'processing' : 'settled' };
    this.queue = instances.map((i) => i.id);
    this.emit();
    await this.drain();
  }

  private update(id: string, patch: Partial<CardInstance>) {
    this.page = { ...this.page, instances: this.page.instances.map((i) => (i.id === id ? { ...i, ...patch } : i)) };
  }

  private settleIfDone(withPrices = true) {
    if (this.page.status !== 'processing') return;
    if (this.page.instances.every((i) => (i.state === 'confirmed' || i.state === 'needs-attention' || i.state === 'skipped' || i.state === 'back')
      && !(withPrices && i.valueState === 'loading'))) {
      this.page = { ...this.page, status: 'settled' };
    }
  }

  /**
   * One recognizer, sequential and fair: retries rejoin the back of the queue. Every card is matched
   * before the first one is read, because reading takes longer.
   */
  private async drain(): Promise<void> {
    if (this.running) return;
    this.running = true;
    try {
      while (this.queue.length || this.toRead.length) {
        if (!this.queue.length) { await this.readOne(this.toRead.shift()!); continue; }
        const id = this.queue.shift()!;
        const card = this.instance(id);
        if (!card || card.state !== 'queued' || this.page.captureId === null) continue;
        await this.recognizeOne(card, this.page.generation, this.page.captureId);
      }
    } finally {
      this.running = false;
    }
    this.settleIfDone();
    this.emit();
    if (this.page.status !== 'processing') return;
    const { captureId } = this.page;
    setTimeout(() => {
      if (this.page.captureId !== captureId || this.page.status !== 'processing') return;
      this.settleIfDone(false);
      this.emit();
    }, this.options.priceWaitMs ?? 3000);
  }

  private async recognizeOne(card: CardInstance, generation: number, captureId: number) {
    const revision = card.revision;
    const current = () => {
      const c = this.instance(card.id);
      if (this.page.generation !== generation || this.page.captureId !== captureId || !c || c.revision !== revision) throw new Stale();
      return c;
    };
    this.update(card.id, { state: 'recognizing', step: 'rectify', startedAt: this.now(), matchedAt: null, settledAt: null, reason: null, found: null, answers: {}, quotes: null, decision: null });
    this.emit();
    const timeoutMs = this.options.cardTimeoutMs ?? 10000;
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const work = this.recognizer.recognize({ captureId, instanceId: card.id, revision, quad: card.quad, games: this.options.games?.() ?? null }, (step, crop) => {
        try {
          current();
        } catch {
          crop?.close();
          return;
        }
        if (step === 'rectified') this.update(card.id, { step: 'embed', crop: crop ?? null });
        if (step === 'embedded') this.update(card.id, { step: 'search' });
        if (step === 'searched') this.update(card.id, { state: 'verifying', step: 'verify' });
        this.emit();
      });
      const timeout = new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error('timeout')), timeoutMs); });
      const out = await Promise.race([work, timeout]);
      current();
      const decision = decideMatch(out.hits, this.options.catalog, { preferredLanguage: this.options.preferredLanguage(), languageFromSetting: true,
        thresholds: this.options.thresholds, backThresholds: this.options.backThresholds });
      this.update(card.id, { decision, quality: out.quality, hits: out.hits, ms: out.ms, matchedAt: this.now() });
      const read = this.readerFor(card.id, captureId);
      if (read) {
        this.update(card.id, { state: 'verifying', step: null });
        this.toRead.push({ id: card.id, revision, read });
        this.emit();
      } else this.finish(card.id, decision);
    } catch (err) {
      if (err instanceof Stale) return;
      const timedOut = (err as Error).message === 'timeout';
      // Bump the revision so a late result for this attempt is ignored.
      this.update(card.id, { state: 'needs-attention', step: null, reason: timedOut ? 'timeout' : 'error', settledAt: this.now(), revision: revision + 1 });
      this.emit();
    } finally {
      clearTimeout(timer);
    }
  }

  /** The card's result is final: the page never changes it by itself afterwards. */
  private finish(id: string, decision: MatchDecision) {
    const card = this.instance(id)!;
    const matched = decision.kind === 'matched';
    this.update(id, { state: matched ? 'confirmed' : decision.kind === 'back' ? 'back' : 'needs-attention', step: null, found: decision, answers: {}, decision,
      reason: attentionReason(decision, card.quality), settledAt: this.now(), valueState: matched ? 'loading' : 'idle' });
    this.emit();
    if (matched) void this.price(id, card.revision, this.page.generation);
  }

  /** Reads what tells the versions of a matched card apart; null when it has nothing to read. */
  private readerFor(id: string, captureId: number): (() => Promise<PrintingReading | null>) | null {
    const { decision, hits, quality, quad } = this.instance(id)!;
    if (!decision || !hits || decision.kind === 'back') return null;
    const { recognizer } = this, { catalog } = this.options, source = { captureId, quad };
    const codes = recognizer.readPrinting ? printingCodes(hits, catalog) : [];
    if (codes.length) return () => recognizer.readPrinting!(source, codes);
    const marks = quality?.cut || !recognizer.readMark ? [] : cardMarks(decision, catalog);
    return marks.length ? () => readMarks(marks, (mark) => recognizer.readMark!(source, mark)) : null;
  }

  private async readOne({ id, revision, read }: ReadJob) {
    const { generation, captureId } = this.page;
    const card = this.instance(id);
    if (!card?.decision || card.state !== 'verifying' || card.revision !== revision) return;
    let reading: PrintingReading | null = null;
    if (!this.readerLate) {
      this.update(id, { step: 'read' });
      this.emit();
      let timer: ReturnType<typeof setTimeout> | undefined;
      const late = new Promise<'late'>((resolve) => { timer = setTimeout(() => resolve('late'), this.options.readTimeoutMs ?? 20000); });
      // A reader that does not load leaves the version open.
      const result = await Promise.race([read().catch(() => null), late]);
      clearTimeout(timer);
      if (this.page.generation !== generation || this.page.captureId !== captureId || this.instance(id)?.revision !== revision) return;
      if (result === 'late') this.readerLate = true;
      else reading = result;
    }
    this.finish(id, reading ? applyPrinting(card.decision, card.hits!, reading, this.options.catalog, this.options.preferredLanguage()) : card.decision);
  }

  /** Prices resolve independently of recognition and are tagged with instance revision. */
  private async price(id: string, revision: number, generation: number) {
    const found = this.instance(id)?.found;
    if (found?.kind !== 'matched') return;
    const current = () => {
      const c = this.instance(id);
      return c && c.revision === revision && this.page.generation === generation && c.found === found ? c : null;
    };
    try {
      const quotes = await this.options.prices.quotes(checklistIds(found, this.options.catalog));
      const c = current();
      if (!c) return;
      this.update(id, { quotes, ...this.answered(found, c.answers, quotes), valueState: 'ready' });
    } catch {
      if (!current()) return;
      this.update(id, { valueState: 'failed' });
    }
    if (!this.running) this.settleIfDone();
    this.emit();
  }

  private answered(found: MatchResult, answers: Answers, quotes: ReadonlyMap<string, Quote | null>): Pick<CardInstance, 'decision' | 'value'> {
    const decision = applyAnswers(found, answers, quotes, this.options.catalog);
    return { decision, value: summarizeValue(decision, quotes, this.options.valueSettings) };
  }

  /** Retry one card on the same crop. */
  retry(id: string): void {
    const card = this.instance(id);
    if (!card || (card.state !== 'needs-attention' && card.state !== 'skipped' && card.state !== 'back') || this.page.captureId === null) return;
    card.crop?.close();
    this.update(id, { state: 'queued', step: null, revision: card.revision + 1, queuedAt: this.now(), matchedAt: null, crop: null, reason: null, value: null, valueState: 'idle', userChoice: null, hits: null });
    this.queue.push(id);
    if (this.page.status === 'settled') this.page = { ...this.page, status: 'processing' };
    this.emit();
    void this.drain();
  }

  skip(id: string): void {
    const card = this.instance(id);
    if (!card || card.state === 'confirmed' || card.state === 'back' || card.state === 'recognizing' || card.state === 'verifying') return;
    this.update(id, { state: 'skipped', step: null, revision: card.revision + 1, settledAt: this.now() });
    this.queue = this.queue.filter((q) => q !== id);
    this.settleIfDone();
    this.emit();
  }

  /** The user picks the correct catalog entry (also resolves needs-attention cards). */
  choose(id: string, identity: string, languageConfirmed = false): void {
    const card = this.instance(id);
    if (!card || card.state === 'queued' || card.state === 'recognizing' || card.state === 'verifying') return;
    const chosen = userChoiceMatch(this.options.catalog, identity, card.hits ?? [], this.options.preferredLanguage(), languageConfirmed, this.options.thresholds);
    const reading = card.decision?.kind === 'matched' ? lastingReading(card.decision.reading) : undefined;
    const decision = reading ? { ...chosen, reading } : chosen;
    this.update(id, { state: 'confirmed', reason: null, found: decision, answers: {}, quotes: null, decision, userChoice: { identity, at: this.now() }, valueState: 'loading', value: null });
    this.emit();
    void this.price(id, card.revision, this.page.generation);
  }

  /** The user answers one question about the version, or says that it stays open (KEEP_OPEN). */
  answer(id: string, key: FactKey, value: string): void {
    const card = this.instance(id);
    if (!card || card.state !== 'confirmed' || card.found?.kind !== 'matched') return;
    const { found, quotes } = card, answers = { ...card.answers, [key]: value };
    const next = quotes ? this.answered(found, answers, quotes) : { decision: applyAnswers(found, answers, null, this.options.catalog), value: null };
    const identity = (next.decision as MatchResult).preferred?.id ?? found.top.identity;
    this.update(id, { answers, ...next, userChoice: value === KEEP_OPEN && !card.userChoice ? null : { identity, at: this.now() } });
    this.emit();
  }

  /** The user says none of the candidates is right: not a recognized card, never counted as one. */
  chooseNone(id: string): void {
    const card = this.instance(id);
    if (!card || card.state === 'queued' || card.state === 'recognizing' || card.state === 'verifying') return;
    this.update(id, { state: 'skipped', reason: 'not-found', decision: card.decision, userChoice: { identity: null, at: this.now() }, value: null, valueState: 'idle' });
    this.settleIfDone();
    this.emit();
  }

  /** Re-evaluate preferred-language interpretation without re-running recognition. */
  refreshPreference(): void {
    for (const card of this.page.instances) {
      if (card.decision?.kind !== 'matched' || card.userChoice) continue;
      const decision = decideMatch([card.decision.top, ...(card.decision.competitor ? [card.decision.competitor] : [])], this.options.catalog,
        { preferredLanguage: this.options.preferredLanguage(), languageFromSetting: true, thresholds: card.decision.thresholds });
      if (decision.kind !== 'matched') continue;
      this.update(card.id, { found: decision, answers: {}, quotes: null, decision, valueState: 'loading' });
      void this.price(card.id, card.revision, this.page.generation);
    }
    this.emit();
  }

  /** Price every matched card again (e.g. after switching the price market). */
  reprice(): void {
    for (const card of this.page.instances) {
      if (card.decision?.kind !== 'matched' || card.state !== 'confirmed') continue;
      this.update(card.id, { valueState: 'loading' });
      void this.price(card.id, card.revision, this.page.generation);
    }
    this.emit();
  }

  /** Explicit page boundary: invalidate all work of the previous generation. */
  nextPage(pageNumber = this.page.pageNumber + 1): void {
    this.reset(pageNumber);
  }

  /** Cancel the active batch (stop, hide, background). Confirmed results of a settled page stay reviewable. */
  cancel(): void {
    if (!this.busy) return;
    this.reset(this.page.pageNumber);
  }

  private reset(pageNumber: number) {
    if (this.page.captureId !== null) this.recognizer.release(this.page.captureId);
    for (const i of this.page.instances) i.crop?.close();
    this.queue = [];
    this.toRead = [];
    this.page = this.emptyPage(this.page.generation + 1, pageNumber);
    this.emit();
  }

  /** Idempotent save of this page revision: saving again does not add copies. */
  markSaved(): void {
    this.page = { ...this.page, savedRevision: this.page.revision };
    this.emit();
  }
}

export function pageCounts(page: PageState) {
  const count = (s: CardState) => page.instances.filter((i) => i.state === s).length;
  return {
    found: page.instances.length,
    ready: count('confirmed'),
    checking: count('queued') + count('recognizing') + count('verifying'),
    attention: count('needs-attention'),
    skipped: count('skipped'),
    /** Card backs: physical cards shown face down, not counted as cards to review or value. */
    backs: count('back'),
  };
}

const lists = new WeakMap<CardInstance, Checklist>();

/** What is known about a matched card and what the user still has to decide; null while it has no match. */
export function cardChecklist(card: CardInstance, catalog: Catalog): Checklist | null {
  if (card.state !== 'confirmed' || card.found?.kind !== 'matched') return null;
  let list = lists.get(card);
  if (!list) lists.set(card, list = checklist(card.found, card.answers, card.quotes, catalog));
  return list;
}

/**
 * 'working': not finished. 'ask': the user decides something. 'kept': the user left it open.
 * 'done': nothing to do. 'back': a card back.
 */
export type ReviewStatus = 'working' | 'ask' | 'kept' | 'done' | 'back';

export function reviewStatus(card: CardInstance, catalog: Catalog): ReviewStatus {
  if (card.state === 'needs-attention') return 'ask';
  if (card.state === 'skipped') return 'kept';
  if (card.state === 'back') return 'back';
  const list = cardChecklist(card, catalog);
  return !list ? 'working' : list.ask.length ? 'ask' : list.kept.length ? 'kept' : 'done';
}
