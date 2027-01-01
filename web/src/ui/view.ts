// DOM rendering for the Darkroom scanner. Consumes immutable state snapshots; holds no
// recognition logic. Semantic states drive classes; text never relies on color alone.
import type { PrintingReading } from '../recognition/printing';
import type { MockVideo } from '../camera/source';
import type { CyclePhase } from '../capture/cycle';
import type { StabilityState } from '../capture/stability';
import type { RuntimeStatus } from '../inference/client';
import type { BundleManifest } from '../inference/protocol';
import { Catalog, gameName, isArtwork, languageName, versionsOf, type CatalogCard } from '../recognition/catalog';
import type { Hit } from '../recognition/gallery';
import { candidates, displayCard, dominantGame, type Candidate, type MatchResult } from '../recognition/policy';
import type { Holding, PriceSeries, ValueSeries } from '../prices/history';
import { doubtText, finishName, finishRead, formatMoney, formatQuote, type VersionPrice } from '../recognition/value';
import { KEEP_OPEN, type Checklist, type Fact, type FactKey, type Spot } from '../recognition/checklist';
import { priceHistoryBlock, trendText, valueHistoryBlock } from './price-chart';
import { cardChecklist, reviewStatus, type AttentionReason, type CardInstance, type PageState, type ReviewStatus, type Step } from '../session/page';
import type { Quad } from '../vision/image';
import { bracketPath, centroid, mapQuad, PREVIEW_ZOOM, quadMatrix3d, rectQuad, zoomedFit, type ContainFit } from './geometry';
import type { Geometry, Presenter } from './presenter';
import type { Settings } from './settings';
import { cardNumber, holdings, isSingle, needsUserFirst, potentialAmount, pricedId, savedFinish, savedNeedsUser, savedValue, scanAmountIn, totals, type SavedCard, type SavedPage, type ScanSession, type Totals } from '../collection/store';
import type { BatchStatus } from '../batch/session';
import { confirmDialog, promptDialog } from './dialog';
import { surroundings, ZoomView, type ZoomMark } from './zoom';
import { isIOS, type InstallHint } from './install';

export interface AppSnapshot {
  scanSession: ScanSession | null;
  scanSessions: ScanSession[];
  captureNumber: number;
  sessionChanging: boolean;
  cameraOpening: boolean;
  cameraReady: boolean;
  batchFrame: { width: number; height: number; number: number } | null;
  page: PageState;
  runtime: RuntimeStatus;
  cyclePhase: CyclePhase;
  countdownMs: number | null;
  stability: StabilityState;
  settings: Settings;
  /** `light`: whether the camera light is on; null when this camera has none the browser can switch. */
  camera: { label: string; mock: boolean; light: boolean | null } | null;
  hiddenStop: boolean;
  /** Card open in the viewer (also highlighted in the photo and strip). */
  selected: string | null;
  /** The cards that needed the user when the check started, in page order; null outside of it. */
  check: readonly string[] | null;
  /** The open card's picture fills the screen. */
  zoomed: boolean;
  /** Candidate artwork family shown side by side in compare mode. */
  compare: string | null;
  /** Large display crop for the open card, when loaded. */
  bigCrop: ImageBitmap | null;
  /** The open card in the full detail of the capture, when loaded. */
  detail: ImageBitmap | null;
  expanded: boolean;
  overlay: 'none' | 'review' | 'settings' | 'collection' | 'start' | 'batch';
  /** Batch workflow status (null in single-page mode). */
  batch: BatchStatus | null;
  /** Short capture feedback over the live preview (batch mode), e.g. "Page 3 saved · 9 cards". */
  toast: string | null;
  /** Batch auto mode: waiting for the next page before scanning automatically. */
  awaitingChange: boolean;
  /** Batch auto mode: automatic scanning was started with Start (it never starts by itself). */
  batchRunning: boolean;
  /** Batch auto mode: stopped with Pause scanning; Continue scanning resumes. */
  batchPaused: boolean;
  /** Batch auto mode: the page-turn window after a capture, while it runs. */
  turn: { leftMs: number; totalMs: number } | null;
  /** Batch: cards found in the frozen capture (capture pixels), outlined while it is saved. */
  batchQuads: Quad[] | null;
  /** Batch: confirmation shown on the frozen capture after it was saved (instead of "Starting camera"). */
  batchSaved: { title: string; sub: string; repeat?: boolean } | null;
  /** Catalog search inside the card viewer. */
  viewerSearch: { query: string; results: CatalogCard[] };
  /** Saved pages for the Collection tab, and the one opened there. */
  collection: CollectionState;
  sweepAt: number;
  videos: MockVideo[];
  error: string | null;
  manifest: BundleManifest;
  priceDescription: string;
  /** Home's offer to install the app (null: installed, dismissed, or the browser cannot). */
  install: InstallHint;
  /** Opened as an installed app: bottom tabs replace the Home link. */
  standalone: boolean;
  now: number;
}

export interface CollectionState {
  pages: SavedPage[];
  open: string | null;
  /** Binders (grouped by binder and page) or every card sorted by value. */
  view: 'binders' | 'cards';
  /** All-cards view: every card, or only those that still need a check. */
  filter: 'all' | 'check' | 'potential';
  usdToEur: number | null;
  /** A saved card opened for checking again. */
  card: {
    pageKey: string;
    number: number;
    status: 'loading' | 'checking' | 'ready' | 'no-crop' | 'failed';
    hits: Hit[] | null;
    image: ImageBitmap | null;
    query: string;
    results: CatalogCard[];
    /** Candidate tapped for a closer look before using it. */
    pick: string | null;
    /** Reading a close-up photo of this card, and what came of it. */
    closeUp?: 'reading' | 'read' | 'unread';
  } | null;
  /** Bumped on every change so the screen redraws. */
  rev: number;
}

export interface Handlers {
  primary(): void;
  rescan(): void;
  /** Throw the capture away without saving it. */
  drop(): void;
  /** Batch auto scanning: a manual capture now (bypasses the dwell, not the checks). */
  captureNow(): void;
  settings(): void;
  light(on: boolean): void;
  theme(): void;
  /** Price series of one version, for its details. */
  priceHistory(id: string): Promise<PriceSeries | null>;
  /** What a page, a binder or the collection was worth over time. */
  valueHistory(cards: readonly Holding[]): Promise<ValueSeries | null>;
  select(id: string | null): void;
  zoom(on: boolean): void;
  compare(family: string | null): void;
  step(delta: number): void;
  choose(id: string, identity: string, languageConfirmed: boolean): void;
  /** One question about the version of a matched card; KEEP_OPEN leaves it open. */
  answer(id: string, key: FactKey, value: string): void;
  chooseNone(id: string): void;
  expand(on: boolean): void;
  retry(id: string): void;
  skip(id: string): void;
  closeOverlay(): void;
  review(): void;
  startCheck(): void;
  tab(name: 'home' | 'scan' | 'collection' | 'settings'): void;
  openSaved(key: string | null): void;
  deleteSaved(key: string): void;
  deleteSavedCard(key: string, number: number): void;
  /** Turn a saved page into single cards of the binder. */
  splitSaved(key: string): void;
  openSavedCard(key: string, number: number | null): void;
  savedPick(identity: string | null): void;
  savedSearch(query: string): void;
  /** null: not in the catalog. */
  savedChoose(identity: string | null, languageConfirmed: boolean): void;
  savedChooseFinish(finish: string): void;
  /** A closer photo of the open saved card, to read its set code and edition. */
  savedCloseUp(photo: File): void;
  nextPage(): void;
  save(): void;
  /** Batch mode: open the review of the batch, go back to scanning, or close the batch. */
  finishBatch(): void;
  scanMore(): void;
  doneBatch(): void;
  useCamera(): void;
  useVideo(v: MockVideo): void;
  resume(): void;
  newSession(name: string): void;
  resumeSession(id: string): void;
  renameSession(id: string, name: string): void;
  finishSession(): void;
  deleteSession(id: string): void;
  /** Save the whole collection as a file; merge an exported file into this browser. */
  exportCollection(): void;
  importCollection(file: File): void;
  keepDuplicate(): void;
  discardDuplicate(): void;
  changeSetting(patch: Partial<Settings>): void;
  collectionView(view: CollectionState['view'], filter?: CollectionState['filter']): void;
  viewerSearch(query: string): void;
  install(): void;
  dismissInstall(): void;
}

const SVG = 'http://www.w3.org/2000/svg';
const REASON: Record<AttentionReason, string> = {
  glare: 'Glare', 'move-closer': 'Move closer', 'not-found': 'Not found', 'match-unclear': 'Match unclear', timeout: 'Took too long', error: 'Error',
};
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Set innerHTML only when it changed; rewriting identical markup restarts CSS animations (flicker). */
function setHtml(node: Element, html: string) {
  if ((node as HTMLElement).dataset.html !== html) {
    node.innerHTML = html;
    (node as HTMLElement).dataset.html = html;
  }
}

function setText(node: Element, text: string) {
  if (node.textContent !== text) node.textContent = text;
}

function icon(path: string, size = 18): string {
  return `<svg width="${size}" height="${size}" viewBox="0 0 18 18" aria-hidden="true">${path}</svg>`;
}

/** Printing choice for an artwork with many printings (set code · rarity · set): a compact select. */
function printingPicker(printings: readonly CatalogCard[], chosen: string | null, pick: (id: string) => void): HTMLElement {
  const l = el('label', 'printing');
  l.append(el('span', 'k', printings.length === 1 ? 'Printing' : `Printing · ${printings.length} known`));
  const sel = el('select');
  const none = el('option', '', 'Not chosen');
  none.value = '';
  sel.append(none);
  for (const p of [...printings].sort((a, b) => a.cardId.localeCompare(b.cardId))) {
    const o = el('option', '', [p.cardId, p.finish, p.printing].filter((t) => t && t !== 'unknown').join(' · '));
    o.value = p.id;
    o.selected = p.id === chosen;
    sel.append(o);
  }
  sel.onchange = () => { if (sel.value) pick(sel.value); };
  l.append(sel);
  return l;
}

/** Finish and edition choice; the first one is what the price assumes until one is chosen. */
function finishPicker(finishes: readonly string[], chosen: string | undefined, pick: (finish: string) => void): HTMLElement {
  const wrap = el('div', 'finishes');
  wrap.append(el('div', 'k', chosen ? 'Version' : `Which version? ${finishName(finishes[0])} assumed`));
  const chips = el('div', 'chips');
  for (const f of finishes) {
    const b = el('button', chosen === f ? 'on' : '', finishName(f));
    b.setAttribute('aria-pressed', String(chosen === f));
    b.onclick = () => pick(f);
    chips.append(b);
  }
  wrap.append(chips);
  return wrap;
}

/** What makes a version different from the shown card, e.g. "1st Edition", "German" or "LOB-EN001 · Ultra Rare". */
function versionText(card: CatalogCard | undefined, finish: string | null, shown: CatalogCard | undefined): string {
  const other = !card || card.id === shown?.id ? [] : shown && !isArtwork(shown) && card.cardId === shown.cardId && card.language !== shown.language ? [languageName(card.language)]
    : [card.cardId, card.finish].filter((t) => t && t !== 'unknown');
  return [...other, ...(finish ? [finishName(finish)] : [])].join(' · ') || 'another version';
}

/** "Up to €80 if 1st Edition": what the card is worth if the best version not ruled out is the right one. */
function potentialText(p: VersionPrice, currency: string, catalog: Catalog, shownId: string | null | undefined): string {
  const text = versionText(catalog.get(p.id), p.finish, shownId ? catalog.get(shownId) : undefined);
  return `Up to ${formatMoney(p.amount, currency, p.converted)} if ${text}`;
}

/** "Only €3.00 if Reverse holo": the shown price assumes a finish, and another open one is worth far less. */
function dropText(p: VersionPrice, currency: string): string {
  return `Only ${formatMoney(p.amount, currency, p.converted)} if ${finishName(p.finish ?? '')}`;
}

/** What the scanner read on the card, e.g. "Read on the card: STON-DE014 · German · 1st Edition". */
function readingText(r: PrintingReading | undefined): string | null {
  const reverse = r?.reverse ? 'Reverse holo' : r?.reverse === false && r.reverseOf?.length ? 'not a reverse holo' : null;
  if (!r || !(r.code || r.number || r.edition || reverse)) return null;
  const edition = !r.code && r.edition === 'Unlimited' ? 'no 1st Edition mark' : r.edition && finishName(r.edition);
  return `Read on the card: ${[r.code, r.number, r.language && languageName(r.language), edition, reverse].filter(Boolean).join(' · ')}`;
}

/** What the shown price does not tell apart although it was read on the card; null when it fits. */
function priceBasisText(r: PrintingReading | undefined, finishes: readonly string[], price: { currency: string; converted: boolean } | null): string | null {
  if (!r || !price) return null;
  const notes = [];
  if (r.edition && r.edition !== 'Unlimited' && !finishRead(finishes, { edition: r.edition })) notes.push(`No separate ${finishName(r.edition)} price is known, so this is the general price.`);
  if (r.reverse && !finishes.some((f) => f.startsWith('Reverse'))) notes.push('No separate Reverse holo price is known, so this is the general price.');
  if (r.language && r.language !== 'en') notes.push(price.currency === 'EUR' && !price.converted ? 'Cardmarket has one price for all languages.' : 'US price of the English card.');
  return notes.join(' ') || null;
}

const GAME_ORDER = ['pokemon', 'onepiece', 'yugioh'];

/** Status marks: shape and colour both tell them apart. */
function mark(kind: 'ok' | 'assumed' | 'ask' | 'none', size = 22): string {
  const shape = {
    ok: '<circle cx="12" cy="12" r="11" fill="var(--ok)"/><path d="M6.8 12.4l3.5 3.5 7-7.6" fill="none" stroke="var(--bg)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>',
    assumed: '<path d="M12 1.8 22.2 12 12 22.2 1.8 12z" fill="none" stroke="var(--cue)" stroke-width="2.2" stroke-linejoin="round"/><path d="M8 12h8" stroke="var(--cue)" stroke-width="2.2" stroke-linecap="round"/>',
    ask: '<path d="M12 1.6l11 20H1z" fill="var(--att)"/><path d="M12 8.6v6" stroke="var(--bg)" stroke-width="2.5" stroke-linecap="round"/><circle cx="12" cy="18.2" r="1.5" fill="var(--bg)"/>',
    none: '<circle cx="12" cy="12" r="10" fill="none" stroke="var(--muted)" stroke-width="2"/><path d="M8 12h8" stroke="var(--muted)" stroke-width="2" stroke-linecap="round"/>',
  }[kind];
  return `<svg class="mark" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true">${shape}</svg>`;
}

const stroke = (path: string, size = 22) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true"><path d="${path}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

const ICONS = {
  x: stroke('M6 6l12 12M18 6 6 18'),
  plus: stroke('M12 5v14M5 12h14'),
  minus: stroke('M5 12h14'),
  magnifier: stroke('M10.5 17a6.5 6.5 0 1 0 0-13 6.5 6.5 0 0 0 0 13zM15.5 15.5l5 5M10.5 7.8v5.4M7.8 10.5h5.4', 19),
  gear: icon('<path d="M3 5h12M3 13h12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><circle cx="7" cy="5" r="1.9" fill="var(--bg)" stroke="currentColor" stroke-width="1.5"/><circle cx="11.5" cy="13" r="1.9" fill="var(--bg)" stroke="currentColor" stroke-width="1.5"/>'),
  sun: icon('<circle cx="9" cy="9" r="3.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M9 1.8v1.8M9 14.4v1.8M1.8 9h1.8M14.4 9h1.8M3.9 3.9l1.3 1.3M12.8 12.8l1.3 1.3M3.9 14.1l1.3-1.3M12.8 5.2l1.3-1.3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>'),
  moon: icon('<path d="M14.5 11.2A6 6 0 0 1 6.8 3.5a6 6 0 1 0 7.7 7.7z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>'),
  list: icon('<path d="M6 5h9M6 9h9M6 13h9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><circle cx="3" cy="5" r="1" fill="currentColor"/><circle cx="3" cy="9" r="1" fill="currentColor"/><circle cx="3" cy="13" r="1" fill="currentColor"/>'),
  home: icon('<path d="M2.8 8.3 9 3l6.2 5.3v6.4a1 1 0 0 1-1 1H11.2v-4.4H6.8v4.4H3.8a1 1 0 0 1-1-1z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>'),
  share: icon('<path d="M9 1.8v9.4M5.9 4.7 9 1.8l3.1 2.9" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/><path d="M6.3 7.3H4.6a1 1 0 0 0-1 1v6.9a1 1 0 0 0 1 1h8.8a1 1 0 0 0 1-1V8.3a1 1 0 0 0-1-1h-1.7" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>', 16),
  scan: icon('<path d="M2.5 6V3.5a1 1 0 0 1 1-1H6M12 2.5h2.5a1 1 0 0 1 1 1V6M15.5 12v2.5a1 1 0 0 1-1 1H12M6 15.5H3.5a1 1 0 0 1-1-1V12" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><rect x="6" y="5" width="6" height="8" rx="1" fill="none" stroke="currentColor" stroke-width="1.5"/>'),
  trend: icon('<path d="M2.5 13.5 7 8.5l3 2.8 5.5-6.8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>', 14),
  stack: icon('<rect x="3" y="5" width="9" height="11" rx="1.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M6 2.5h7.5a1 1 0 0 1 1 1V13" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>'),
  shutter: icon('<circle cx="9" cy="9" r="6.5" fill="none" stroke="currentColor" stroke-width="1.5"/><circle cx="9" cy="9" r="3.6" fill="currentColor"/>'),
  light: icon('<path d="M10 2 4.5 10H9l-1 6 5.5-8H9z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>'),
  trash: icon('<path d="M3 5h12M7 5V3h4v2M4.5 5l.7 10h7.6l.7-10M7.5 8v4.5M10.5 8v4.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'),
  rescan: icon('<path d="M3.5 9a5.5 5.5 0 1 0 1.7-4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M3.5 2.5v3h3" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'),
  expand: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 6V2h4M10 2h4v4M14 10v4h-4M6 14H2v-4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  shrink: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 2v4H2M14 6h-4V2M10 14v-4h4M2 10h4v4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  close: '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M2 2l10 10M12 2 2 12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>',
  back: '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M8 2 4 6l4 4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  cue: '<svg class="cue-i" width="12" height="12" viewBox="0 0 10 10" aria-hidden="true"><path d="M5 1 9 5 5 9 1 5z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>',
  att: '<svg class="att-i" width="13" height="12" viewBox="0 0 11 10" aria-hidden="true"><path d="M5.5 1 10 9H1z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/><path d="M5.5 4v2.2" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>',
};

function drawInto(canvas: HTMLCanvasElement, bitmap: ImageBitmap | null, w: number, h: number) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d')!;
  if (bitmap) ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
}

/**
 * Swipe left to reveal a Delete button (touch and mouse). A swipe never counts as a tap on the row.
 */
function swipeToDelete(content: HTMLElement, label: string, onDelete: () => void): HTMLElement {
  const wrap = el('div', 'swipe');
  const del = el('button', 'swipedel', 'Delete');
  del.setAttribute('aria-label', label);
  del.tabIndex = -1;
  del.onclick = (e) => { e.stopPropagation(); onDelete(); };
  wrap.append(del, content);
  const OPEN = -88;
  let startX = 0, startY = 0, base = 0, dx = 0, tracking = false, swiping = false, moved = false;
  const set = (x: number, animate: boolean) => {
    content.style.transition = animate ? 'transform 160ms ease-out' : 'none';
    content.style.transform = x ? `translateX(${x}px)` : '';
    wrap.classList.toggle('open', x !== 0);
    del.tabIndex = x ? 0 : -1;
  };
  content.addEventListener('pointerdown', (e) => {
    tracking = true; swiping = false; moved = false;
    startX = e.clientX; startY = e.clientY;
    base = wrap.classList.contains('open') ? OPEN : 0;
    dx = base;
  });
  content.addEventListener('pointermove', (e) => {
    if (!tracking) return;
    const mx = e.clientX - startX, my = e.clientY - startY;
    if (!swiping) {
      if (Math.abs(mx) < 8 || Math.abs(mx) < Math.abs(my)) { if (Math.abs(my) > 10) tracking = false; return; }
      swiping = true; moved = true;
      content.setPointerCapture(e.pointerId);
    }
    dx = Math.min(0, Math.max(OPEN * 1.4, base + mx));
    set(dx, false);
  });
  const end = () => {
    if (!tracking) return;
    tracking = false;
    if (swiping) set(dx < OPEN / 2 ? OPEN : 0, true);
  };
  content.addEventListener('pointerup', end);
  content.addEventListener('pointercancel', end);
  // A finished swipe or a tap on an open row only closes it.
  content.addEventListener('click', (e) => {
    if (moved || (wrap.classList.contains('open') && !swiping)) {
      e.stopImmediatePropagation(); e.preventDefault();
      if (!moved) set(0, true);
    }
    moved = false;
  }, { capture: true });
  return wrap;
}

function cropCanvas(bitmap: ImageBitmap | null, w: number, h: number, cls = ''): HTMLCanvasElement {
  const c = el('canvas', cls);
  drawInto(c, bitmap, w, h);
  return c;
}

/** A part of a picture as its own canvas, in the picture's full detail. */
function spotCanvas(image: ImageBitmap, spot: Spot, cls = ''): HTMLCanvasElement {
  const c = el('canvas', cls), { width, height } = image;
  c.width = Math.round(spot.width * width);
  c.height = Math.round(spot.height * height);
  c.getContext('2d')!.drawImage(image, spot.x * width, spot.y * height, c.width, c.height, 0, 0, c.width, c.height);
  return c;
}

/** Short status of a saved card (Collection and batch review). */
export function savedLabel(c: SavedCard): string {
  if (c.state === 'queued') return 'Waiting to check';
  if (c.state === 'needs-attention') return REASON[c.reason as AttentionReason] ?? 'Needs attention';
  if (c.state === 'confirmed' && c.checkVariant && !c.checkedByUser) return 'Check variant';
  if (c.state === 'skipped') return 'Not identified';
  if (c.state === 'not-in-catalog') return 'Not in the catalog';
  return c.name ?? 'Unresolved';
}

function stateLabel(card: CardInstance, catalog: Catalog): string {
  const status = reviewStatus(card, catalog);
  if (card.state === 'confirmed' && (status === 'ask' || status === 'kept')) return status === 'ask' ? 'Needs you' : 'Kept open';
  switch (card.state) {
    case 'queued': return 'Waiting to check';
    case 'recognizing': return 'Checking card';
    case 'verifying': return card.step === 'read' ? 'Reading the card' : 'Confirming match';
    case 'skipped': return 'Decided later';
    case 'back': return 'Card back · not counted';
    case 'needs-attention': return 'Needs attention · ' + REASON[card.reason ?? 'error'];
    case 'confirmed': return 'Ready';
  }
}

export class View {
  handlers!: Handlers;
  readonly video: HTMLVideoElement;
  hasFrameCallback = false;
  /** performance.now() of the last presented-frame callback. */
  lastFrameAt = 0;
  private readonly app: HTMLElement;
  private readonly title = el('h1', 'title');
  private readonly sub = el('div', 'sub');
  private readonly cam = el('div', 'cam');
  private readonly still = el('canvas', 'still');
  private readonly svg = document.createElementNS(SVG, 'svg');
  private readonly hits = el('div');
  private readonly chip = el('div', 'chip');
  private readonly fx = el('div');
  private readonly diag = el('div', 'diag');
  private readonly expandBtn = el('button', 'expand');
  private camLayout = '';
  private readonly homeBtn = el('button', 'homebtn');
  /** Installed app: bottom tab bar (CSS shows it only in standalone mode). */
  private readonly tabbar = el('nav', 'tabbar');
  private readonly tabEls = new Map<'home' | 'scan' | 'collection' | 'settings', HTMLButtonElement>();
  private overlayKey = '';
  private stillZoom = PREVIEW_ZOOM;
  private viewerOpen = false;
  private dark: boolean | null = null;
  private readonly loupe = el('div', 'loupe');
  private readonly strip = el('div', 'strip');
  private readonly rescanBtn = el('button', 'icon');
  private readonly settingsBtn = el('button', 'icon');
  private readonly themeBtn = el('button', 'icon');
  private readonly primaryBtn = el('button', 'primary');
  private readonly flights = el('div');
  private readonly layer = el('div');
  /** Everything of the scanner screen itself. */
  private readonly scanner: HTMLElement[];
  private readonly zoomLayer = el('div');
  private zoom: { key: string; view: ZoomView; image: ImageBitmap | null } | null = null;
  private readonly announce = el('div', 'sr');
  private readonly batchBar = el('div', 'batchbar');
  private readonly duplicateBar = el('div', 'duplicatebar');
  private readonly toast = el('div', 'toast');
  /** Batch: large instruction over the live preview ("Turn the page", "Hold steady") with its timer. */
  private readonly cue = el('div', 'cuebox');
  private stillBitmap: ImageBitmap | null = null;
  private fit: ContainFit | null = null;
  private lastSweep = 0;
  private loupeKey = '';
  private stripKey = '';
  private layerKey = '';
  private slotEls = new Map<string, HTMLButtonElement>();
  private flightEls = new Map<string, HTMLDivElement>();
  private lastAnnounce = '';
  private frameCallback = 0;
  private onFrame: ((n: number) => void) | null = null;

  constructor(root: HTMLElement) {
    this.app = root;
    root.textContent = '';
    const top = el('div', 'top');
    top.append(this.title, this.sub);
    this.sub.setAttribute('aria-live', 'off');
    this.video = el('video');
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.autoplay = true;
    this.svg.classList.add('overlay');
    this.svg.setAttribute('aria-hidden', 'true');
    this.diag.hidden = true;
    this.expandBtn.innerHTML = ICONS.expand;
    this.expandBtn.onclick = () => this.handlers.expand(!this.cam.classList.contains('expanded'));
    // The processing panel floats over the photo so it never takes layout space.
    this.cam.append(this.video, this.still, this.svg, this.hits, this.chip, this.fx, this.diag, this.expandBtn, this.loupe, this.toast, this.cue);
    this.cue.setAttribute('aria-hidden', 'true'); // the title above announces the same
    this.toast.setAttribute('role', 'status');
    this.loupe.setAttribute('aria-hidden', 'true');
    const bot = el('div', 'bot');
    const actions = el('div', 'actions');
    this.settingsBtn.innerHTML = ICONS.gear;
    this.settingsBtn.setAttribute('aria-label', 'Settings');
    this.rescanBtn.innerHTML = ICONS.rescan;
    this.rescanBtn.setAttribute('aria-label', 'Scan again');
    actions.append(this.rescanBtn, this.primaryBtn, this.themeBtn);
    bot.append(actions);
    this.announce.setAttribute('aria-live', 'polite');
    // Home page with Scan / Collection / Settings; every page has a small "Home" back button.
    const nav = el('nav', 'nav');
    this.homeBtn.innerHTML = ICONS.back + ' Home';
    this.homeBtn.onclick = () => this.handlers.tab('home');
    nav.append(this.homeBtn);
    this.tabbar.setAttribute('aria-label', 'Main');
    for (const [name, label, svg] of [['home', 'Home', ICONS.home], ['scan', 'Scan', ICONS.scan], ['collection', 'Collection', ICONS.stack], ['settings', 'Settings', ICONS.gear]] as const) {
      const b = el('button', 'tab');
      b.innerHTML = `${svg}<span>${label}</span>`;
      b.onclick = () => this.handlers.tab(name);
      this.tabEls.set(name, b);
      this.tabbar.append(b);
    }
    this.scanner = [nav, top, this.cam, this.strip, this.batchBar, this.duplicateBar, bot, this.tabbar];
    root.append(nav, top, this.cam, this.strip, this.batchBar, this.duplicateBar, bot, this.tabbar, this.flights, this.layer, this.zoomLayer, this.announce);
    this.settingsBtn.onclick = () => this.handlers.settings();
    this.rescanBtn.onclick = () => this.handlers.rescan();
    this.themeBtn.onclick = () => this.handlers.theme();
    this.primaryBtn.onclick = () => this.handlers.primary();
  }

  /** Size of the camera box in CSS pixels (the visible region of the preview). */
  cameraBox(): { width: number; height: number } {
    return { width: this.cam.clientWidth, height: this.cam.clientHeight };
  }

  /** Theme changed (setting or system): recompute on next use. */
  themeChanged(): void {
    this.dark = null;
  }

  isDark(): boolean {
    if (this.dark !== null) return this.dark;
    this.dark = this.computeDark();
    return this.dark;
  }

  private computeDark(): boolean {
    return getComputedStyle(document.documentElement).colorScheme.includes('dark');
  }

  renderBoot(message: string, failed = false) {
    this.title.textContent = failed ? 'Cannot start' : 'Starting';
    this.sub.textContent = message;
    this.primaryBtn.disabled = true;
    this.primaryBtn.textContent = 'Scan now';
    this.themeBtn.innerHTML = this.isDark() ? ICONS.sun : ICONS.moon;
  }

  async attachStream(stream: MediaStream, onFrame: (n: number) => void) {
    this.setStreamActive(false);
    this.video.srcObject = stream;
    this.onFrame = onFrame;
    this.hasFrameCallback = typeof this.video.requestVideoFrameCallback === 'function';
  }

  setStreamActive(active: boolean): void {
    if (this.frameCallback) this.video.cancelVideoFrameCallback?.(this.frameCallback);
    this.frameCallback = 0;
    this.lastFrameAt = 0;
    if (!active) { this.video.pause(); return; }
    void this.video.play().catch(() => {});
    if (this.hasFrameCallback) {
      const tick = (_now: number, meta: VideoFrameCallbackMetadata) => {
        this.lastFrameAt = performance.now();
        this.onFrame?.(meta.presentedFrames);
        this.frameCallback = this.video.requestVideoFrameCallback(tick);
      };
      this.frameCallback = this.video.requestVideoFrameCallback(tick);
    }
  }

  detachStream(): void {
    this.setStreamActive(false);
    this.video.srcObject = null;
    this.onFrame = null;
  }

  /** Keep a display-sized copy of the immutable capture. */
  async setStill(full: ImageBitmap, maxW = 1600) {
    this.stillBitmap?.close();
    this.stillBitmap = full.width > maxW
      ? await createImageBitmap(full, { resizeWidth: maxW, resizeHeight: Math.round((full.height * maxW) / full.width), resizeQuality: 'high' })
      : await createImageBitmap(full);
    this.cam.classList.add('captured');
    this.redrawStill();
  }

  clearStill() {
    this.stillBitmap?.close();
    this.stillBitmap = null;
    // WebKit frees canvas backing stores late: shrink it now rather than keep a screen-sized buffer.
    this.still.width = this.still.height = 0;
    this.cam.classList.remove('captured');
  }

  /** Display copy of the capture held by the view (for memory breadcrumbs). */
  get stillPixels(): number {
    return this.stillBitmap ? this.stillBitmap.width * this.stillBitmap.height : 0;
  }

  redrawStill() {
    if (!this.stillBitmap) return;
    const w = this.cam.clientWidth, h = this.cam.clientHeight;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.still.width = Math.round(w * dpr);
    this.still.height = Math.round(h * dpr);
    const ctx = this.still.getContext('2d')!;
    const f = zoomedFit(this.stillBitmap.width, this.stillBitmap.height, w, h, this.stillZoom);
    ctx.drawImage(this.stillBitmap, f.ox * dpr, f.oy * dpr, this.stillBitmap.width * f.scale * dpr, this.stillBitmap.height * f.scale * dpr);
  }

  // ---------------------------------------------------------------- render

  render(s: AppSnapshot, catalog: Catalog, presenter: Presenter) {
    this.last = { s, catalog, presenter };
    const page = s.page;
    const captured = !!s.batchFrame || (page.status !== 'empty' && page.captureSize !== null && s.cyclePhase !== 'live');
    if (!captured && this.cam.classList.contains('captured') && page.status === 'empty') this.clearStill();
    // Same zoom as the live preview; full screen shows the whole capture including the hidden border.
    this.stillZoom = s.expanded && s.overlay === 'none' ? 1 : PREVIEW_ZOOM;
    this.renderTop(s, catalog);
    this.renderCamera(s, captured, catalog);
    const geo = this.geometry(page);
    presenter.update(page.instances.map((i) => ({
      // The crop goes to its slot once matched; the panel shows the reading by itself.
      id: i.id, working: i.step !== null && i.step !== 'read', startedAt: i.startedAt,
      settledAt: i.matchedAt ?? i.settledAt, hasCrop: i.crop !== null,
    })), s.now, geo);
    this.renderLoupe(s, presenter);
    this.renderStrip(s, catalog, presenter);
    this.renderFlights(s, presenter, geo);
    this.renderButtons(s, captured, catalog);
    this.renderBatch(s);
    this.renderTabs(s);
    this.renderLayer(s, catalog);
  }

  /** Installed app: the tab of the screen shown; Scan waits for the models like Home's Scan button. */
  private renderTabs(s: AppSnapshot) {
    const on = s.overlay === 'start' ? 'home' : s.overlay === 'settings' || s.overlay === 'collection' ? s.overlay : 'scan';
    for (const [name, b] of this.tabEls) {
      b.classList.toggle('on', name === on);
      if (name === on) b.setAttribute('aria-current', 'page');
      else b.removeAttribute('aria-current');
      b.disabled = name === 'scan' && on !== 'scan' && (s.runtime.stage !== 'ready' || s.sessionChanging || s.cameraOpening);
    }
  }

  /** Batch mode: compact status under the preview and the capture feedback over it. */
  private renderBatch(s: AppSnapshot) {
    const b = s.batch;
    this.duplicateBar.hidden = !b?.duplicate;
    if (b?.duplicate) {
      setHtml(this.duplicateBar, '<span class="duplicate-label"></span><button class="ghost keep-duplicate">Keep anyway</button><button class="linkbtn discard-duplicate">Dismiss</button>');
      setText(this.duplicateBar.querySelector('.duplicate-label')!, `Possible repeat of page ${b.duplicate.matchedPageNumber} · not saved`);
      const keep = this.duplicateBar.querySelector<HTMLButtonElement>('.keep-duplicate')!;
      keep.disabled = b.capturing || s.sessionChanging;
      keep.onclick = () => this.handlers.keepDuplicate();
      const discard = this.duplicateBar.querySelector<HTMLButtonElement>('.discard-duplicate')!;
      discard.disabled = b.capturing;
      discard.onclick = () => this.handlers.discardDuplicate();
    }
    this.batchBar.style.display = b ? '' : 'none';
    this.strip.style.display = b ? 'none' : '';
    setText(this.toast, s.toast ?? '');
    this.toast.classList.toggle('show', !!s.toast);
    this.renderCue(s);
    if (!b) return;
    const parts = b.active ? [plural(b.pages, 'page'), plural(b.cards, 'card')] : ['No pages scanned yet'];
    if (b.waiting) parts.push(`${b.waiting} waiting`);
    if (b.needsUser) parts.push(`${b.needsUser} need${b.needsUser === 1 ? 's' : ''} you`);
    const working = !!b.running && !b.paused && !b.stalled;
    const html = `<div class="bt">${working ? '<span class="spin" aria-hidden="true"></span>' : ''}<span class="btx"></span></div><button class="ghost fin" type="button" aria-label="Review the scanned pages">Review</button>`;
    setHtml(this.batchBar, html);
    setText(this.batchBar.querySelector('.btx')!, parts.join(' · ') + (b.paused && b.waiting ? ' · paused' : ''));
    const fin = this.batchBar.querySelector<HTMLButtonElement>('.fin')!;
    fin.disabled = !b.active;
    fin.onclick = () => this.handlers.finishBatch();
  }

  /**
   * Batch auto scanning: what to do now, large over the live preview. During the page-turn window
   * a bar empties over its duration; then the steady dwell fills it ("Scan in"). Never on a still.
   */
  private renderCue(s: AppSnapshot) {
    const b = s.batch;
    let text = '', detail = '', fill: number | null = null, kind = '';
    const live = !!b && s.batchRunning && !!s.camera && s.cameraReady && !s.batchFrame && s.cyclePhase === 'live' && !b.capturing && !b.duplicate && !b.full && !b.stalled;
    if (live && s.turn) {
      kind = 'turn'; text = 'Turn the page'; detail = `${Math.ceil(s.turn.leftMs / 1000)} s`;
      fill = s.turn.leftMs / s.turn.totalMs;
    } else if (live && s.awaitingChange) {
      kind = 'turn'; text = 'Turn the page'; detail = `Waiting for page ${s.captureNumber}`;
    } else if (live && s.countdownMs !== null) {
      kind = 'steady'; text = 'Hold steady';
      detail = s.countdownMs === 0 ? 'Waiting for a sharp image' : `Scan in ${(s.countdownMs / 1000).toFixed(1)} s`;
      fill = 1 - s.countdownMs / Math.max(1, s.settings.dwellMs);
    } else if (live) {
      kind = 'steady'; text = 'Hold steady';
    } else if (b && s.batchPaused && s.camera && s.cameraReady && !s.batchFrame && !b.capturing) {
      kind = 'paused'; text = 'Paused'; detail = 'Nothing is scanned';
    }
    this.cue.className = `cuebox${kind ? ` show ${kind}` : ''}`;
    if (!kind) return;
    setHtml(this.cue, '<div class="cuet"></div><div class="cued"></div><div class="cuebar"><span></span></div>');
    setText(this.cue.querySelector('.cuet')!, text);
    setText(this.cue.querySelector('.cued')!, detail);
    const bar = this.cue.querySelector<HTMLElement>('.cuebar')!;
    bar.style.visibility = fill === null ? 'hidden' : '';
    bar.querySelector('span')!.style.width = `${Math.round(100 * Math.max(0, Math.min(1, fill ?? 0)))}%`;
  }

  private counts(page: PageState, catalog: Catalog): string {
    const n: Record<ReviewStatus, number> = { done: 0, working: 0, ask: 0, kept: 0, back: 0 };
    for (const i of page.instances) n[reviewStatus(i, catalog)]++;
    return [n.done && `${n.done} ready`, n.working && `${n.working} checking`, n.ask && `${n.ask} need${n.ask === 1 ? 's' : ''} you`,
      n.kept && `${n.kept} kept open`, n.back && plural(n.back, 'back')].filter(Boolean).join(' · ');
  }

  /** Cards already in the binder being scanned into. */
  private binderCards(s: AppSnapshot): number {
    return s.collection.pages.filter((p) => p.sessionId === s.scanSession?.id).reduce((n, p) => n + p.cards.length, 0);
  }

  /** What a capture is called: a photo of one card is a card of the binder, a photo of several is a page. */
  private captureName(s: AppSnapshot): string {
    return s.page.instances.length === 1 ? `Card ${this.binderCards(s) + 1}` : `Page ${s.page.pageNumber}`;
  }

  private renderTop(s: AppSnapshot, catalog: Catalog) {
    const page = s.page;
    let title = '', sub = '';
    const counts = this.counts(page, catalog);
    if (s.runtime.stage === 'failed') { title = 'Models failed to load'; sub = s.runtime.detail; }
    // Batch: the saved capture stays up with its outlines until the live preview is back.
    else if (s.batch && s.batchSaved && s.batchFrame) { title = s.batchSaved.title; sub = s.batchSaved.sub; }
    else if (s.cameraOpening || (s.camera && !s.cameraReady && s.cyclePhase === 'live')) { title = 'Starting camera'; sub = 'Waiting for a fresh camera image'; }
    else if (!s.camera) { title = s.hiddenStop ? 'Paused' : 'Choose a camera'; sub = s.hiddenStop ? 'Camera stopped while the app was hidden' : ''; }
    else if (s.batch && s.runtime.stage === 'ready' && (s.batch.capturing || s.batch.duplicate || s.batch.full || s.batch.stalled || s.turn || s.awaitingChange)) {
      const b = s.batch;
      if (b.capturing) { title = `Saving page ${s.batchFrame?.number ?? s.captureNumber}`; sub = s.batchQuads ? `${plural(s.batchQuads.length, 'card')} found · storing them` : 'Finding the cards'; }
      else if (b.duplicate) { title = 'Possible repeat'; sub = 'Keep it or dismiss it to continue'; }
      else if (b.stalled) { title = 'Checking stopped'; sub = `${b.stalled}. Scanned pages are saved; reload to continue checking.`; }
      else if (b.full) { title = 'Batch paused'; sub = `${b.waiting} cards are still being checked. Scanning resumes when fewer are waiting.`; }
      else if (s.turn) { title = 'Turn the page'; sub = `Then hold steady · scanning resumes in ${Math.ceil(s.turn.leftMs / 1000)} s`; }
      else { title = 'Turn the page'; sub = `Waiting for page ${s.captureNumber} · then hold steady`; }
    } else if (s.batch && s.camera && s.settings.mode !== 'manual' && !s.batchRunning && s.cyclePhase === 'live' && s.runtime.stage === 'ready') {
      if (s.batchPaused) { title = 'Scanning paused'; sub = `Next: page ${s.captureNumber} · press Continue scanning when it is in view`; }
      else { title = `Ready for page ${s.captureNumber}`; sub = 'Fit the page in view, then press Start'; }
    } else if (s.cyclePhase === 'live' || page.status === 'empty') {
      if (s.runtime.stage !== 'ready') { title = 'Loading models'; sub = s.runtime.detail; }
      else if (s.settings.mode === 'manual') { title = 'Point at a card or page'; sub = 'Tap Scan now when ready'; }
      else if (s.countdownMs === 0 && !s.stability.sharp) { title = 'Hold steady'; sub = 'Waiting for a sharp image'; }
      else if (s.countdownMs !== null) { title = 'Hold steady'; sub = `Scan in ${(s.countdownMs / 1000).toFixed(1)} s`; }
      else { title = 'Point at a card or page'; sub = 'Scans automatically when the image is still'; }
    } else if (page.status === 'detecting') { title = 'Finding cards'; sub = 'Looking for cards in the captured image'; }
    else if (page.status === 'processing') {
      const active = page.instances.find((i) => i.step !== null);
      title = active ? `${active.step === 'read' ? 'Reading card' : 'Checking'} ${active.number} of ${page.instances.length}` : 'Checking cards';
      sub = counts;
    } else if (page.status === 'failed') { title = 'Detection failed'; sub = page.error ?? ''; }
    else if (page.instances.length === 0) { title = 'No cards found'; sub = 'Move so that the card is fully in view and scan again.'; }
    else {
      title = page.instances.length === 1 ? this.captureName(s) : 'Review page';
      sub = counts + (page.overLimit ? ` · ${page.overLimit} more not processed (limit)` : '');
      if (s.cyclePhase === 'review' && s.countdownMs !== null) sub += ` · Next scan in ${(s.countdownMs / 1000).toFixed(1)} s`;
    }
    setText(this.title, title);
    setText(this.sub, sub);
    // Announce meaningful state changes only.
    const announce = page.status === 'settled' ? `${title}. ${sub}` : page.status === 'detecting' ? 'Capturing' : '';
    if (announce && announce !== this.lastAnnounce) { this.announce.textContent = announce; this.lastAnnounce = announce; }
  }

  private renderCamera(s: AppSnapshot, captured: boolean, catalog: Catalog) {
    const page = s.page;
    const expanded = captured && s.expanded && s.overlay === 'none'; // never over another screen
    // Full screen: rotate the whole photo panel (overlays included) when the photo's
    // orientation differs from the screen's, so a landscape capture fills a portrait phone.
    const size = s.batchFrame ?? s.page.captureSize;
    const appW = this.app.clientWidth, appH = this.app.clientHeight;
    const rotate = expanded && !!size && (size.width > size.height) !== (appW > appH);
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    // One box for live preview and captured photo. Portrait camera (phone held upright): a 3:4
    // box that the preview fills (cropping the edges); the capture is exactly that visible part.
    // Landscape video (desktop/test videos) keeps its full frame.
    const boxAspect = vw > 0 && vh > 0 ? (vh > vw ? 4 / 3 : vh / vw) : 0;
    const aspect = captured && size ? size.height / size.width : boxAspect;
    const layout = expanded ? (rotate ? `r${appW}x${appH}` : 'e') : aspect ? `${captured ? 'c' : 'l'}${Math.round(aspect * 1000)}x${appW}x${appH}` : '';
    if (layout !== this.camLayout) {
      this.camLayout = layout;
      this.cam.classList.toggle('expanded', expanded);
      this.cam.classList.toggle('rotated', rotate);
      this.cam.classList.toggle('fit', !!aspect && !expanded);
      // Same height live and captured, so the framing does not jump when the photo is taken.
      const maxH = appH * 0.62;
      this.cam.style.cssText = rotate
        ? `width:${appH}px;height:${appW}px;left:${(appW - appH) / 2}px;top:${(appH - appW) / 2}px;transform:rotate(90deg)`
        : aspect && !expanded
          ? `height:${Math.round(Math.min(maxH, Math.max(200, (appW - 2 * parseFloat(getComputedStyle(this.cam).marginLeft || '0')) * aspect)))}px`
          : '';
      this.redrawStill();
    }
    // After the layout: photo and outlines share the size the panel has now.
    this.fit = captured && size ? zoomedFit(size.width, size.height, this.cam.clientWidth, this.cam.clientHeight, this.stillZoom) : null;
    this.expandBtn.style.display = captured ? '' : 'none';
    setHtml(this.expandBtn, expanded ? ICONS.shrink : ICONS.expand);
    this.expandBtn.setAttribute('aria-label', expanded ? 'Shrink captured image' : 'Show captured image full screen');
    const where = s.batch ? `Page ${s.batchFrame?.number ?? s.captureNumber}` : page.instances.length ? this.captureName(s) : plural(this.binderCards(s), 'card');
    const chipText = `${s.scanSession?.name ?? 'Scan'} · ${where} · ` + (!s.camera ? 'No camera' : captured ? 'Captured' : s.camera.mock ? 'Test video' : 'Live');
    setHtml(this.chip, `<span class="${captured ? 'still-mark' : 'live'}"></span><span class="t"></span>`);
    setText(this.chip.querySelector('.t')!, chipText + (captured && s.camera?.mock ? ' · test video' : ''));
    if (s.sweepAt !== this.lastSweep) {
      this.lastSweep = s.sweepAt;
      this.fx.innerHTML = '<div class="flash"></div><div class="sweep"></div>';
      setTimeout(() => { if (this.lastSweep === s.sweepAt) this.fx.textContent = ''; }, 800);
    }
    // Overlays live only on the captured image; rebuild them only when what they show changed.
    const placed = this.fit && `${this.fit.scale}|${this.fit.ox}|${this.fit.oy}`;
    const overlayKey = !captured || !this.fit ? '' : s.batchFrame ? `batch|${s.batchFrame.number}|${s.batchQuads?.length}|${placed}|${s.batchSaved?.title}`
      : `${page.revision}|${placed}|${s.selected}|` + page.instances.map((c) => `${c.state}${c.step ? 'r' : ''}${reviewStatus(c, catalog)}`).join(',');
    if (overlayKey === this.overlayKey) return;
    this.overlayKey = overlayKey;
    this.svg.textContent = '';
    this.hits.textContent = '';
    if (!captured || !this.fit) return;
    this.svg.setAttribute('viewBox', `0 0 ${this.cam.clientWidth} ${this.cam.clientHeight}`);
    // Batch: what was found in this capture, so a missed card is visible before the page is turned.
    for (const quad of s.batchFrame ? s.batchQuads ?? [] : []) {
      // A full outline (not corner brackets): a missing outline must stand out at a glance.
      const path = document.createElementNS(SVG, 'polygon');
      path.setAttribute('class', 'br');
      path.setAttribute('points', mapQuad(quad, this.fit).map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '));
      const g = document.createElementNS(SVG, 'g');
      g.setAttribute('class', s.batchSaved && !s.batchSaved.repeat ? 'st-found saved' : 'st-found');
      g.append(path);
      this.svg.append(g);
    }
    for (const card of s.batchFrame ? [] : page.instances) {
      const q = mapQuad(card.quad, this.fit);
      const g = document.createElementNS(SVG, 'g');
      const status = reviewStatus(card, catalog), open = card.state === 'confirmed' && status !== 'done';
      g.setAttribute('class', `st-${open ? 'needs-attention' : card.state}${card.state === 'verifying' && !card.step ? ' wait' : ''}${s.selected === card.id ? ' sel' : ''}`);
      if (status === 'ask') {
        const fill = document.createElementNS(SVG, 'polygon');
        fill.setAttribute('class', 'need');
        fill.setAttribute('points', q.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '));
        g.append(fill);
      }
      const path = document.createElementNS(SVG, 'path');
      path.setAttribute('class', 'br');
      path.setAttribute('d', bracketPath(q));
      g.append(path);
      const [cx, cy] = centroid(q);
      const badge = document.createElementNS(SVG, 'g');
      badge.setAttribute('class', 'badge');
      badge.setAttribute('transform', `translate(${cx.toFixed(1)},${cy.toFixed(1)})`);
      const mark = document.createElementNS(SVG, 'path');
      if (status === 'done') mark.setAttribute('d', 'M-4.5 0.4 -1.5 3.4 4.5 -3.4');
      else if (open || card.state === 'needs-attention') mark.setAttribute('d', 'M0 -5 5.2 4H-5.2z M0 -1.5v2.6');
      const t = document.createElementNS(SVG, 'text');
      t.setAttribute('text-anchor', 'middle');
      t.setAttribute('dy', '3.5');
      if (card.state === 'back') {
        // Compact text pill: a non-colour cue that this outline is a card back, not a card.
        const pill = document.createElementNS(SVG, 'rect');
        for (const [k, v] of [['x', '-17'], ['y', '-9'], ['width', '34'], ['height', '18'], ['rx', '9']]) pill.setAttribute(k, v);
        t.textContent = 'Back';
        badge.append(pill, t);
      } else {
        const circle = document.createElementNS(SVG, 'circle');
        circle.setAttribute('r', '11');
        badge.append(circle);
        if (mark.getAttribute('d')) badge.append(mark);
        else {
          t.textContent = String(card.number);
          badge.append(t);
        }
      }
      g.append(badge);
      this.svg.append(g);
      const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]);
      const w = Math.max(44, Math.max(...xs) - Math.min(...xs)), h = Math.max(44, Math.max(...ys) - Math.min(...ys));
      const hit = el('button', 'hit');
      hit.style.cssText = `left:${cx - w / 2}px;top:${cy - h / 2}px;width:${w}px;height:${h}px;border-radius:4px`;
      hit.setAttribute('aria-label', `Card ${card.number}, ${stateLabel(card, catalog)}`);
      hit.onclick = () => this.handlers.select(card.id);
      this.hits.append(hit);
    }
    this.diag.hidden = !s.settings.diagnostics;
    if (s.settings.diagnostics) {
      const times = page.instances.filter((i) => i.ms).map((i) => i.ms!.embed);
      this.diag.textContent = [
        `runtime ${s.runtime.provider ?? '-'}${s.runtime.loadMs ? ` · load ${Math.round(s.runtime.loadMs)} ms` : ''}`,
        s.runtime.fallbackReason ? `fallback: ${s.runtime.fallbackReason}` : '',
        `capture ${page.captureSize?.width}×${page.captureSize?.height}`,
        page.detectMs !== null ? `detect ${Math.round(page.detectMs)} ms · ${page.instances.length} found` : '',
        times.length ? `embed median ${Math.round(times.sort((a, b) => a - b)[times.length >> 1])} ms` : '',
        `thresholds ${s.manifest.thresholds_calibrated ? 'calibrated' : 'uncalibrated'} · bundle ${s.manifest.version}`,
      ].filter(Boolean).join('\n');
    }
  }

  private geometry(page: PageState): Geometry {
    // Measured lazily: reading layout on every render forces a synchronous reflow.
    let rects: { app: DOMRect; cam: DOMRect; crop?: DOMRect } | null = null;
    const measure = () => (rects ??= { app: this.app.getBoundingClientRect(), cam: this.cam.getBoundingClientRect(),
      crop: this.loupe.querySelector('.lcrop')?.getBoundingClientRect() });
    return {
      photo: (id) => {
        const { app, cam } = measure();
        const card = page.instances.find((i) => i.id === id);
        return card && this.fit ? mapQuad(card.quad, this.fit, cam.left - app.left, cam.top - app.top) : null;
      },
      loupe: () => {
        const { app, cam, crop } = measure();
        const r = crop ?? { left: cam.left + 20, top: cam.bottom - 121, width: 72, height: 101 };
        return rectQuad({ left: r.left - app.left, top: r.top - app.top, width: r.width, height: r.height });
      },
      slot: (id) => {
        const { app } = measure();
        const r = this.slotEls.get(id)?.getBoundingClientRect();
        return r ? rectQuad({ left: r.left - app.left, top: r.top - app.top, width: r.width, height: r.height }) : null;
      },
    };
  }

  /** Processing panel: shown only while a card is slow enough to be in focus or is being read; otherwise hidden. */
  private renderLoupe(s: AppSnapshot, presenter: Presenter) {
    const page = s.page;
    const focus = page.instances.find((i) => i.id === presenter.focus) ?? page.instances.find((i) => i.step === 'read');
    const working = !!focus && (focus.state === 'recognizing' || focus.state === 'verifying');
    this.loupe.classList.toggle('show', working && !s.expanded);
    if (!focus || !working) return;
    const reading = focus.step === 'read', landed = reading || presenter.focusLanded;
    this.loupe.classList.toggle('reading', reading);
    const steps: readonly Step[] = ['rectify', 'embed', 'search', 'verify', 'read'];
    const k = steps.indexOf(focus.step ?? 'rectify');
    const key = `focus|${focus.id}|${focus.revision}|${focus.step}|${landed}`;
    if (key === this.loupeKey) return;
    this.loupeKey = key;
    this.loupe.textContent = '';
    const crop = el('div', 'lcrop');
    crop.append(cropCanvas(focus.crop, 72, 101, landed ? '' : 'pending'));
    if (focus.step === 'embed') crop.append(el('div', 'grid'), el('div', 'scanb'));
    const body = el('div', 'lbody');
    body.append(el('div', 'lk', `Card ${focus.number} of ${page.instances.length}${reading ? '' : ' · taking longer'}`));
    body.append(el('div', 'lname', reading ? 'Reading the card…' : 'Checking…'));
    const list = el('div', 'sub4');
    steps.forEach((step, i) => {
      const row = el('div', `s4 ${i < k ? 'done' : i === k ? 'on' : ''}`);
      row.append(el('span', 'm'), document.createTextNode(step[0].toUpperCase() + step.slice(1)));
      list.append(row);
    });
    body.append(list);
    this.loupe.append(crop, body);
  }

  /** Progress bar: one bucket per detected card; crops fly in, state shows by colour and outline. */
  private renderStrip(s: AppSnapshot, catalog: Catalog, presenter: Presenter) {
    const list = s.page.instances;
    const key = list.map((i) => `${i.id}:${i.state}:${i.step !== null}:${reviewStatus(i, catalog)}:${presenter.landed.has(i.id)}:${s.selected === i.id}:${presenter.focus === i.id}`).join('|');
    if (key === this.stripKey) return;
    this.stripKey = key;
    this.strip.textContent = '';
    this.slotEls.clear();
    for (const card of list) {
      const filled = presenter.landed.has(card.id) && card.crop !== null;
      const working = card.step !== null;
      const cls = ['slot', filled ? 'filled' : '', working ? 'work' : '', `st-${card.state}`,
        reviewStatus(card, catalog) === 'ask' ? 'need' : '', s.selected === card.id ? 'on' : ''].filter(Boolean).join(' ');
      const slot = el('button', cls);
      slot.setAttribute('aria-label', `Card ${card.number}, ${stateLabel(card, catalog)}`);
      slot.onclick = () => this.handlers.select(card.id);
      if (filled) slot.append(cropCanvas(card.crop, 24, 34));
      this.strip.append(slot);
      this.slotEls.set(card.id, slot);
    }
  }

  private renderFlights(s: AppSnapshot, presenter: Presenter, geo: Geometry) {
    for (const [id, node] of this.flightEls) {
      if (!presenter.flights.has(id)) { node.remove(); this.flightEls.delete(id); }
    }
    for (const flight of presenter.flights.values()) {
      const card = s.page.instances.find((i) => i.id === flight.id);
      const q: Quad | null = presenter.quadAt(flight, s.now, geo);
      if (!card || !q) continue;
      let node = this.flightEls.get(flight.id);
      if (!node) {
        node = el('div', 'fly');
        node.append(cropCanvas(card.crop, 224, 312));
        this.flights.append(node);
        this.flightEls.set(flight.id, node);
      }
      node.style.transform = quadMatrix3d(224, 312, q);
    }
  }

  private renderButtons(s: AppSnapshot, captured: boolean, catalog: Catalog) {
    // Right of the main button: the page's card list (after a capture).
    const listMode = captured && !s.batch && s.page.instances.length > 1;
    setHtml(this.themeBtn, ICONS.list);
    this.themeBtn.setAttribute('aria-label', 'All cards on this page');
    this.themeBtn.style.visibility = listMode ? '' : 'hidden';
    this.themeBtn.onclick = () => this.handlers.review();
    // The page review has its own back link: one back control per screen.
    this.homeBtn.style.visibility = s.overlay === 'start' || s.overlay === 'review' ? 'hidden' : '';
    // Side buttons keep their space (visibility), so the main button stays centred.
    this.rescanBtn.style.visibility = captured ? '' : 'hidden';
    const page = s.page;
    let label = 'Scan now', disabled = false;
    const batchAuto = !!s.batch && s.settings.mode !== 'manual';
    if (s.batch) {
      // Auto scanning: a manual "Scan now" stays available on the left while it runs.
      const manual = batchAuto && s.batchRunning && !!s.camera;
      this.rescanBtn.style.visibility = manual ? '' : 'hidden';
      setHtml(this.rescanBtn, manual ? ICONS.shutter : ICONS.rescan);
      this.rescanBtn.setAttribute('aria-label', manual ? 'Scan now' : 'Scan again');
      const b = s.batch;
      this.rescanBtn.onclick = manual ? () => this.handlers.captureNow() : () => this.handlers.rescan();
      this.rescanBtn.disabled = manual && (!s.cameraReady || s.runtime.stage !== 'ready' || b.capturing || !!b.duplicate || b.full || !!b.stalled || s.cyclePhase !== 'live');
    } else {
      setHtml(this.rescanBtn, ICONS.rescan);
      this.rescanBtn.setAttribute('aria-label', 'Scan again');
      this.rescanBtn.disabled = false;
      this.rescanBtn.onclick = () => this.handlers.rescan();
    }
    // The same place while the preview is live: the camera light, where there is one.
    const light = captured || s.cyclePhase !== 'live' || !s.cameraReady ? null : s.camera?.light ?? null;
    if (light !== null) {
      setHtml(this.themeBtn, ICONS.light);
      this.themeBtn.setAttribute('aria-label', 'Light');
      this.themeBtn.setAttribute('aria-pressed', String(light));
      this.themeBtn.style.visibility = '';
      this.themeBtn.onclick = () => this.handlers.light(!light);
    } else this.themeBtn.removeAttribute('aria-pressed');
    if (!s.camera) label = s.hiddenStop ? 'Resume camera' : 'Choose camera';
    else if (s.batch) {
      const b = s.batch;
      if (b.capturing) { label = 'Saving page…'; disabled = true; }
      else if (batchAuto) {
        // Automatic scanning starts only on Start; Pause stops it (the preview stays live).
        label = s.batchRunning ? 'Pause scanning' : s.batchPaused ? 'Continue scanning' : 'Start scanning';
        disabled = !s.batchRunning && (!s.cameraReady || s.runtime.stage !== 'ready' || !!b.duplicate || b.full || !!b.stalled);
      } else {
        disabled = !s.cameraReady || s.runtime.stage !== 'ready' || !!b.duplicate || b.full || !!b.stalled || s.cyclePhase !== 'live';
        label = b.full ? 'Waiting for the backlog' : 'Scan now';
      }
    }
    else if (s.cyclePhase === 'live') { disabled = !s.cameraReady || s.runtime.stage !== 'ready'; }
    else if (page.status === 'detecting') { label = 'Finding cards…'; disabled = true; }
    else if (page.status === 'processing') label = 'Review so far';
    else if (page.status === 'failed' || page.instances.length === 0) label = 'Scan again';
    else {
      const n = page.instances.filter((i) => reviewStatus(i, catalog) === 'ask').length;
      label = n ? `Check ${plural(n, 'card')}` : 'Next scan';
    }
    this.primaryBtn.classList.toggle('attn', label.startsWith('Check'));
    this.primaryBtn.classList.toggle('paused', label === 'Pause scanning');
    setText(this.primaryBtn, label);
    this.primaryBtn.disabled = disabled || s.cameraOpening || (s.sessionChanging && page.status === 'settled');
    this.primaryBtn.onclick = () => (!s.camera && s.hiddenStop ? this.handlers.resume() : this.handlers.primary());
  }

  // ---------------------------------------------------------------- overlays

  private renderLayer(s: AppSnapshot, catalog: Catalog) {
    const card = s.selected ? s.page.instances.find((i) => i.id === s.selected) : undefined;
    this.renderZoom(s, catalog, card);
    // Only the screen on top can be operated.
    const covered = s.overlay === 'review' || (s.overlay === 'none' && !!card);
    for (const part of this.scanner) part.inert = covered;
    this.layer.inert = !!this.zoom;
    const viewerKey = card ? `${this.cardKey(card)}|${s.check?.join()}|${s.check ? this.reviewKey(s) : ''}|${s.compare}|${!!s.bigCrop}|${!!s.detail}|${s.settings.preferredLanguage}|${s.viewerSearch.query}|${s.viewerSearch.results.length}` : '';
    const key = JSON.stringify([s.scanSession, s.scanSessions, s.sessionChanging, s.error]) + (s.overlay === 'review' ? `review|${this.reviewKey(s)}|${s.sessionChanging}|${viewerKey}`
      : s.overlay === 'settings' ? `settings|${JSON.stringify(s.settings)}|${s.runtime.provider}|${this.advancedOpen}`
      : s.overlay === 'collection' ? `collection|${s.collection.rev}|${s.collection.open}|${s.collection.view}|${s.collection.filter}|${s.settings.priceMarket}`
      : s.overlay === 'batch' ? `batch|${s.collection.rev}|${JSON.stringify(s.batch)}|${s.settings.priceMarket}`
        : s.overlay === 'start' ? `start|${s.videos.length}|${s.error}|${s.runtime.stage}|${!!s.camera}|${s.collection.rev}|${s.settings.workflow}|${s.settings.games.join(",")}|${this.newBinderOpen}|${s.install}`
          : card ? `viewer|${viewerKey}` : '');
    if (key === this.layerKey) {
      this.updateProgress(s);
      return;
    }
    this.layerKey = key;
    // Redrawing the same screen keeps its scroll position and the search field's focus and caret.
    const screenId = s.overlay === 'collection' || s.overlay === 'batch' ? `${s.overlay}|${s.collection.view}|${s.collection.open}|${s.collection.card?.pageKey}#${s.collection.card?.number}` : s.overlay;
    const sameScreen = screenId === this.screenId;
    // Fade in only over the scanner; from another screen (or a redraw) the switch is instant.
    const overScanner = this.screenId === 'none' || this.screenId === '';
    const prevScroll = sameScreen ? (this.layer.querySelector('.screen') as HTMLElement | null)?.scrollTop ?? 0 : 0;
    const input = this.searchInput;
    const focused = !!input && document.activeElement === input;
    const caret = focused ? [input!.selectionStart, input!.selectionEnd] as const : null;
    this.screenId = screenId;
    const gridScroll = this.layer.querySelector('.sheetgrid')?.scrollTop ?? 0, bodyScroll = card && this.cardView.id === card.id ? this.layer.querySelector('.vbody')?.scrollTop ?? 0 : 0;
    this.layer.textContent = '';
    if (s.overlay === 'start') this.layer.append(this.startScreen(s));
    else if (s.overlay === 'settings') this.layer.append(this.settingsScreen(s));
    else if (s.overlay === 'collection') this.layer.append(this.collectionScreen(s, catalog));
    else if (s.overlay === 'batch') this.layer.append(this.batchScreen(s, catalog));
    else if (s.overlay === 'review') {
      const review = this.reviewPage(s, catalog);
      review.inert = !!card;
      this.layer.append(review);
      review.querySelector('.sheetgrid')!.scrollTop = gridScroll;
    }
    // A fade-in from opacity 0 lets the scanner underneath flash through between two screens
    // (Home → Collection → Home, or redrawing Home when switching the workflow).
    if (!overScanner) this.layer.firstElementChild?.classList.add('swap');
    const screen = this.layer.querySelector('.screen') as HTMLElement | null;
    if (screen && prevScroll) screen.scrollTop = prevScroll;
    if (focused && input!.isConnected) {
      input!.focus({ preventScroll: true });
      if (caret) input!.setSelectionRange(caret[0], caret[1]);
    }
    const viewer = !!card && (s.overlay === 'none' || s.overlay === 'review');
    if (card && viewer) {
      const v = this.cardReview(card, s, catalog);
      if (this.viewerOpen) v.classList.add('swap'); // already open: switch content without the open animation
      this.layer.append(v);
      v.querySelector('.vbody')!.scrollTop = bodyScroll;
    }
    this.viewerOpen = viewer;
  }

  private cardKey(c: CardInstance): string {
    return `${c.id}|${c.revision}|${c.state}|${c.step}|${c.valueState}|${c.decision?.kind}|${c.decision?.kind === 'matched' ? c.decision.preferred?.id : ''}|${c.userChoice?.identity}|${JSON.stringify(c.answers)}|${!!c.crop}`;
  }

  private reviewKey(s: AppSnapshot): string {
    return `${s.page.revision}|${s.page.savedRevision}|${s.page.status}|${s.page.instances.map((i) => this.cardKey(i)).join(',')}`;
  }

  private updateProgress(s: AppSnapshot) {
    const bar = this.layer.querySelector<HTMLElement>('.pbar span');
    const label = this.layer.querySelector('.plabel');
    if (!bar || !label) return;
    const p = s.runtime.progress;
    bar.style.width = `${Math.round(100 * (p ?? 0))}%`;
    setText(label, s.runtime.detail);
  }

  /** Home view state: the "New binder" form is open, with the name typed so far (kept across redraws). */
  private newBinderOpen = false;
  private newBinderName = '';
  /** Settings view state: the Advanced section is open. */
  private advancedOpen = false;
  /** Collection view state: values whose history is open ('all', a binder id or a page key). */
  private readonly openValues = new Set<string>();
  private last: { s: AppSnapshot; catalog: Catalog; presenter: Presenter } | null = null;

  /** Redraw after a change of view-only state (no app state changed). */
  private rerender() {
    this.layerKey = '';
    if (this.last) this.render(this.last.s, this.last.catalog, this.last.presenter);
  }

  /** The game most saved cards of a binder resolved to (candidate display order). */
  private binderGame(s: AppSnapshot, sessionId: string | null | undefined, catalog: Catalog): string | null {
    if (!sessionId) return null;
    return dominantGame(s.collection.pages.filter((p) => p.sessionId === sessionId)
      .flatMap((p) => p.cards.map((c) => (c.identity ? catalog.get(c.identity)?.game : null))));
  }

  /** Expected game for the open capture: its confirmed cards, else the binder's saved cards. */
  private scannerGame(s: AppSnapshot, catalog: Catalog): string | null {
    const games = s.page.instances.map((i) => (i.state === 'confirmed' && i.decision?.kind === 'matched' ? i.decision.top && catalog.get(i.decision.top.identity)?.game : null));
    return dominantGame(games) ?? this.binderGame(s, s.scanSession?.id, catalog);
  }

  /** Home: scanning, Collection (with its value) and Settings. Scanning waits for the models. */
  private startScreen(s: AppSnapshot): HTMLElement {
    const wrap = el('div', 'start home');
    wrap.append(el('h1', '', 'Card scanner'));
    const pages = s.collection.pages;
    const scan = el('button', 'hbtn primary');
    scan.innerHTML = `${ICONS.scan}<span>Scan</span><small></small>`;
    if (s.scanSession) scan.querySelector('span')!.textContent = `Continue ${s.scanSession.name}`;
    scan.onclick = () => this.handlers.tab('scan');
    const small = scan.querySelector('small')!;
    if (s.runtime.stage === 'loading') {
      scan.disabled = true;
      small.textContent = 'Loading models…';
      const bar = el('div', 'pbar');
      bar.append(el('span'));
      scan.append(bar, el('span', 'plabel', s.runtime.detail));
      requestAnimationFrame(() => this.updateProgress(s));
    } else if (s.runtime.stage === 'failed') {
      scan.disabled = true;
      small.textContent = `Models failed to load: ${s.runtime.detail}`;
    } else {
      const saved = this.binderCards(s);
      small.textContent = s.page.instances.length ? `${this.captureName(s)} is not saved yet` : s.scanSession && saved ? `${plural(saved, 'card')} so far` : 'One card or a whole binder page';
    }
    scan.disabled ||= s.sessionChanging || s.cameraOpening;
    wrap.append(scan);
    // How to scan: chosen here, where scanning starts (not hidden in Settings).
    const mode = el('div', 'seg modes');
    mode.setAttribute('role', 'group');
    mode.setAttribute('aria-label', 'Scan workflow');
    for (const [value, label] of [['page', 'Single review'], ['batch', 'Batch review']] as const) {
      const b = el('button', s.settings.workflow === value ? 'on' : '', label);
      b.setAttribute('aria-pressed', String(s.settings.workflow === value));
      b.disabled = s.sessionChanging;
      b.onclick = () => { if (s.settings.workflow !== value) this.handlers.changeSetting({ workflow: value }); };
      mode.append(b);
    }
    wrap.append(mode);
    wrap.append(el('p', 'modehint', s.settings.workflow === 'batch'
      ? 'Scan page after page; cards are checked in the background and reviewed at the end.'
      : 'Check each scan right away.'));
    wrap.append(this.gamePicker(s));
    const binders = new Set(pages.map((p) => p.sessionId)).size;
    const t = totals(pages);
    // Installed app: the tab bar has Collection and Settings, so Home hides these (CSS).
    const coll = el('button', 'hbtn tablink');
    coll.innerHTML = `${ICONS.stack}<span>Collection</span><small></small>`;
    // Value first (today's prices; unknown prices are not counted), then what it is made of.
    const worth = t.confirmed ? formatMoney(t.confirmed, t.currency) : null;
    coll.querySelector('small')!.textContent = t.cards ? [worth, plural(t.cards, 'card'), plural(binders, 'binder')].filter(Boolean).join(' · ') : 'Nothing saved yet';
    coll.onclick = () => this.handlers.tab('collection');
    const set = el('button', 'hbtn tablink');
    set.innerHTML = `${ICONS.gear}<span>Settings</span><small>Language, prices, trigger</small>`;
    set.onclick = () => this.handlers.tab('settings');
    wrap.append(coll, set);
    // Binders: start a new one (optional name), or finish the current one. Rename lives in Collection.
    const binder = el('div', 'binder-actions');
    if (this.newBinderOpen) {
      const form = el('form', 'new-session');
      const name = el('input');
      name.type = 'text';
      name.placeholder = 'e.g. Red Binder';
      name.maxLength = 80;
      name.setAttribute('aria-label', 'New binder name (optional)');
      name.value = this.newBinderName;
      name.oninput = () => { this.newBinderName = name.value; };
      const create = el('button', 'ghost', 'Start');
      create.type = 'submit';
      create.disabled = s.sessionChanging || s.cameraOpening;
      form.onsubmit = (e) => { e.preventDefault(); if (create.disabled) return; this.newBinderOpen = false; this.newBinderName = ''; this.handlers.newSession(name.value); };
      form.append(name, create);
      binder.append(form);
      requestAnimationFrame(() => { name.focus({ preventScroll: true }); name.setSelectionRange(name.value.length, name.value.length); });
    } else {
      const open = el('button', 'linkbtn', 'New binder…');
      open.disabled = s.sessionChanging || s.cameraOpening;
      open.onclick = () => { this.newBinderOpen = true; this.rerender(); };
      binder.append(open);
      if (s.scanSession) {
        const finish = el('button', 'linkbtn', 'Finish binder');
        finish.setAttribute('aria-label', `Finish ${s.scanSession.name}`);
        finish.disabled = s.sessionChanging;
        finish.onclick = () => this.handlers.finishSession();
        binder.append(finish);
      }
    }
    wrap.append(binder);
    if (s.install) wrap.append(this.installHint(s.install));
    if (s.error) wrap.append(el('div', 'err', s.error));
    if (s.videos.length && s.runtime.stage === 'ready') {
      const dev = el('div', 'devlinks');
      dev.append(el('span', 'k', 'Test videos (dev):'));
      for (const v of s.videos) {
        const b = el('button', 'linkbtn', v.name);
        b.onclick = () => this.handlers.useVideo(v);
        dev.append(b);
      }
      wrap.append(dev);
    }
    wrap.append(el('p', 'appversion', `Version ${__APP_VERSION__} · bundle ${s.manifest.version.slice(0, 8)}`));
    return wrap;
  }

  /**
   * Which games to recognize (Home and Settings). Cards are only matched within the selected games;
   * at least one stays selected. Toggle tiles with the game's logo: in color with a check when on, grayed when off.
   */
  private gamePicker(s: AppSnapshot): HTMLElement {
    const available = GAME_ORDER.filter((g) => (s.manifest.games ?? ['pokemon', 'onepiece']).includes(g));
    const chosen = s.settings.games.filter((g) => available.includes(g));
    const box = el('div', 'games');
    box.setAttribute('role', 'group');
    box.setAttribute('aria-label', 'Games to recognize');
    const head = el('div', 'gameshead');
    head.append(el('span', '', 'Games'), el('span', 'k', chosen.length === available.length ? 'All' : `${chosen.length} of ${available.length}`));
    const row = el('div', 'gamerow');
    for (const g of available) {
      const on = chosen.includes(g);
      const last = on && chosen.length === 1;
      const b = el('button', `game g-${g}${on ? ' on' : ''}`);
      const logo = s.manifest.logos?.[g];
      if (logo) {
        const img = el('img', logo.monochromeDark ? 'mono' : '');
        img.src = new URL(`bundle/${logo.path}?v=${s.manifest.version}`, document.baseURI).href;
        img.alt = '';
        b.append(img, el('span', 'sr', gameName(g)));
      } else b.append(el('span', '', gameName(g)));
      b.insertAdjacentHTML('beforeend', icon('<path d="M4 9.5 7.3 13 14 5.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>', 14));
      b.setAttribute('aria-pressed', String(on));
      if (last) b.setAttribute('aria-disabled', 'true');
      b.title = last ? 'At least one game stays selected' : on ? `Stop recognizing ${gameName(g)} cards` : `Recognize ${gameName(g)} cards`;
      b.disabled = s.sessionChanging;
      b.onclick = () => {
        if (last) return;
        this.handlers.changeSetting({ games: on ? chosen.filter((x) => x !== g) : [...chosen, g] });
      };
      row.append(b);
    }
    box.append(head, row, el('p', 'modehint', 'Cards are only matched within the selected games.'));
    return box;
  }

  /** Home: install as an app (full screen from the home screen). Hidden once installed or dismissed. */
  private installHint(hint: NonNullable<InstallHint>): HTMLElement {
    const box = el('div', 'install');
    const text = el('div', 'itext');
    text.append(el('b', '', 'Install as app'));
    const how = el('span');
    if (hint === 'ios') how.innerHTML = `Tap Share ${ICONS.share} then <b>Add to Home Screen</b> to open it full screen.`;
    else how.textContent = 'Opens full screen from your home screen.';
    text.append(how);
    box.append(text);
    if (hint === 'prompt') {
      const install = el('button', 'ghost', 'Install');
      install.onclick = () => this.handlers.install();
      box.append(install);
    }
    const close = el('button', 'iclose');
    close.innerHTML = ICONS.close;
    close.setAttribute('aria-label', 'Hide install hint');
    close.onclick = () => this.handlers.dismissInstall();
    box.append(close);
    return box;
  }

  private settingsScreen(s: AppSnapshot): HTMLElement {
    const sheet = el('div', 'screen settings');
    sheet.setAttribute('aria-label', 'Settings');
    sheet.append(el('h1', 'title', 'Settings'));
    const select = <K extends keyof Settings>(parent: HTMLElement, label: string, key: K, options: [Settings[K], string][], current: Settings[K] = s.settings[key],
      apply: (v: Settings[K]) => Partial<Settings> = (v) => ({ [key]: v } as Partial<Settings>)) => {
      const l = el('label', '', label);
      const sel = el('select');
      for (const [v, text] of options) {
        const o = el('option', '', text);
        o.value = String(v);
        o.selected = current === v;
        sel.append(o);
      }
      sel.onchange = () => {
        const raw = sel.value;
        this.handlers.changeSetting(apply(options.find(([o]) => String(o) === raw)![0]));
      };
      l.append(sel);
      parent.append(l);
    };
    sheet.append(this.gamePicker(s));
    select(sheet, 'Card language', 'preferredLanguage', [['en', 'English'], ['de', 'German']]);
    select(sheet, 'Prices', 'priceMarket', [['EUR', 'Cardmarket (€)'], ['USD', 'TCGplayer ($)']]);
    select(sheet, 'Trigger', 'mode', [['auto', 'Auto when steady'], ['manual', 'Manual']], s.settings.mode === 'repeat' ? 'auto' : s.settings.mode);
    select(sheet, 'Capture feedback', 'captureFeedback', [['vibrate', 'Vibrate or click'], ['off', 'Flash only']]);
    if (s.settings.workflow === 'page') select(sheet, 'After a scan', 'reviewMode', [['trust', 'Show the whole page'], ['review', 'Start with the open cards']]);
    select(sheet, 'Theme', 'theme', [['system', 'System'], ['dark', 'Dark'], ['light', 'Light']]);
    const adv = el('details', 'advanced');
    adv.open = this.advancedOpen;
    adv.addEventListener('toggle', () => { this.advancedOpen = adv.open; });
    adv.append(el('summary', '', 'Advanced'));
    select(adv, 'Steady duration', 'dwellMs', [[400, '0.4 s'], [800, '0.8 s'], [1200, '1.2 s'], [2000, '2 s']]);
    select(adv, 'Time to turn the page (batch)', 'batchCooldownMs', [[3000, '3 s'], [5000, '5 s'], [8000, '8 s'], [10000, '10 s']]);
    // Repeat-while-steady (single page only): rescans the same page, replacing its result.
    select(adv, 'Rescan the same page', 'cooldownMs', [[0, 'Off'], [1000, 'Every 1 s'], [3000, 'Every 3 s'], [5000, 'Every 5 s'], [10000, 'Every 10 s']],
      s.settings.mode === 'repeat' ? s.settings.cooldownMs : 0,
      (v) => (v ? { mode: 'repeat', cooldownMs: v } : { mode: s.settings.mode === 'repeat' ? 'auto' : s.settings.mode }));
    select(adv, 'Motion tolerance', 'tolerance', [['sensitive', 'Sensitive'], ['normal', 'Normal'], ['relaxed', 'Relaxed']]);
    if (isIOS()) {
      select(adv, 'Inference (reload to apply)', 'phoneCompute', [['single', 'WASM'], ['detector', 'WebGPU']]);
      adv.append(el('div', 'k', 'WebGPU is a test. If the app crashes with it, it goes back to WASM.'));
    } else select(adv, 'GPU inference (reload to apply)', 'preferWebGPU', [[true, 'WebGPU if available'], [false, 'WASM only']]);
    select(adv, 'Diagnostics', 'diagnostics', [[false, 'Off'], [true, 'On']]);
    select(adv, 'Share scans to improve recognition', 'saveCaptures', [[true, 'On'], [false, 'Off']]);
    select(adv, 'High-resolution photos (experimental): reads small print better, slower', 'photoCapture', [[false, 'Off'], [true, 'On']]);
    adv.append(el('div', 'k', 'When on, photos of scans with cards, your corrections and technical details (speed, errors, type of phone and browser) are sent to the scanner server to improve future versions.'));
    adv.append(el('div', 'k', `Runtime: ${s.runtime.provider ?? s.runtime.detail}${s.runtime.fallbackReason ? ` (${s.runtime.fallbackReason})` : ''} · bundle ${s.manifest.version}`));
    sheet.append(adv);
    return sheet;
  }

  private collectionScreen(s: AppSnapshot, catalog: Catalog): HTMLElement {
    const wrap = el('div', 'screen collection');
    if (s.error) wrap.append(el('p', 'err', s.error));
    const pages = [...s.collection.pages].sort((a, b) => b.savedAt.localeCompare(a.savedAt));
    const money = (v: number, c: string) => formatMoney(v, c);
    const open = s.collection.open ? pages.find((p) => p.key === s.collection.open) : undefined;
    const sc = s.collection.card;
    const cardPage = sc ? pages.find((p) => p.key === sc.pageKey) : undefined;
    const savedCard = cardPage?.cards.find((c) => c.number === sc!.number);
    if (cardPage && savedCard && (open?.key === cardPage.key || !open)) {
      return this.savedCardScreen(s, cardPage, savedCard, catalog, open ? `Page ${cardPage.pageNumber}` : s.collection.view === 'cards' ? 'All cards' : 'Collection');
    }
    const binderName = (id: string) => s.scanSessions.find((x) => x.id === id)?.name ?? 'Binder';
    if (open) {
      const back = el('button', 'back');
      back.innerHTML = ICONS.back + ' Collection';
      back.onclick = () => this.handlers.openSaved(null);
      wrap.append(back, el('h1', 'title', `Page ${open.pageNumber}`),
        el('div', 'sub', `${binderName(open.sessionId)} · ${new Date(open.savedAt).toLocaleDateString()} · ${plural(open.cards.length, 'card')}${open.partial ? ' · partial' : ''}`));
      wrap.append(...this.totalsRow([open], open.key, `page ${open.pageNumber}`));
      const list = el('div', 'clist');
      for (const c of open.cards) {
        list.append(swipeToDelete(this.savedRow(c, `card ${c.number}`, s, () => this.handlers.openSavedCard(open.key, c.number)),
          `Delete card ${c.number}`, () => this.handlers.deleteSavedCard(open.key, c.number)));
      }
      wrap.append(list);
      wrap.append(el('p', 'note', 'Tap a card to check it. Swipe left to delete.'));
      if (open.cards.length) {
        const waiting = open.cards.some((c) => c.state === 'queued');
        const split = el('button', 'ghost split', 'Split into single cards');
        split.disabled = waiting;
        split.onclick = async () => {
          if (await confirmDialog({ title: `Split page ${open.pageNumber}?`, message: `Its ${plural(open.cards.length, 'card')} become single cards of ${binderName(open.sessionId)}. Values and your answers stay. This cannot be undone.`, confirm: 'Split' })) this.handlers.splitSaved(open.key);
        };
        wrap.append(split);
        if (waiting) wrap.append(el('p', 'note', 'Possible once every card of the page is checked.'));
      }
      const del = el('button', 'linkbtn', 'Delete this page');
      del.onclick = async () => {
        if (await confirmDialog({ title: `Delete page ${open.pageNumber}?`, message: `Its ${plural(open.cards.length, 'card')} are removed from the collection.`, confirm: 'Delete page', danger: true })) this.handlers.deleteSaved(open.key);
      };
      wrap.append(del);
      return wrap;
    }
    wrap.append(el('h1', 'title', 'Collection'));
    const transfer = el('div', 'transfer-actions');
    const load = el('button', 'linkbtn', 'Import');
    load.setAttribute('aria-label', 'Import a collection file');
    load.disabled = s.sessionChanging;
    load.onclick = () => this.filePicker().click();
    if (pages.length) {
      const save = el('button', 'linkbtn', 'Export');
      save.setAttribute('aria-label', 'Export the collection as a file');
      save.disabled = s.sessionChanging;
      save.onclick = () => this.handlers.exportCollection();
      transfer.append(save);
    }
    transfer.append(load);
    wrap.append(transfer);
    if (!pages.length && !s.scanSessions.length) {
      wrap.append(el('p', 'note', 'Scanned cards and pages appear here once they are saved. Import restores a collection exported from another browser.'));
      return wrap;
    }
    const all = totals(pages);
    wrap.append(el('div', 'sub', `${plural(all.cards, 'card')} · ${all.identified} identified · ${plural(new Set(pages.map((p) => p.sessionId)).size, 'binder')}`), ...this.totalsRow(pages, 'all', 'the collection'));
    const seg = el('div', 'seg views');
    for (const [view, label] of [['binders', 'Binders'], ['cards', 'All cards']] as const) {
      const b = el('button', s.collection.view === view ? 'on' : '', label);
      b.setAttribute('aria-pressed', String(s.collection.view === view));
      b.onclick = () => this.handlers.collectionView(view);
      seg.append(b);
    }
    wrap.append(seg);
    if (s.collection.view === 'cards') {
      const entries = pages.flatMap((p) => p.cards.map((c) => ({ p, c })));
      const check = entries.filter(({ c }) => savedNeedsUser(c));
      const chips = el('div', 'chips');
      const open = entries.filter(({ c }) => savedValue(c)?.potential);
      for (const [filter, label] of [['all', `All · ${entries.length}`], ['check', `Needs a check · ${check.length}`], ['potential', `Could be worth more · ${open.length}`]] as const) {
        const b = el('button', s.collection.filter === filter ? 'on' : '', label);
        b.setAttribute('aria-pressed', String(s.collection.filter === filter));
        b.onclick = () => this.handlers.collectionView('cards', filter);
        chips.append(b);
      }
      wrap.append(chips);
      const amount = (c: SavedCard) => { const v = savedValue(c); return v ? v.preferred ?? v.high ?? v.low ?? -1 : -1; };
      // Cards with an open version are listed by what they could be worth.
      const by = s.collection.filter === 'all' ? amount : potentialAmount;
      const shown = (s.collection.filter === 'check' ? check : s.collection.filter === 'potential' ? open : entries).sort((a, b) => by(b.c) - by(a.c));
      const list = el('div', 'clist');
      for (const { p, c } of shown) {
        const where = `${binderName(p.sessionId)} · ${isSingle(p) ? `card ${cardNumber(pages, p)}` : `page ${p.pageNumber}`}` + (savedNeedsUser(c) && c.name ? ` · ${savedLabel(c)}` : '');
        list.append(this.savedRow(c, where, s, () => this.handlers.openSavedCard(p.key, c.number)));
      }
      if (!shown.length) list.append(el('p', 'note', 'Nothing needs a check.'));
      wrap.append(list);
    } else {
      const sessions = new Map<string, SavedPage[]>();
      for (const session of [...s.scanSessions].sort((a, b) => b.startedAt.localeCompare(a.startedAt))) sessions.set(session.id, []);
      for (const p of pages) (sessions.get(p.sessionId) ?? sessions.set(p.sessionId, []).get(p.sessionId)!).push(p);
      for (const [id, list] of sessions) {
        const t = totals(list);
        const head = el('div', 'shead session-head');
        const session = s.scanSessions.find((x) => x.id === id);
        const day = new Date(session?.startedAt ?? list[list.length - 1].savedAt);
        const name = session?.name ?? 'Binder';
        const pageCount = list.filter((p) => !isSingle(p)).length, contents = [pageCount ? plural(pageCount, 'page') : '', plural(t.cards, 'card')].filter(Boolean).join(' · ');
        // Name and value on one line, details below, then the binder's actions in one row.
        const summary = el('div', 'session-summary');
        const line = el('div', 'session-line');
        const value = this.valueWithHistory(t, list, id, name, 'cv');
        line.append(el('div', 'sn', name), value.amount);
        summary.append(line, el('div', 'k', `${day.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })} · ${contents}`));
        const actions = el('div', 'session-actions');
        const resume = el('button', 'ghost', 'Continue scanning');
        resume.setAttribute('aria-label', `Continue ${name}`);
        resume.disabled = s.sessionChanging;
        resume.onclick = () => this.handlers.resumeSession(id);
        const rename = el('button', 'linkbtn', 'Rename');
        rename.setAttribute('aria-label', `Rename ${name}`);
        rename.disabled = s.sessionChanging;
        rename.onclick = async () => {
          const next = await promptDialog({ title: 'Rename binder', value: name, label: 'Binder name', confirm: 'Rename' });
          if (next !== null) this.handlers.renameSession(id, next);
        };
        const del = el('button', 'linkbtn danger', 'Delete');
        del.setAttribute('aria-label', `Delete ${name}`);
        del.disabled = s.sessionChanging;
        del.onclick = async () => {
          if (await confirmDialog({ title: `Delete “${name}”?`, message: `Its ${contents} are removed from this browser. This cannot be undone.`, confirm: 'Delete binder', danger: true })) this.handlers.deleteSession(id);
        };
        actions.append(resume, rename, del);
        head.append(summary, value.history, actions);
        wrap.append(head);
        for (const p of list) {
          if (isSingle(p) && p.cards.length) {
            const c = p.cards[0], n = cardNumber(pages, p);
            wrap.append(swipeToDelete(this.savedRow(c, `card ${n}`, s, () => this.handlers.openSavedCard(p.key, c.number)), `Delete card ${n}`, () => this.handlers.deleteSaved(p.key)));
            continue;
          }
          const b = el('button', 'prow');
          const thumbs = el('div', 'pthumbs');
          for (const c of p.cards.slice(0, 6)) {
            if (c.thumb) { const img = el('img'); img.src = c.thumb; img.alt = ''; thumbs.append(img); }
          }
          const pt = totals([p]);
          const info = el('div', 'ci');
          info.append(el('div', 'cn2', `Page ${p.pageNumber}`), el('div', 'k', `${plural(p.cards.length, 'card')}${p.partial ? ' · partial' : ''}`));
          b.append(thumbs, info, el('div', 'cv', pt.confirmed ? money(pt.confirmed, pt.currency) : '—'));
          b.onclick = () => this.handlers.openSaved(p.key);
          wrap.append(swipeToDelete(b, `Delete page ${p.pageNumber}`, () => this.handlers.deleteSaved(p.key)));
        }
      }
      wrap.append(el('p', 'note', 'Swipe a card or page left to delete it.'));
    }
    wrap.append(el('p', 'note', `Prices: ${s.priceDescription}. ≈ is converted from the other market. “Still to check” is the highest plausible price of cards whose version is open. Unknown prices are never counted as zero. Tap a total to see its history.`));
    return wrap;
  }

  /** One saved card as a list row: thumbnail, name, where/what, value (with the change since the scan). */
  private savedRow(c: SavedCard, detail: string, s: AppSnapshot, onOpen: () => void): HTMLElement {
    const row = el('button', 'crow2');
    row.setAttribute('aria-label', `${c.name ?? savedLabel(c)}, ${detail}. Open to check`);
    if (c.thumb) { const img = el('img'); img.src = c.thumb; img.alt = ''; row.append(img); } else row.append(el('div', 'ph'));
    const info = el('div', 'ci');
    const needs = savedNeedsUser(c);
    const k = el('div', `k${c.state === 'needs-attention' ? ' attn' : ''}`);
    k.innerHTML = needs ? (c.state === 'needs-attention' ? ICONS.att : ICONS.cue) + ' ' : '';
    k.append([c.cardId, detail, c.checkedByUser ? 'checked by you' : ''].filter(Boolean).join(' · '));
    info.append(el('div', 'cn2', c.name ?? savedLabel(c)), k);
    row.append(info);
    const v = savedValue(c);
    const cv = el('div', 'cv', !v ? (c.identity ? 'unknown' : '—') : v.preferred !== null ? formatQuote({ amount: v.preferred, currency: v.currency, high: v.upTo, converted: v.converted }) + (v.cue ? ' *' : '')
      : v.cheapest != null ? `from ${formatMoney(v.cheapest, v.currency)}` : 'unknown');
    if (v?.potential) cv.append(el('div', 'k', `up to ${formatMoney(v.potential.amount, v.currency, v.potential.converted)}`));
    // Scan-time value as history, in today's currency (exchange rate of the snapshot).
    const then = v && c.current ? scanAmountIn(c.value, v.currency, s.collection.usdToEur) : null;
    if (then !== null && v?.preferred != null && !v.upTo && Math.abs(then - v.preferred) >= 0.01) {
      const d = v.preferred - then;
      cv.append(el('div', 'k', `${d > 0 ? '+' : '−'}${formatMoney(Math.abs(d), v.currency)} since scan`));
    }
    row.append(cv);
    row.onclick = onOpen;
    return row;
  }

  /** One saved card: its crop, current match and value; check again, pick another card, or search the catalog. */
  private savedCardScreen(s: AppSnapshot, page: SavedPage, saved: SavedPage['cards'][number], catalog: Catalog, backLabel: string): HTMLElement {
    const sc = s.collection.card!;
    const wrap = el('div', 'screen collection savedcard');
    const back = el('button', 'back');
    back.innerHTML = ICONS.back + ' ';
    back.append(backLabel);
    back.onclick = () => this.handlers.openSavedCard(page.key, null);
    wrap.append(back);
    const top = el('div', 'sctop');
    const image = el('div', 'scimg');
    image.append(el('div', 'k', 'Your scan'));
    if (sc.image) image.append(this.scanButton(cropCanvas(sc.image, sc.image.width, sc.image.height, 'single')));
    else if (saved.thumb) { const img = el('img', 'single'); img.src = saved.thumb; img.alt = ''; image.append(img); }
    else image.append(el('div', 'ph single', 'No image'));
    top.append(image);
    const current = saved.identity ? catalog.get(saved.identity) : undefined;
    const pick = sc.pick ? catalog.get(sc.pick) : undefined;
    const side = el('div', 'scside');
    if (pick) side.append(el('div', 'k', 'Compare'), this.refImage(pick, 'single'));
    else if (current) side.append(el('div', 'k', 'Catalog'), this.refImage(current, 'single'));
    top.append(side);
    wrap.append(top);

    const subject = pick ?? current;
    const name = el('div', 'vname', subject?.name ?? (saved.state === 'not-in-catalog' ? 'Not in the catalog' : 'Not identified'));
    if (subject) name.append(el('span', 'vid', subject.cardId));
    wrap.append(name);
    if (pick) {
      const row = el('div', 'actions');
      const use = el('button', 'primary', 'Use this card');
      use.onclick = () => this.handlers.savedChoose(pick.id, false);
      const cancel = el('button', 'ghost', 'Back');
      cancel.onclick = () => this.handlers.savedPick(null);
      row.append(use, cancel);
      wrap.append(row);
    } else {
      wrap.append(el('div', 'k', [isSingle(page) ? `Card ${cardNumber(s.collection.pages, page)}` : `Page ${page.pageNumber} · card ${saved.number}`, saved.checkedByUser ? 'checked by you' : saved.identity ? 'matched by the scanner' : savedLabel(saved),
        saved.languageAssumed ? `${languageName(s.settings.preferredLanguage)} assumed` : ''].filter(Boolean).join(' · ')));
      const read = readingText(saved.reading);
      if (read) wrap.append(el('div', 'k', read));
      const v = savedValue(saved);
      if (v?.preferred != null) {
        wrap.append(el('div', 'big', formatQuote({ amount: v.preferred, currency: v.currency, high: v.upTo, converted: v.converted })));
        const doubt = doubtText({ high: v.upTo, unverified: v.unverified });
        if (doubt) wrap.append(el('div', 'potential', doubt));
        const trend = trendText(v.preferred, v.avg7, v.currency);
        if (trend) wrap.append(el('div', 'k', trend));
        const basis = priceBasisText(saved.reading, v.finishes ?? [], { currency: v.currency, converted: !!v.converted });
        if (basis) wrap.append(el('div', 'k', basis));
      } else if (v?.cheapest != null) {
        wrap.append(el('div', 'big', `from ${formatMoney(v.cheapest, v.currency)}`), el('div', 'k', 'Cheapest version, until the printing is known'));
      }
      if (v?.potential) wrap.append(el('div', 'potential', potentialText(v.potential, v.currency, catalog, pricedId(saved))));
      if (v?.drop) wrap.append(el('div', 'potential', dropText(v.drop, v.currency)));
      if (v?.finishes?.length) wrap.append(finishPicker(v.finishes, savedFinish(saved), (f) => this.handlers.savedChooseFinish(f)));
      const shownFinish = savedFinish(saved);
      if (this.closeUpHelps(saved, current, catalog)) wrap.append(...this.closeUpButton(sc.closeUp));
      else if (sc.closeUp === 'read') wrap.append(el('div', 'k', 'Close-up read.'));
      const priced = shownFinish && shownFinish !== v?.finishes?.[0] ? null : pricedId(saved);
      if (priced) wrap.append(priceHistoryBlock(priced, this.handlers.priceHistory));
      // Versions of the current artwork: one tap (or pick) confirms the exact version.
      const family = current ? catalog.family(current.id) : [];
      if (family.some(isArtwork)) wrap.append(printingPicker(versionsOf(family), saved.identity, (id) => this.handlers.savedChoose(id, true)));
      else if (family.length > 1) {
        const chips = el('div', 'chips');
        for (const ver of family) {
          const on = saved.identity === ver.id && !saved.languageAssumed;
          const b = el('button', on ? 'on' : '', languageName(ver.language));
          b.setAttribute('aria-pressed', String(on));
          b.onclick = () => this.handlers.savedChoose(ver.id, true);
          chips.append(b);
        }
        wrap.append(chips);
      }
    }

    // Closest matches from searching again with the current bundle.
    const game = this.binderGame(s, page.sessionId, catalog);
    const cands = el('div', 'cands');
    if (sc.status === 'loading' || sc.status === 'checking') {
      const w = el('div', 'wait');
      w.append(el('span', 'spin'), document.createTextNode('Checking this card again…'));
      cands.append(w);
    } else if (sc.status === 'no-crop') {
      cands.append(el('div', 'k', 'Saved before full crops were kept, so it cannot be checked again. Search the catalog below.'));
    } else if (sc.status === 'failed') {
      cands.append(el('div', 'k', 'Checking again failed. Search the catalog below.'));
    } else if (sc.hits) {
      cands.append(el('div', 'k', 'Closest matches · tap to compare'));
      cands.append(this.cardRow(candidates(sc.hits, catalog, s.settings.preferredLanguage, 8, game).map((c) => c.card), sc.pick, saved.identity,
        (id) => this.handlers.savedPick(sc.pick === id ? null : id), s));
    }
    wrap.append(cands);

    // Manual search when the right card is not among the matches.
    const search = el('div', 'cands');
    search.append(el('div', 'k', 'Not there? Search by name or number'));
    search.append(this.searchField(sc.query, (q) => this.handlers.savedSearch(q)));
    if (sc.query.trim().length >= 2) {
      search.append(sc.results.length ? this.cardRow(sc.results, sc.pick, saved.identity, (id) => this.handlers.savedPick(sc.pick === id ? null : id), s)
        : el('div', 'k', 'No catalog entries found.'));
    }
    wrap.append(search);

    const foot = el('div', 'actions');
    const none = el('button', 'linkbtn', 'Not in the catalog');
    none.onclick = () => this.handlers.savedChoose(null, false);
    const del = el('button', 'linkbtn danger', 'Delete card');
    del.onclick = async () => {
      if (await confirmDialog({ title: 'Delete this card?', message: 'It is removed from the collection.', confirm: 'Delete card', danger: true })) this.handlers.deleteSavedCard(page.key, saved.number);
    };
    foot.append(none, del);
    wrap.append(foot);
    return wrap;
  }

  /** Batch review: the cards that need the user first, then every page of the batch. */
  private batchScreen(s: AppSnapshot, catalog: Catalog): HTMLElement {
    const b = s.batch;
    const keys = b?.active?.pageKeys ?? [];
    const byKey = new Map(s.collection.pages.map((p) => [p.key, p]));
    const pages = keys.map((k) => byKey.get(k)).filter((p): p is SavedPage => !!p);
    const sc = s.collection.card;
    const open = sc ? pages.find((p) => p.key === sc.pageKey) : undefined;
    const saved = open?.cards.find((c) => c.number === sc!.number);
    if (open && saved) return this.savedCardScreen(s, open, saved, catalog, 'Batch review');
    const wrap = el('div', 'screen collection batchrev');
    const back = el('button', 'back');
    back.innerHTML = ICONS.back + ' Scanner';
    back.onclick = () => this.handlers.scanMore();
    wrap.append(back, el('h1', 'title', 'Batch review'));
    const cards = pages.flatMap((p) => p.cards.map((c) => ({ p, c })));
    const identified = cards.filter(({ c }) => c.identity).length;
    wrap.append(el('div', 'sub', `${plural(pages.length, 'page')} · ${plural(cards.length, 'card')} · ${identified} identified`));
    if (b && b.waiting) {
      const w = el('div', 'wait');
      const working = !!b.running && !b.paused && !b.stalled;
      if (working) w.append(el('span', 'spin'));
      w.append(document.createTextNode(b.stalled ? `Checking stopped: ${b.stalled}. Reload to continue; nothing is lost.`
        : `${plural(b.waiting, 'card')} still being checked${working ? '' : ' (paused)'}. Results appear here as they finish.`));
      wrap.append(w);
    }
    if (b?.duplicate) {
      const held = el('div', 'held');
      held.append(el('div', '', `Possible repeat of page ${b.duplicate.matchedPageNumber} (${plural(b.duplicate.cards, 'card')}), not saved yet. Keep or dismiss it before finishing.`));
      const row = el('div', 'heldactions');
      const keep = el('button', 'ghost', 'Keep anyway');
      keep.disabled = b.capturing || s.sessionChanging;
      keep.onclick = () => this.handlers.keepDuplicate();
      const discard = el('button', 'linkbtn', 'Dismiss');
      discard.disabled = b.capturing;
      discard.onclick = () => this.handlers.discardDuplicate();
      row.append(keep, discard);
      held.append(row);
      wrap.append(held);
    }
    const need = needsUserFirst(pages).map(({ page: p, card: c }) => ({ p, c }));
    const head = (text: string) => { const h = el('div', 'shead'); h.append(el('div', 'sn', text)); return h; };
    wrap.append(head(`Needs you · ${need.length}`));
    if (need.length) {
      const list = el('div', 'clist');
      for (const { p, c } of need) list.append(this.savedRow(c, `page ${p.pageNumber} · card ${c.number}`, s, () => this.handlers.openSavedCard(p.key, c.number)));
      wrap.append(list);
    } else {
      wrap.append(el('p', 'note', b?.waiting ? 'Nothing so far. Cards that need you appear here while the rest is checked.' : 'Nothing needs you: every card was matched.'));
    }
    wrap.append(head('Pages'));
    for (const p of pages) {
      const waiting = p.cards.filter((c) => c.state === 'queued').length;
      const box = el('div', 'bpage');
      box.append(el('div', 'k', `Page ${p.pageNumber} · ${plural(p.cards.length, 'card')}${waiting ? ` · ${waiting} waiting` : p.partial ? ' · partial' : ''}`));
      const thumbs = el('div', 'bthumbs');
      for (const c of p.cards) {
        const t = el('button', `bthumb st-${c.state}${savedNeedsUser(c) ? ' need' : ''}`);
        t.setAttribute('aria-label', `Page ${p.pageNumber}, card ${c.number}: ${savedLabel(c)}`);
        if (c.thumb) { const img = el('img'); img.src = c.thumb; img.alt = ''; t.append(img); }
        t.onclick = () => this.handlers.openSavedCard(p.key, c.number);
        thumbs.append(t);
      }
      box.append(thumbs);
      wrap.append(box);
    }
    const foot = el('div', 'actions bfoot');
    const more = el('button', 'ghost', 'Scan more');
    more.onclick = () => this.handlers.scanMore();
    const done = el('button', 'primary', 'Done');
    done.disabled = !!b?.capturing || !!b?.duplicate || s.sessionChanging;
    done.onclick = () => this.handlers.doneBatch();
    foot.append(more, done);
    wrap.append(foot);
    wrap.append(el('p', 'note', 'Every page is already in the Collection. Cards still waiting keep being checked there.'));
    return wrap;
  }

  /** The set code or edition of a Yu-Gi-Oh! card is still open and a sharper picture could show it. */
  private closeUpHelps(saved: SavedCard, current: CatalogCard | undefined, catalog: Catalog): boolean {
    if (!current) return saved.state === 'needs-attention' && !!saved.hits?.length && catalog.get(saved.hits[0].identity)?.game === 'yugioh';
    if (!catalog.family(current.id).some(isArtwork)) return false;
    return (isArtwork(current) && !saved.reading?.code) || (!!savedValue(saved)?.finishes?.length && !savedFinish(saved));
  }

  private closeUpButton(state: 'reading' | 'read' | 'unread' | undefined): HTMLElement[] {
    if (state === 'reading') {
      const w = el('div', 'wait');
      w.append(el('span', 'spin'), document.createTextNode('Reading the close-up…'));
      return [w];
    }
    const input = el('input');
    input.type = 'file';
    input.accept = 'image/*';
    input.setAttribute('capture', 'environment');
    input.setAttribute('aria-label', 'Close-up photo');
    input.hidden = true;
    input.onchange = () => { const f = input.files?.[0]; if (f) this.handlers.savedCloseUp(f); };
    const button = el('button', 'ghost', state ? 'Take another close-up' : 'Take a close-up');
    button.onclick = () => input.click();
    const row = el('div', 'actions');
    row.append(button, input);
    return [el('div', 'k', state === 'unread' ? 'The set code was not readable or belongs to another card. Hold closer and tilt the card until the glare is gone.'
      : state === 'read' ? 'Set code read, the edition is still open.' : 'Fill the picture with the whole card, without glare, to read its set code and edition.'), row];
  }

  /** Catalog cards to tap: image, name and number. */
  private cardRow(cards: CatalogCard[], pick: string | null, currentId: string | null, onPick: (id: string) => void, s: AppSnapshot): HTMLElement {
    const row = el('div', 'crow');
    for (const c of cards) {
      const current = currentId !== null && c.id === currentId;
      const t = el('button', `cand${pick === c.id ? ' on' : ''}${current ? ' cur' : ''}`);
      t.setAttribute('aria-label', `Compare with ${c.name} ${c.cardId}${current ? ' (current)' : ''}`);
      t.append(this.refImage(c), el('div', 'cn', c.name), el('div', 'k', c.cardId + (s.settings.diagnostics ? ` · ${c.language}` : '')));
      t.onclick = () => onPick(c.id);
      row.append(t);
    }
    return row;
  }

  /** One persistent input, so typing survives redraws (focus and caret stay). */
  private searchInput: HTMLInputElement | null = null;

  private searchField(value: string, onInput: (query: string) => void): HTMLInputElement {
    if (!this.searchInput) {
      const input = el('input', 'search');
      input.type = 'search';
      input.placeholder = 'e.g. Nami, OP01-016, sv03 224';
      input.autocomplete = 'off';
      input.setAttribute('aria-label', 'Search the catalog by name or card number');
      this.searchInput = input;
    }
    const input = this.searchInput;
    input.oninput = () => onInput(input.value);
    if (input.value !== value) input.value = value;
    return input;
  }

  /** Totals of saved pages, and the slot below them for the history of their value. */
  private totalsRow(pages: readonly SavedPage[], scope: string, name: string): HTMLElement[] {
    const t = totals(pages);
    const tot = el('div', 'tot');
    const cell = (label: string, value: HTMLElement) => { const d = el('div'); d.append(el('div', 'k', label), value); return d; };
    const value = this.valueWithHistory(t, pages, scope, name, 'tv');
    tot.append(cell('Value', value.amount),
      cell('Still to check', el('div', 'tv', t.provisionalHigh || t.provisionalOpen ? `up to ${t.provisionalOpen ? '?' : formatMoney(t.provisionalHigh, t.currency)}` : '—')),
      cell('No price', el('div', 'tv', String(t.unpriced))));
    return [tot, value.history];
  }

  /** The confirmed value as a button that opens its history in `history`; plain text while there is no value. */
  private valueWithHistory(t: Totals, pages: readonly SavedPage[], scope: string, name: string, cls: string): { amount: HTMLElement; history: HTMLElement } {
    const history = el('div', 'valuehistory');
    if (!t.confirmed) return { amount: el('div', cls, '—'), history };
    const worth = formatMoney(t.confirmed, t.currency);
    const amount = el('button', `${cls} valuebtn`, worth);
    amount.insertAdjacentHTML('beforeend', ICONS.trend);
    amount.setAttribute('aria-label', `Value of ${name}: ${worth}. Price history`);
    const show = () => {
      const open = this.openValues.has(scope);
      amount.setAttribute('aria-expanded', String(open));
      history.replaceChildren(...(open ? [valueHistoryBlock(t.currency, () => this.handlers.valueHistory(holdings(pages)))] : []));
    };
    amount.onclick = () => { if (!this.openValues.delete(scope)) this.openValues.add(scope); show(); };
    show();
    return { amount, history };
  }

  private screenId = '';
  private refImages = new Map<string, { img: HTMLImageElement; build: number }>();
  private build = 0;

  private picker: HTMLInputElement | null = null;

  /** One file input outside the rendered tree: a re-render while the picker is open must not drop the choice. */
  private filePicker(): HTMLInputElement {
    if (this.picker) return this.picker;
    const picker = el('input');
    picker.type = 'file';
    picker.accept = '.json,application/json';
    picker.hidden = true;
    picker.onchange = () => { const file = picker.files?.[0]; picker.value = ''; if (file) this.handlers.importCollection(file); };
    document.body.append(picker);
    return (this.picker = picker);
  }

  private refImage(card: CatalogCard | undefined, cls = ''): HTMLElement {
    if (!card?.ref) return el('div', `ph ${cls}`, 'No reference image');
    // Reuse loaded images: a fresh <img> per render flashes empty until it decodes again.
    const key = `${card.ref}|${cls}`;
    const cached = this.refImages.get(key);
    if (cached) {
      // Each node can sit in one place: a second use within the same build gets a copy.
      if (cached.build === this.build) return cached.img.cloneNode(true) as HTMLElement;
      cached.build = this.build;
      return cached.img;
    }
    if (this.refImages.size > 80) this.refImages.delete(this.refImages.keys().next().value!);
    const img = el('img', cls);
    this.refImages.set(key, { img, build: this.build });
    img.alt = `Catalog image of ${card.name}`;
    img.loading = 'lazy';
    img.decoding = 'async';
    img.src = `refs/${card.ref}`;
    img.onerror = () => { this.refImages.delete(key); img.replaceWith(el('div', `ph ${cls}`, 'Reference image not available here')); };
    return img;
  }

  /** The card's region in the captured photo, with its detected outline. */
  private photoCanvas(card: CardInstance, s: AppSnapshot): HTMLCanvasElement {
    const c = el('canvas', 'photo');
    const bmp = this.stillBitmap, size = s.page.captureSize;
    if (!bmp || !size) return c;
    const k = bmp.width / size.width;
    const xs = card.quad.map((p) => p[0] * k), ys = card.quad.map((p) => p[1] * k);
    const w = Math.max(...xs) - Math.min(...xs), h = Math.max(...ys) - Math.min(...ys);
    const pad = 0.35 * Math.max(w, h);
    const x0 = Math.max(0, Math.min(...xs) - pad), y0 = Math.max(0, Math.min(...ys) - pad);
    const x1 = Math.min(bmp.width, Math.max(...xs) + pad), y1 = Math.min(bmp.height, Math.max(...ys) + pad);
    const scale = Math.min(3, 1200 / Math.max(x1 - x0, y1 - y0));
    c.width = Math.round((x1 - x0) * scale);
    c.height = Math.round((y1 - y0) * scale);
    const ctx = c.getContext('2d')!;
    ctx.drawImage(bmp, x0, y0, x1 - x0, y1 - y0, 0, 0, c.width, c.height);
    ctx.strokeStyle = '#EDE9E3';
    ctx.lineWidth = Math.max(2, c.width / 300);
    ctx.beginPath();
    card.quad.forEach((p, i) => {
      const x = (p[0] * k - x0) * scale, y = (p[1] * k - y0) * scale;
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
    return c;
  }

  /** Header of the review screens: X at the left, what is shown in the middle, scan again and drop at the right. */
  private reviewHead(title: string, sub: string, close: string, onClose: () => void, rescan: boolean, drop: boolean, disabled = false): HTMLElement {
    const head = el('div', `vhead${drop ? ' two' : ''}`), side = el('div', 'vside');
    const x = el('button', 'vbtn');
    x.innerHTML = ICONS.x;
    x.setAttribute('aria-label', close);
    x.onclick = onClose;
    const name = el('div', 'vtitle');
    name.append(el('b', '', title), el('small', '', sub));
    head.append(x, name);
    if (rescan) {
      const again = el('button', 'vbtn');
      again.innerHTML = ICONS.rescan;
      again.setAttribute('aria-label', 'Scan again');
      again.disabled = disabled;
      again.onclick = () => this.handlers.rescan();
      side.append(again);
    }
    if (drop) {
      const bin = el('button', 'vbtn');
      bin.innerHTML = ICONS.trash;
      bin.setAttribute('aria-label', 'Drop this scan');
      bin.disabled = disabled;
      bin.onclick = () => this.handlers.drop();
      side.append(bin);
    }
    head.append(side);
    return head;
  }

  /** The user's picture of a card; tapping it opens the zoom. */
  private scanButton(image: HTMLElement): HTMLElement {
    const b = el('button', 'scanbtn');
    b.setAttribute('aria-label', 'Enlarge your scan');
    b.append(image);
    b.insertAdjacentHTML('beforeend', `<span class="mag">${ICONS.magnifier}</span>`);
    b.onclick = () => this.handlers.zoom(true);
    return b;
  }

  /** View state of the open card: the line being changed and the section opened below the lines. */
  private cardView: { id: string; focus: FactKey | null; section: 'other' | 'photo' | 'price' | null } = { id: '', focus: null, section: null };

  /** One card after a scan: what was read, what it is worth, and the questions that are left, one at a time. */
  private cardReview(card: CardInstance, s: AppSnapshot, catalog: Catalog): HTMLElement {
    this.build++;
    if (this.cardView.id !== card.id) this.cardView = { id: card.id, focus: null, section: null };
    const ui = this.cardView, page = s.page, single = page.instances.length === 1;
    const status = reviewStatus(card, catalog), list = cardChecklist(card, catalog);
    const m = card.state === 'confirmed' && card.decision?.kind === 'matched' ? card.decision : null;
    const shown = m ? displayCard(m, catalog) : undefined;
    const settled = card.state !== 'queued' && card.state !== 'recognizing' && card.state !== 'verifying';
    const unresolved = card.state === 'needs-attention' || card.state === 'skipped';
    const found = settled && card.hits ? candidates(card.hits, catalog, s.settings.preferredLanguage, 6, this.scannerGame(s, catalog)) : [];
    const searched: Candidate[] = s.viewerSearch.results.map((c) => ({ family: c.family, card: c, versions: catalog.family(c.id), score: NaN }));
    const comparing = s.compare ? found.find((c) => c.family === s.compare) ?? searched.find((c) => c.family === s.compare) : undefined;
    if (ui.focus && !list?.facts.some((f) => f.key === ui.focus && f.choices.length > 1)) ui.focus = null;
    const current = comparing ? null : ui.focus ?? list?.ask[0] ?? null;

    const wrap = el('div', 'viewer');
    wrap.setAttribute('role', 'dialog');
    const title = single ? this.captureName(s) : `Card ${card.number} of ${page.instances.length}`;
    wrap.setAttribute('aria-label', title);
    wrap.append(this.reviewHead(title, single ? s.scanSession?.name ?? '' : this.captureName(s), single ? 'Close' : 'Close, back to the page',
      () => this.handlers.select(null), single, single, s.sessionChanging));
    if (s.check && s.check.length > 1) wrap.append(this.jumpRow(s, catalog, card.id));

    const body = el('div', 'vbody');
    const image = s.detail ?? s.bigCrop ?? card.crop;
    if (comparing) body.append(...this.comparison(card, s, comparing));
    else {
      const top = el('div', `cardtop${unresolved || !settled || card.state === 'back' ? ' alone' : ''}`);
      const scan = el('div', 'shot');
      const small = s.bigCrop ?? card.crop;
      scan.append(small ? this.scanButton(cropCanvas(small, 130, 182)) : el('div', 'ph', 'No picture yet'), el('small', '', 'Your scan'));
      top.append(scan);
      if (shown) {
        const ref = el('div', 'shot cat');
        ref.append(this.refImage(shown), el('small', '', 'Catalog'));
        top.append(ref);
      }
      top.append(this.statusMark(card, status, list, ui.focus), this.nameAndPrice(card, list, shown));
      body.append(top);
      if (list) body.append(this.factLines(card, list, current, image));
      else if (unresolved) body.append(el('p', 'vhint', this.hint(card, catalog)));
      else if (card.state === 'back') body.append(el('p', 'vhint', 'The back of a card is not counted or saved. If this is the front, pick the card below.'));
    }

    // Everything that is not needed to answer stays closed, except picking the card when there is no match.
    const pick = comparing || unresolved || card.state === 'back';
    if (settled && !comparing) {
      const links = el('div', 'vlinks');
      for (const [key, label] of [['other', 'Not this card?'], ['photo', 'Show in photo'], ['price', 'Price details']] as const) {
        if (pick && key !== 'photo') continue;
        const b = el('button', 'linkbtn', label);
        b.setAttribute('aria-expanded', String(ui.section === key));
        b.onclick = () => {
          ui.section = ui.section === key ? null : key;
          this.rerender();
          if (ui.section) this.layer.querySelector('.vlinks')?.nextElementSibling?.scrollIntoView({ block: 'nearest' });
        };
        links.append(b);
      }
      body.append(links);
    }
    if (!comparing && ui.section === 'photo') { const p = el('div', 'vimg'); p.append(this.photoCanvas(card, s)); body.append(p); }
    if (pick || (settled && ui.section === 'other')) body.append(...this.otherCards(card, s, found, searched, comparing?.family ?? null));
    else if (ui.section === 'price' && m) body.append(this.priceDetails(card, m));
    if (s.settings.diagnostics && card.decision?.top) body.append(this.diagnostics(card, shown));
    wrap.append(body, this.reviewActions(card, s, catalog, list, current, comparing?.card ?? null, settled));

    // Swipe between cards; arrow keys and Escape on desktop.
    let x0: number | null = null;
    body.addEventListener('touchstart', (e) => { x0 = (e.target as HTMLElement).closest('.crow, .phplot') ? null : e.touches[0].clientX; }, { passive: true });
    body.addEventListener('touchend', (e) => {
      const dx = x0 === null ? 0 : e.changedTouches[0].clientX - x0;
      x0 = null;
      if (Math.abs(dx) > 70) this.handlers.step(dx < 0 ? 1 : -1);
    });
    wrap.tabIndex = -1;
    wrap.addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === 'ArrowRight') this.handlers.step(1);
      else if (e.key === 'ArrowLeft') this.handlers.step(-1);
      else if (e.key === 'Escape') this.handlers.select(null);
    });
    requestAnimationFrame(() => { if (!this.zoom && !wrap.contains(document.activeElement)) wrap.focus({ preventScroll: true }); });
    return wrap;
  }

  /** The cards of a page that need the user: where you are and what is done. */
  private jumpRow(s: AppSnapshot, catalog: Catalog, open: string): HTMLElement {
    const row = el('div', 'jumps');
    for (const id of s.check!) {
      const card = s.page.instances.find((i) => i.id === id);
      if (!card) continue;
      const done = reviewStatus(card, catalog) === 'done';
      const b = el('button', id === open ? 'on' : '');
      b.innerHTML = mark(done ? 'ok' : 'ask', 17);
      b.append(el('span', '', `Card ${card.number}`));
      b.setAttribute('aria-label', `Card ${card.number}, ${stateLabel(card, catalog)}`);
      if (id === open) b.setAttribute('aria-current', 'true');
      b.onclick = () => this.handlers.select(id);
      row.append(b);
    }
    requestAnimationFrame(() => row.querySelector('.on')?.scrollIntoView({ block: 'nearest', inline: 'nearest' }));
    return row;
  }

  private statusMark(card: CardInstance, status: ReviewStatus, list: Checklist | null, focus: FactKey | null): HTMLElement {
    const asked = list?.ask.length ?? 0;
    const [kind, text] = card.valueState === 'loading' && !card.quotes ? ['wait', 'Loading prices'] as const
      : status === 'working' ? ['wait', card.state === 'queued' ? 'Waiting to be checked' : 'Checking the card'] as const
        : status === 'back' ? ['none', 'Card back, not counted'] as const
          : card.state === 'needs-attention' ? ['ask', 'Which card is it?'] as const
            : asked ? ['ask', `${plural(asked, 'question')} for you`] as const
              : focus ? ['ask', 'Change your answer'] as const
                : status === 'kept' ? ['ask', card.state === 'skipped' && card.userChoice ? 'Not in the catalog' : 'Kept open'] as const
                  : ['ok', 'All set'] as const;
    const d = el('div', `cstat ${kind}`);
    d.setAttribute('role', 'status');
    if (kind === 'wait') d.append(el('span', 'spin')); else d.innerHTML = mark(kind, 32);
    d.append(el('span', '', text));
    return d;
  }

  private nameAndPrice(card: CardInstance, list: Checklist | null, shown: CatalogCard | undefined): HTMLElement {
    const d = el('div', 'cname');
    if (!shown || !list) {
      d.append(el('div', 'cn1', card.state === 'back' ? 'Card back' : card.state === 'needs-attention' || card.state === 'skipped' ? 'Not identified' : 'Checking…'));
      return d;
    }
    const name = el('div', 'cn1', shown.name);
    // The printed number alone does not name the set.
    if (shown.game !== 'yugioh' && shown.number) name.append(el('span', 'vid', shown.cardId));
    d.append(name, el('div', 'cprice', card.valueState === 'failed' ? 'No price: lookup failed' : !card.quotes ? '…' : this.rangeText(list)));
    const doubt = card.value?.preferred && doubtText(card.value.preferred);
    if (doubt) d.append(el('div', 'cdoubt', doubt));
    return d;
  }

  /** "€3.83", or "€3.83 to €94" while the version is open. */
  private rangeText(list: Checklist): string {
    if (list.low === null || !list.currency) return 'No price known';
    const low = formatMoney(list.low, list.currency, list.converted);
    return list.high === list.low ? low : `${low} to ${formatMoney(list.high!, list.currency)}`;
  }

  /** One line per fact; the question being asked is open, with its answers. */
  private factLines(card: CardInstance, list: Checklist, current: FactKey | null, image: ImageBitmap | null): HTMLElement {
    const box = el('div', 'facts');
    const language = list.facts.find((f) => f.key === 'language'), code = list.facts.find((f) => f.key === 'code');
    // On short screens a read set code and its language share a line.
    const merged = !!language && code?.state === 'sure' && language.state === 'sure' && current !== 'language' && current !== 'code';
    if (merged) box.classList.add('merge');
    for (const f of list.facts) box.append(f.key === current ? this.questionPanel(card, f, image) : this.factLine(f, list, image, f.key === 'code' && merged ? language.text : null));
    return box;
  }

  private factLine(f: Fact, list: Checklist, image: ImageBitmap | null, language: string | null): HTMLElement {
    const picture = f.spot && f.state === 'sure' && f.key === 'code' && !f.answered && image ? spotCanvas(image, surroundings(f.spot, 1.2, 0.38), 'snip') : null;
    const change = f.choices.length > 1;
    const row = el(picture || change ? 'button' : 'div', `fact ${f.state} f-${f.key}`);
    row.innerHTML = mark(f.state === 'sure' ? 'ok' : f.state === 'open' ? 'ask' : f.state === 'assumed' ? 'assumed' : 'none');
    row.append(el('span', 'fl', f.label), el('b', f.key === 'code' ? 'mono' : '', f.text));
    if (language) row.append(el('b', 'flang', language));
    if (picture) {
      row.append(picture);
      row.setAttribute('aria-label', `${f.label} ${f.text}. Enlarge your scan`);
      row.onclick = () => this.handlers.zoom(true);
      return row;
    }
    const waiting = f.state === 'open' && list.ask.includes(f.key);
    const side = el('span', 'fnote', f.state === 'open' ? (waiting ? 'comes next' : 'Answer') : f.note ?? '');
    if (change && f.state !== 'open') side.append(el('u', '', f.state === 'unknown' ? 'Choose' : 'Change'));
    row.append(side);
    if (change) row.onclick = () => { this.cardView.focus = f.key; this.rerender(); };
    return row;
  }

  private questionPanel(card: CardInstance, f: Fact, image: ImageBitmap | null): HTMLElement {
    const box = el('div', 'qbox');
    box.setAttribute('role', 'group');
    box.setAttribute('aria-label', f.question);
    const q = el('h3');
    q.innerHTML = mark('ask', 24);
    q.append(el('span', '', f.question));
    box.append(q);
    if (f.spot && image) {
      const look = this.scanButton(spotCanvas(image, surroundings(f.spot, f.spot.width > 0.2 ? 1.5 : 2.5, 0.5)));
      look.classList.add('spot');
      look.setAttribute('aria-label', 'This spot on your scan, enlarge');
      box.append(look);
    }
    const answer = (value: string) => { this.cardView.focus = null; this.handlers.answer(card.id, f.key, value); };
    const now = card.answers[f.key];
    if (f.choices.length > 6) {
      const sel = el('select');
      sel.setAttribute('aria-label', f.question);
      const none = el('option', '', 'Choose…');
      none.value = '';
      sel.append(none);
      for (const c of f.choices) {
        const o = el('option', '', [c.label, c.price, c.hint].filter(Boolean).join(' · '));
        o.value = c.value;
        o.selected = c.value === now;
        sel.append(o);
      }
      sel.onchange = () => { if (sel.value) answer(sel.value); };
      box.append(sel);
      return box;
    }
    const grid = el('div', 'opts');
    for (const c of f.choices) {
      const b = el('button', c.value === now ? 'on' : '');
      b.setAttribute('aria-pressed', String(c.value === now));
      b.append(el('span', '', c.label), el('b', '', c.price));
      if (c.hint) b.append(el('small', '', c.hint));
      b.onclick = () => answer(c.value);
      grid.append(b);
    }
    box.append(grid);
    return box;
  }

  private comparison(card: CardInstance, s: AppSnapshot, c: Candidate): HTMLElement[] {
    const image = el('div', 'vimg'), mine = el('div', 'pane'), theirs = el('div', 'pane'), small = s.bigCrop ?? card.crop;
    mine.append(small ? this.scanButton(cropCanvas(small, 300, 419)) : el('div', 'ph', 'No picture'), el('small', '', 'Your scan'));
    theirs.append(this.refImage(c.card), el('small', '', 'Catalog'));
    image.append(mine, theirs);
    const name = el('div', 'vname', c.card.name);
    if (!isArtwork(c.card)) name.append(el('span', 'vid', c.card.cardId));
    return [image, name];
  }

  /** Other catalog cards: the closest matches and a search. Tapping one shows it beside the scan. */
  private otherCards(card: CardInstance, s: AppSnapshot, found: Candidate[], searched: Candidate[], comparing: string | null): HTMLElement[] {
    const row = (items: Candidate[]) => {
      const r = el('div', 'crow');
      for (const c of items) {
        const t = el('button', `cand${comparing === c.family ? ' on' : ''}`);
        t.setAttribute('aria-label', `Compare with ${c.card.name} ${c.card.cardId}`);
        t.append(this.refImage(c.card), el('div', 'cn', c.card.name), el('div', 'k', (isArtwork(c.card) ? '' : c.card.cardId) + (s.settings.diagnostics && Number.isFinite(c.score) ? ` · ${c.score.toFixed(2)}` : '')));
        t.onclick = () => this.handlers.compare(comparing === c.family ? null : c.family);
        r.append(t);
      }
      return r;
    };
    const out: HTMLElement[] = [];
    if (found.length) {
      const near = el('div', 'cands');
      near.append(el('h3', '', card.state === 'confirmed' ? 'Closest cards' : 'Tap the matching card'), row(found));
      out.push(near);
    }
    const search = el('div', 'cands');
    search.append(el('h3', '', 'Not there? Search by name or number'), this.searchField(s.viewerSearch.query, (q) => this.handlers.viewerSearch(q)));
    if (s.viewerSearch.query.trim().length >= 2) search.append(searched.length ? row(searched) : el('p', 'vhint', 'No catalog entries found.'));
    if (card.state === 'confirmed') {
      const none = el('button', 'linkbtn', 'None of these');
      none.onclick = () => { this.cardView.section = null; this.handlers.chooseNone(card.id); };
      search.append(none);
    }
    out.push(search);
    return out;
  }

  private priceDetails(card: CardInstance, m: MatchResult): HTMLElement {
    const box = el('div', 'cands pdetails'), v = card.value, line = (t: string | null) => { if (t) box.append(el('p', '', t)); };
    if (!v) { line(card.valueState === 'failed' ? 'The price lookup failed.' : 'No prices yet.'); return box; }
    if (v.source && v.asOf) line(`${v.source.split(' (')[0]}, ${v.asOf}`);
    line(priceBasisText(m.reading, v.finishes, v.preferred && { currency: v.preferred.currency, converted: !!v.preferred.converted }));
    line(v.preferred && trendText(v.preferred.amount, v.preferred.avg7, v.preferred.currency));
    if (v.priced < v.plausible) line(`${v.priced} of ${v.plausible} possible versions have a price.`);
    const conv = v.preferred?.converted;
    if (conv) line(`≈ No ${v.preferred!.currency === 'EUR' ? 'Cardmarket' : 'TCGplayer'} price for this version; converted from the ${conv.from === 'USD' ? 'TCGplayer $' : 'Cardmarket €'} price at 1 ${conv.from} = ${conv.rate} ${v.preferred!.currency} (${conv.source}, ${conv.date}).`);
    else if (v.converted) line('≈ Some versions are priced by currency conversion.');
    // The history belongs to the finish a quote stands for by default.
    if (m.preferred && v.preferred && (!v.preferred.finish || !v.finishes.length || v.preferred.finish === v.finishes[0])) box.append(priceHistoryBlock(m.preferred.id, this.handlers.priceHistory));
    return box;
  }

  private diagnostics(card: CardInstance, shown: CatalogCard | undefined): HTMLElement {
    const d = card.decision!, c = el('div', 'cands k');
    if (shown) c.append(el('div', '', shown.id));
    c.append(el('div', '', `similarity ${d.top!.score.toFixed(3)} · margin ${d.margin.toFixed(3)} (thresholds ${d.thresholds.minScore}/${d.thresholds.minMargin}, ${d.thresholds.calibrated ? 'calibrated' : 'uncalibrated'})`));
    if (card.quality) c.append(el('div', '', `crop short side ${Math.round(card.quality.shortSide)} px · glare ${(card.quality.glare * 100).toFixed(1)}%`));
    if (card.ms) c.append(el('div', '', `rectify ${card.ms.rectify.toFixed(0)} ms · embed ${card.ms.embed.toFixed(0)} ms · search ${card.ms.search.toFixed(0)} ms`));
    return c;
  }

  /** The one thing to do next. After an answer nothing moves by itself. */
  private reviewActions(card: CardInstance, s: AppSnapshot, catalog: Catalog, list: Checklist | null, current: FactKey | null, comparing: CatalogCard | null, settled: boolean): HTMLElement {
    const act = el('div', 'vact');
    const button = (cls: string, text: string, run: () => void, disabled = false) => {
      const b = el('button', cls, text);
      b.disabled = disabled;
      b.onclick = run;
      act.append(b);
    };
    const { handlers } = this;
    if (comparing) {
      button('ghost', 'Not this', () => handlers.compare(null));
      button('primary', 'This is it', () => { this.cardView.section = null; handlers.choose(card.id, comparing.id, false); });
      return act;
    }
    if (current) {
      const f = list!.facts.find((x) => x.key === current)!;
      // A line that was settled without the user goes back to what it was.
      if (f.state === 'open' || f.answered) button('ghost', 'Not sure, keep it open', () => { this.cardView.focus = null; handlers.answer(card.id, current, KEEP_OPEN); });
      else button('ghost', 'Leave it as it is', () => { this.cardView.focus = null; this.rerender(); });
      return act;
    }
    if (card.state === 'needs-attention') {
      // Same pixels and model give the same result: retrying only helps when the run was cut short.
      if (card.reason === 'timeout' || card.reason === 'error') button('ghost', 'Try again', () => handlers.retry(card.id));
      button('ghost', 'None of these', () => handlers.chooseNone(card.id));
      button('ghost', 'Keep it open', () => handlers.skip(card.id));
      return act;
    }
    if (s.page.instances.length === 1) {
      if (!settled) button('ghost', 'Back to the photo', () => handlers.select(null));
      else button('primary', card.state === 'back' ? 'Scan next' : 'Save and scan next', () => handlers.nextPage(), s.sessionChanging);
      return act;
    }
    const waiting = (s.check ?? []).map((id) => s.page.instances.find((i) => i.id === id)).filter((i): i is CardInstance => !!i && i.id !== card.id && reviewStatus(i, catalog) === 'ask');
    const next = waiting.find((i) => i.number > card.number) ?? waiting[0];
    if (next) button('primary', `Next: card ${next.number}`, () => handlers.select(next.id));
    else button('primary', 'Back to the page', () => handlers.select(null));
    return act;
  }

  /** Full-screen picture of the open card, above everything; it outlives redraws of the screen below. */
  private renderZoom(s: AppSnapshot, catalog: Catalog, card: CardInstance | undefined) {
    const saved = s.collection.card, onSaved = (s.overlay === 'collection' || s.overlay === 'batch') && !!saved;
    const image = onSaved ? saved!.image : s.detail ?? s.bigCrop ?? card?.crop ?? null;
    const key = !s.zoomed || !image ? '' : onSaved ? `${saved!.pageKey}#${saved!.number}` : card ? card.id : '';
    if (!key) {
      if (this.zoom) { this.zoomLayer.textContent = ''; this.zoom = null; }
      return;
    }
    if (this.zoom?.key !== key) {
      const list = !onSaved && card ? cardChecklist(card, catalog) : null, marks: ZoomMark[] = [];
      for (const f of list?.facts ?? []) {
        if (!f.spot) continue;
        const sure = f.state === 'sure' && f.key === 'code';
        marks.push({ spot: f.spot, cls: sure ? 'ok mono' : '', html: sure ? `${mark('ok', 17)}<span></span>` : '<span></span>', label: `${f.label}${sure ? ` ${f.text}` : ''}, show it` });
      }
      const m = card?.decision?.kind === 'matched' ? displayCard(card.decision, catalog) : undefined;
      const view = new ZoomView(m?.name ?? 'the card', marks, { close: ICONS.x, plus: ICONS.plus, minus: ICONS.minus }, () => this.handlers.zoom(false));
      const texts = (list?.facts ?? []).filter((f) => f.spot).map((f) => (f.state === 'sure' && f.key === 'code' ? f.text : f.label));
      view.element.querySelectorAll('.zmark span').forEach((t, i) => { t.textContent = texts[i]; });
      this.zoomLayer.replaceChildren(view.element);
      this.zoom = { key, view, image: null };
      view.element.focus({ preventScroll: true });
    }
    const z = this.zoom!;
    if (z.image !== image) { z.image = image; z.view.picture(image!); z.view.layout(); }
  }

  /** The window changed its size. */
  resized() {
    this.zoom?.view.layout();
  }

  private hint(card: CardInstance, catalog: Catalog): string {
    if (card.state === 'skipped') return card.userChoice ? 'Saved as a card that is not in the catalog. You can still pick one below.' : 'Saved as an open card. You can pick the right one below, now or later in the collection.';
    const d = card.decision;
    switch (card.reason) {
      case 'glare': return 'Glare covers part of the card. Scan it again away from the light, or pick the card below.';
      case 'move-closer': return 'The card is small in the photo. Scan it again from closer, or pick the card below.';
      case 'not-found': return 'No card in the catalog is similar enough. Pick it below or search for it.';
      case 'match-unclear': {
        const a = d?.top ? catalog.get(d.top.identity) : undefined, b = d?.competitor ? catalog.get(d.competitor.identity) : undefined;
        return `Two cards look about the same${a && b ? `: ${a.name} and ${b.name}` : ''}. Pick the right one below.`;
      }
      case 'timeout': return 'Checking this card took too long, so it was stopped.';
      default: return 'Something went wrong while checking this card.';
    }
  }

  /** A photo of several cards: all of them with their state, and how many need the user. */
  private reviewPage(s: AppSnapshot, catalog: Catalog): HTMLElement {
    this.build++;
    const page = s.page, cards = page.instances, wrap = el('div', 'review');
    const states = cards.map((i) => reviewStatus(i, catalog)), count = (k: ReviewStatus) => states.filter((x) => x === k).length;
    const asked = count('ask'), kept = count('kept'), working = count('working');
    wrap.append(this.reviewHead(this.captureName(s), `${plural(cards.length, 'card')} in one photo${page.overLimit ? ` · ${page.overLimit} more not read` : ''}`,
      'Close, back to the photo', () => this.handlers.closeOverlay(), asked > 0, true, s.sessionChanging));

    let sum = 0, priced = 0, unpriced = 0, currency = '';
    cards.forEach((card, n) => {
      const list = states[n] === 'done' ? cardChecklist(card, catalog) : null;
      if (!list || !card.quotes) return;
      if (list.low === null) { unpriced++; return; }
      sum += list.low; priced++; currency = list.currency!;
    });
    const total = el('div', 'ptotal', [priced ? formatMoney(sum, currency) : '', asked + kept ? `${asked + kept} open` : ''].filter(Boolean).join(' + ') || 'No price yet');
    if (unpriced) total.append(el('small', '', `${unpriced} without a price`));
    const [kind, text] = working ? ['wait', `Checking ${plural(working, 'more card')}`] as const
      : asked ? ['ask', asked === 1 ? '1 card needs you' : `${asked} cards need you`] as const
        : kept ? ['ask', kept === 1 ? '1 card stays open' : `${kept} cards stay open`] as const : ['ok', 'All set. Nothing to do'] as const;
    const banner = el('div', `banner ${kind}`);
    banner.setAttribute('role', 'status');
    if (kind === 'wait') banner.append(el('span', 'spin')); else banner.innerHTML = mark(kind, 20);
    banner.append(el('span', '', text));
    wrap.append(total, banner);

    const grid = el('div', 'sheetgrid');
    cards.forEach((card, n) => {
      const state = states[n], list = cardChecklist(card, catalog), m = card.decision?.kind === 'matched' ? card.decision : null;
      const name = (m && displayCard(m, catalog)?.name) ?? (card.state === 'back' ? 'Card back' : 'Not identified');
      const price = state === 'back' ? 'Back' : state === 'working' ? 'Checking' : !list ? (state === 'ask' ? 'Which card?' : card.userChoice ? 'Not in catalog' : 'Kept open')
        : !card.quotes ? (card.valueState === 'failed' ? 'No price' : '…') : list.low === null ? 'No price' : this.rangeText(list);
      const tile = el('button', `tile ${state}`);
      tile.setAttribute('aria-label', `Card ${card.number}, ${name}, ${price}, ${stateLabel(card, catalog)}`);
      const pic = el('span', 'tpic');
      pic.append(card.crop ? cropCanvas(card.crop, 130, 158) : el('div', 'ph'), el('span', 'tnum', String(card.number)));
      if (state !== 'working') pic.insertAdjacentHTML('beforeend', `<span class="tmark">${mark(state === 'done' ? 'ok' : state === 'back' ? 'none' : 'ask', 19)}</span>`);
      tile.append(pic, el('span', 'tprice', price));
      tile.onclick = () => this.handlers.select(card.id);
      grid.append(tile);
    });
    wrap.append(grid);

    const foot = el('div', 'vact');
    const button = (cls: string, label: string, run: () => void, disabled: boolean) => { const b = el('button', cls, label); b.disabled = disabled; b.onclick = run; foot.append(b); };
    const busy = s.sessionChanging || page.status === 'detecting';
    // Saving and moving on are one step: the page is saved (idempotently) before the next one starts.
    if (asked && !working) {
      button('ghost slim', 'Later', () => this.handlers.nextPage(), busy);
      button('primary attn', `Check ${plural(asked, 'card')}`, () => this.handlers.startCheck(), false);
    } else {
      button('ghost slim', 'Scan again', () => this.handlers.rescan(), busy);
      button('primary', 'Scan next page', () => this.handlers.nextPage(), busy);
    }
    wrap.append(foot);
    return wrap;
  }
}
