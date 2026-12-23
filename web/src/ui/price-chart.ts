// Price history of one card or value history of many: a single line with its value and date under the finger or pointer.
import type { PricePoint, PriceSeries, ValueSeries } from '../prices/history';
import { formatMoney } from '../recognition/value';

const NS = 'http://www.w3.org/2000/svg';
const W = 320, H = 84, TOP = 8, BOTTOM = 8, SIDE = 6;

const day = (iso: string, year = true) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', ...(year ? { year: 'numeric' } : {}), timeZone: 'UTC' });

export interface ChartPoint extends PricePoint {
  x: number;
  y: number;
}

/** Points in viewBox units: x by date, y by amount with the low and high touching the padding. */
export function layout(points: readonly PricePoint[]): ChartPoint[] {
  const times = points.map((p) => Date.parse(p.date));
  const amounts = points.map((p) => p.amount);
  const t0 = times[0], span = times[times.length - 1] - t0 || 1;
  const low = Math.min(...amounts), range = Math.max(...amounts) - low;
  return points.map((p, i) => ({
    ...p,
    x: SIDE + ((times[i] - t0) / span) * (W - 2 * SIDE),
    y: range ? H - BOTTOM - ((p.amount - low) / range) * (H - TOP - BOTTOM) : H / 2,
  }));
}

function svg(tag: string, attrs: Record<string, string | number>): SVGElement {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

function text(cls: string, value: string): HTMLElement {
  const node = document.createElement('span');
  node.className = cls;
  node.textContent = value;
  return node;
}

export function priceChart(series: PriceSeries, what: 'price' | 'value' = 'price'): HTMLElement {
  const points = layout(series.points);
  const first = points[0], last = points[points.length - 1];
  const amounts = points.map((p) => p.amount);
  const money = (v: number) => formatMoney(v, series.currency);
  const root = document.createElement('figure');
  root.className = 'phist';

  const head = document.createElement('figcaption');
  const since = `since ${day(first.date)}`;
  // One line at every width, so the plot never moves under the finger.
  const readout = text('k', since);
  head.append(text('k', `${series.market} ${what}`), readout);

  const plot = document.createElement('div');
  plot.className = 'phplot';
  plot.tabIndex = 0;
  plot.setAttribute('role', 'slider');
  plot.setAttribute('aria-label', `${series.market} ${what} ${since}. Low ${money(Math.min(...amounts))}, high ${money(Math.max(...amounts))}`);
  plot.setAttribute('aria-valuemin', '0');
  plot.setAttribute('aria-valuemax', String(points.length - 1));
  const chart = svg('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' });
  const path = points.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join('');
  chart.append(
    svg('path', { class: 'pharea', d: `${path}L${last.x} ${H}L${first.x} ${H}Z` }),
    svg('path', { class: 'phline', d: path }),
  );
  // HTML marks keep their shape while the plot stretches to the sheet's width.
  const rule = text('phrule', ''), dot = text('phdot', '');
  plot.append(chart, rule, dot);

  let index = points.length - 1;
  const show = (i: number, active: boolean) => {
    index = Math.max(0, Math.min(points.length - 1, i));
    const p = points[index];
    dot.style.left = rule.style.left = `${(p.x / W) * 100}%`;
    dot.style.top = `${(p.y / H) * 100}%`;
    rule.hidden = !active;
    readout.textContent = active ? `${money(p.amount)} · ${day(p.date)}` : since;
    readout.classList.toggle('on', active);
    plot.setAttribute('aria-valuenow', String(index));
    plot.setAttribute('aria-valuetext', `${money(p.amount)}, ${day(p.date)}`);
  };
  const nearest = (e: PointerEvent) => {
    const box = plot.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * W;
    return points.reduce((best, p, i) => (Math.abs(p.x - x) < Math.abs(points[best].x - x) ? i : best), 0);
  };
  plot.addEventListener('pointerdown', (e) => show(nearest(e), true));
  plot.addEventListener('pointermove', (e) => show(nearest(e), true));
  plot.addEventListener('pointerleave', () => show(points.length - 1, false));
  plot.addEventListener('pointercancel', () => show(points.length - 1, false));
  plot.addEventListener('blur', () => show(points.length - 1, false));
  plot.addEventListener('keydown', (e) => {
    const move = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, Home: -points.length, End: points.length }[e.key];
    if (move === undefined) return;
    e.preventDefault();
    e.stopPropagation();
    show(index + move, true);
  });
  show(points.length - 1, false);

  const foot = document.createElement('div');
  foot.className = 'phfoot';
  foot.append(text('', `Low ${money(Math.min(...amounts))}`), text('', `High ${money(Math.max(...amounts))}`));
  root.append(head, plot, foot);
  return root;
}

/** Placeholder that fills itself once the history is loaded; stays empty when there is none. */
export function priceHistoryBlock(id: string, load: (id: string) => Promise<PriceSeries | null>): HTMLElement {
  const slot = document.createElement('div');
  slot.className = 'phslot';
  load(id).then((series) => { if (series) slot.append(priceChart(series)); }, () => { /* no history: the current price stays shown */ });
  return slot;
}

/** How the line of many cards is made up: which cards, which start later, and a market other than the selected one. */
export function valueNote(s: ValueSeries, selected: string): string {
  return [
    s.cards === 1 ? 'The card counted in this value, at past prices.' : `The ${s.cards} cards counted in this value, at past prices.`,
    s.late ? `${s.late} ${s.late === 1 ? 'has' : 'have'} no price that far back and ${s.late === 1 ? 'counts' : 'count'} at the first known one.` : '',
    s.currency === selected ? '' : `Shown in ${s.currency} because there are too few ${selected} prices yet.`,
  ].filter(Boolean).join(' ');
}

/** The value history opened by tapping a total: unlike a card's block, it says so when there is none. */
export function valueHistoryBlock(currency: string, load: () => Promise<ValueSeries | null>): HTMLElement {
  const slot = document.createElement('div');
  slot.className = 'phslot';
  slot.setAttribute('aria-live', 'polite');
  const wait = text('wait', 'Loading price history…');
  const spin = text('spin', '');
  wait.prepend(spin);
  slot.append(wait);
  load().then((series) => slot.replaceChildren(...(series ? [priceChart(series, 'value'), text('k', valueNote(series, currency))] : [text('k', 'No price history for these cards yet.')])),
    () => slot.replaceChildren(text('k', 'The price history could not be loaded. Tap the value twice to try again.')));
  return slot;
}

/** Change of the 7-day average against the 30-day price, once it is worth mentioning. */
export function trendText(amount: number, avg7: number | undefined, currency: string): string | null {
  if (avg7 === undefined || amount <= 0) return null;
  const change = Math.round((avg7 / amount - 1) * 100);
  const direction = Math.abs(change) < 3 ? 'steady' : change > 0 ? `▲ ${change}%` : `▼ ${-change}%`;
  return `7-day average ${formatMoney(avg7, currency)} · ${direction}`;
}
