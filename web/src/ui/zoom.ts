// Full-screen look at a scanned card: whole card first, then pinch, wheel, slider, double tap or a jump to a spot.
import type { Spot } from '../recognition/checklist';

export const MAX_ZOOM = 6;
const SPOT_ZOOM = 3.5, TAP_ZOOM = 3, STEP = 1.5, EDGE = 12;
const CARD_ASPECT = 880 / 630;

/** Scale and the offset of the card's centre from the centre of the view, in view pixels. */
export interface ZoomState { scale: number; x: number; y: number }
export const WHOLE: ZoomState = { scale: 1, x: 0, y: 0 };
type Size = { width: number; height: number };

/** The card at scale 1: as large as the view allows. */
export function cardSize(view: Size): Size {
  const height = Math.min(view.height, view.width * CARD_ASPECT);
  return { width: height / CARD_ASPECT, height };
}

/** Within the zoom limits, and never further than a small margin beyond the card's edge. */
export function limited({ scale, x, y }: ZoomState, view: Size): ZoomState {
  const s = Math.min(MAX_ZOOM, Math.max(1, scale)), card = cardSize(view), edge = s > 1 ? EDGE : 0;
  const within = (v: number, size: number, room: number) => { const max = Math.max(0, (size * s - room) / 2 + edge); return Math.min(max, Math.max(-max, v)); };
  return { scale: s, x: within(x, card.width, view.width), y: within(y, card.height, view.height) };
}

/** Another scale with the point under (px, py), measured from the centre, staying there. */
export function zoomAbout(z: ZoomState, scale: number, px: number, py: number, view: Size): ZoomState {
  const s = Math.min(MAX_ZOOM, Math.max(1, scale)), k = s / z.scale;
  return limited({ scale: s, x: px - (px - z.x) * k, y: py - (py - z.y) * k }, view);
}

/**
 * A spot with the card around it: readable also when the outline of the card is a little off.
 * `grow`: how much wider than the spot; `shape`: height / width of the picture.
 */
export function surroundings(spot: Spot, grow: number, shape: number): Spot {
  const width = Math.min(1, spot.width * grow), height = Math.min(1, width * shape / CARD_ASPECT);
  const inside = (middle: number, size: number) => Math.min(1 - size, Math.max(0, middle - size / 2));
  return { x: inside(spot.x + spot.width / 2, width), y: inside(spot.y + spot.height / 2, height), width, height };
}

/** A part of the card in the middle of the view. */
export function zoomTo(spot: Spot, view: Size): ZoomState {
  const card = cardSize(view);
  return limited({ scale: SPOT_ZOOM, x: (0.5 - spot.x - spot.width / 2) * card.width * SPOT_ZOOM, y: (0.5 - spot.y - spot.height / 2) * card.height * SPOT_ZOOM }, view);
}

/** One finger drags, two fingers also scale: the point between them stays between them. */
export function pinch(z: ZoomState, from: readonly [number, number][], to: readonly [number, number][], view: Size): ZoomState {
  const middle = (p: readonly [number, number][]) => [p.reduce((n, q) => n + q[0], 0) / p.length, p.reduce((n, q) => n + q[1], 0) / p.length];
  const apart = (p: readonly [number, number][]) => (p.length > 1 ? Math.max(1, Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1])) : 1);
  const [x0, y0] = middle(from), [x1, y1] = middle(to), s = Math.min(MAX_ZOOM, Math.max(1, z.scale * apart(to) / apart(from))), k = s / z.scale;
  return limited({ scale: s, x: x1 - (x0 - z.x) * k, y: y1 - (y0 - z.y) * k }, view);
}

export interface ZoomMark { label: string; html: string; cls: string; spot: Spot }

/** The view keeps its zoom while the screen below it is drawn again. */
export class ZoomView {
  readonly element = document.createElement('div');
  private readonly stage = document.createElement('div');
  private readonly canvas = document.createElement('canvas');
  private readonly slider = document.createElement('input');
  private readonly level = document.createElement('span');
  private readonly out: HTMLButtonElement;
  private readonly in: HTMLButtonElement;
  private z = WHOLE;
  private fingers = new Map<number, [number, number]>();

  constructor(name: string, marks: readonly ZoomMark[], icons: { close: string; plus: string; minus: string }, close: () => void) {
    const button = (cls: string, html: string, label: string, run: () => void) => {
      const b = document.createElement('button');
      b.className = cls; b.innerHTML = html; b.onclick = run;
      if (label) b.setAttribute('aria-label', label);
      return b;
    };
    this.element.className = 'zoom';
    this.element.setAttribute('role', 'dialog');
    this.element.setAttribute('aria-label', `Your scan of ${name}, enlarged`);
    this.element.tabIndex = -1;
    this.stage.className = 'zstage';
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', `Your scan of ${name}`);
    this.stage.append(this.canvas);
    this.slider.type = 'range';
    this.slider.min = '1'; this.slider.max = String(MAX_ZOOM); this.slider.step = '0.1';
    this.slider.setAttribute('aria-label', 'Zoom');
    this.slider.oninput = () => this.set(zoomAbout(this.z, Number(this.slider.value), 0, 0, this.size()));
    this.level.className = 'zlevel';
    this.out = button('vbtn', icons.minus, 'Zoom out', () => this.set(zoomAbout(this.z, this.z.scale / STEP, 0, 0, this.size())));
    this.in = button('vbtn', icons.plus, 'Zoom in', () => this.set(zoomAbout(this.z, this.z.scale * STEP, 0, 0, this.size())));
    const bar = document.createElement('div'), row = document.createElement('div');
    bar.className = 'zbar';
    bar.append(this.out, this.slider, this.in, this.level);
    row.className = 'zmarks';
    row.append(button('zmark', 'Whole card', '', () => this.set(WHOLE)),
      ...marks.map((m) => button(`zmark ${m.cls}`, m.html, m.label, () => this.set(zoomTo(m.spot, this.size())))));
    this.element.append(this.stage, button('zclose', icons.close, 'Close zoom', close), bar, row);
    this.listen();
    this.element.addEventListener('keydown', (e) => {
      e.stopPropagation(); // the card below has its own keys
      if (e.key === 'Escape') close();
    });
  }

  /** The best picture there is so far. */
  picture(image: CanvasImageSource & { width: number; height: number }) {
    this.canvas.width = image.width;
    this.canvas.height = image.height;
    this.canvas.getContext('2d')!.drawImage(image, 0, 0);
  }

  /** Fit the card to the view again (first shown, or the window changed). */
  layout() {
    const card = cardSize(this.size());
    this.canvas.style.width = `${card.width}px`;
    this.canvas.style.height = `${card.height}px`;
    this.set(this.z);
  }

  private size(): Size {
    return { width: this.stage.clientWidth, height: this.stage.clientHeight };
  }

  private set(z: ZoomState) {
    this.z = limited(z, this.size());
    const { scale, x, y } = this.z;
    this.canvas.style.transform = `translate(-50%, -50%) translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) scale(${scale.toFixed(3)})`;
    this.slider.value = String(scale);
    this.slider.setAttribute('aria-valuetext', `${scale.toFixed(1)} times`);
    this.level.textContent = `${scale.toFixed(1)}×`;
    this.out.disabled = scale <= 1;
    this.in.disabled = scale >= MAX_ZOOM;
  }

  private listen() {
    const { stage } = this;
    const at = (e: MouseEvent): [number, number] => { const r = stage.getBoundingClientRect(); return [e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2]; };
    let tap = { time: 0, x: 0, y: 0 }, moved = 0;
    stage.addEventListener('pointerdown', (e) => {
      stage.setPointerCapture(e.pointerId);
      this.fingers.set(e.pointerId, at(e));
      moved = this.fingers.size > 1 ? Infinity : 0;
    });
    stage.addEventListener('pointermove', (e) => {
      const old = this.fingers.get(e.pointerId);
      if (!old) return;
      const ids = [...this.fingers.keys()].slice(0, 2), from = ids.map((id) => this.fingers.get(id)!), now = at(e);
      this.fingers.set(e.pointerId, now);
      moved += Math.hypot(now[0] - old[0], now[1] - old[1]);
      if (ids.includes(e.pointerId)) this.set(pinch(this.z, from, ids.map((id) => this.fingers.get(id)!), this.size()));
    });
    const up = (e: PointerEvent) => {
      if (!this.fingers.delete(e.pointerId) || e.type !== 'pointerup' || moved > 10 || this.fingers.size) return;
      const [x, y] = at(e), twice = e.timeStamp - tap.time < 350 && Math.hypot(x - tap.x, y - tap.y) < 30;
      tap = { time: twice ? 0 : e.timeStamp, x, y };
      if (twice) this.set(this.z.scale > 1.05 ? WHOLE : zoomAbout(this.z, TAP_ZOOM, x, y, this.size()));
    };
    stage.addEventListener('pointerup', up);
    stage.addEventListener('pointercancel', up);
    stage.addEventListener('wheel', (e) => {
      e.preventDefault();
      const [x, y] = at(e);
      this.set(zoomAbout(this.z, this.z.scale * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002)), x, y, this.size()));
    }, { passive: false });
  }
}
