import { describe, expect, it } from 'vitest';
import { cardSize, limited, MAX_ZOOM, pinch, WHOLE, zoomAbout, zoomTo, type ZoomState } from '../src/ui/zoom';

const view = { width: 390, height: 724 };
/** Where a point of the card (from its centre, unscaled) is seen. */
const seen = (z: ZoomState, x: number, y: number) => [z.x + x * z.scale, z.y + y * z.scale];

describe('zoom', () => {
  it('shows the whole card first, in tall and in flat views', () => {
    expect(cardSize(view).width).toBeCloseTo(390);
    expect(cardSize({ width: 390, height: 440 }).height).toBe(440);
    expect(limited({ scale: 1, x: 50, y: -50 }, view)).toEqual({ scale: 1, x: 0, y: -0 });
  });
  it('keeps the point under the finger and the limits', () => {
    const z = zoomAbout(WHOLE, 3, 60, -40, view);
    expect(seen(z, 60, -40)).toEqual([60, -40]);
    expect(zoomAbout(z, 99, 0, 0, view).scale).toBe(MAX_ZOOM);
    expect(zoomAbout(z, 0.1, 0, 0, view)).toMatchObject({ scale: 1 });
  });
  it('drags with one finger and scales with two', () => {
    const z = zoomAbout(WHOLE, 3, 0, 0, view);
    expect(pinch(z, [[0, 0]], [[30, 20]], view)).toEqual({ scale: 3, x: 30, y: 20 });
    const two = pinch(z, [[-20, 0], [20, 0]], [[-30, 10], [50, 10]], view);
    expect(two.scale).toBe(6);
    expect(seen(two, 0, 0)).toEqual([10, 10]);
  });
  it('brings a spot into the middle', () => {
    const z = zoomTo({ x: 0.6, y: 0.65, width: 0.2, height: 0.1 }, view), card = cardSize(view);
    const [x, y] = seen(z, 0.2 * card.width, 0.2 * card.height);
    expect(Math.abs(x) + Math.abs(y)).toBeLessThan(1e-9);
  });
});
