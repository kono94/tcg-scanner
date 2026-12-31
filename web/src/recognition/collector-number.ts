// The collector number of a Pokémon card whose picture exists in several sets, e.g. 4/102 or 4/130
// (contract pokemon-number-v1; training/recognition/collector_number.py explains and measures it).
import type { RGBImage } from '../vision/image';
import { stripsTensor, type Strip } from './printing';

/** A number as printed, and whether it stands on the left of the card's bottom line. */
export interface PrintedNumber { text: string; left: boolean }

export const NUMBER_CARD = { width: 900, height: 1257 };
/** The bottom of the card: every strip that is read lies in it. */
export const NUMBER_REGION = { x: 20, y: 1140, width: 860, height: 116 };
export const NUMBER_INPUT = { width: 453, height: 48 };
const STRIP = { width: 340, height: 36 }, STRIPS = 9, STEP = 10, RIGHT = 520;
// The closest number may differ from what the card seems to show, as long as the others fit clearly worse.
const MAX_GAP = 6, MIN_MARGIN = 3;

/** Model input of the given strips of one side of the region. */
export function numberTensor(region: RGBImage, left: boolean, rows: readonly number[]): Float32Array {
  return stripsTensor(region, rows.map((row) => ({ x: left ? 0 : RIGHT, y: row * STEP })), STRIP, NUMBER_INPUT);
}

/**
 * How much less likely the best reading of a strip becomes when it has to contain `labels` somewhere.
 * The text before must not end with a digit and the text after not start with one. Class 0 is the CTC blank.
 */
export function containGap(strip: Strip, labels: readonly number[], digits: ReadonlySet<number>): number {
  const { data, steps, classes } = strip, n = 2 * labels.length - 1;
  const label = (s: number) => (s % 2 ? 0 : labels[s >> 1]);
  let states = new Float64Array(n).fill(-Infinity), next = new Float64Array(n);
  // Text before that ends free or with a digit; after the number only blanks so far, or anything.
  let free = 0, digitLast = -Infinity, closed = -Infinity, after = -Infinity;
  for (let t = 0; t < steps; t++) {
    let digit = -Infinity, other = -Infinity;
    for (let c = 1; c < classes; c++) {
      const v = data[t * classes + c];
      if (digits.has(c)) digit = Math.max(digit, v);
      else other = Math.max(other, v);
    }
    const blank = data[t * classes], top = Math.max(blank, digit, other), end = Math.max(closed, states[n - 1]);
    for (let s = 0; s < n; s++) {
      let v = Math.max(states[s], s ? states[s - 1] : free);
      if (s > 1 && s % 2 === 0 && label(s) !== label(s - 2)) v = Math.max(v, states[s - 2]);
      next[s] = v + data[t * classes + label(s)] - top;
    }
    after = Math.max(after, end + other - top);
    closed = end + blank - top;
    [free, digitLast] = [Math.max(free + Math.max(blank, other), digitLast + other) - top, Math.max(free + digit, digitLast + Math.max(blank, digit)) - top];
    [states, next] = [next, states];
  }
  return -Math.max(after, closed, states[n - 1]);
}

/** The number that is clearly on the card; null while none is. */
export async function readNumber(strips: (left: boolean, rows: number[]) => Promise<Strip[]>, characters: readonly string[], numbers: readonly PrintedNumber[]): Promise<{ number: string | null; gap: number }> {
  const index = new Map(characters.map((c, i) => [c, i])), digits = new Set([...'0123456789'].map((d) => index.get(d)!));
  const gaps = numbers.map((n) => ({ ...n, labels: [...n.text].map((c) => index.get(c)!), gap: Infinity }));
  // Every second row first; the ones between only while no number is clear.
  for (const start of [0, 1]) {
    const rows = Array.from({ length: STRIPS }, (_, i) => i).filter((i) => i % 2 === start);
    for (const left of [false, true]) {
      const own = gaps.filter((n) => n.left === left);
      if (!own.length) continue;
      const found = await strips(left, rows);
      for (const n of own) n.gap = Math.min(n.gap, ...found.map((s) => containGap(s, n.labels, digits)));
    }
    gaps.sort((a, b) => a.gap - b.gap);
    if (gaps[0]?.gap <= MAX_GAP && (gaps[1]?.gap ?? Infinity) - gaps[0].gap >= MIN_MARGIN) return { number: gaps[0].text, gap: gaps[0].gap };
  }
  return { number: null, gap: gaps[0]?.gap ?? Infinity };
}
