// The foil of Legendary Collection reverse holos: a firework pattern over the whole card, its border
// included (contract pokemon-foil-pattern-v1; training/recognition/foil_pattern.py explains and measures it).
import { resizeArea } from '../vision/preprocess';
import type { RGBImage } from '../vision/image';

/** The straightened card, and the model input it is shrunk to. */
export const PATTERN_CARD = { width: 400, height: 560 };
export const PATTERN_INPUT = { width: 160, height: 224 };
const FOUND = 0.9, ABSENT = 0.03;

/** RGB 0..255, one image, height x width x 3. */
export function patternTensor(card: RGBImage): Float32Array {
  return Float32Array.from(resizeArea(card, PATTERN_INPUT.width, PATTERN_INPUT.height).data);
}

/** Null stays open: washed out, blurred or covered. */
export function reverseFromPattern(probability: number): boolean | null {
  return probability >= FOUND ? true : probability <= ABSENT ? false : null;
}
