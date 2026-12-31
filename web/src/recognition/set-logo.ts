// The set logo printed over the artwork of every reverse holo from EX Team Rocket Returns to EX Power
// Keepers (contract pokemon-set-logo-v1; training/recognition/set_logo.py explains and measures it).
import { resizeArea } from '../vision/preprocess';
import type { RGBImage } from '../vision/image';

/** The artwork's lower right corner on a card warped to STAMP_CARD, and the model input it is shrunk to. */
export const LOGO_REGION = { x: 225, y: 320, width: 405, height: 150 };
export const LOGO_INPUT = { width: 162, height: 60 };
const FOUND = 0.9, ABSENT = 0.03;

/** RGB 0..255, one image, height x width x 3. */
export function logoTensor(region: RGBImage): Float32Array {
  return Float32Array.from(resizeArea(region, LOGO_INPUT.width, LOGO_INPUT.height).data);
}

/** Only reverse holos carry the logo; null stays open: blurred, covered or framed wrongly. */
export function reverseFromLogo(probability: number): boolean | null {
  return probability >= FOUND ? true : probability <= ABSENT ? false : null;
}
