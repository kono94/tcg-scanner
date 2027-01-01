// Typed messages between the UI thread and the inference worker.
// Every job carries its capture ID (and instance revision) so obsolete results can be dropped.
import type { Hit } from '../recognition/gallery';
import type { PrintingReading } from '../recognition/printing';
import type { PhoneCompute } from './compute';
import type { CardMark } from '../recognition/policy';
import type { StampTemplate } from '../recognition/stamp';
import type { Quad } from '../vision/image';
import type { OrientedBox } from '../vision/quad';

export type Provider = 'webgpu' | 'wasm';

export interface ModelVariant {
  path: string;
  sha256: string;
}

export interface BundleManifest {
  version: string;
  /**
   * `path` is the fp32 reference. `fp16`: half-precision weights (float32 inputs/outputs) for
   * WebGPU; `int8`: quantized encoder for WASM. Parity is checked offline.
   */
  encoder: { path: string; input: string; output: string; size: number; dimension: number; preprocessing: { version: string }; fp16?: ModelVariant; int8?: ModelVariant };
  /** YOLO-pose card-corner detector: box + 4 corner keypoints. `fp16` as for the encoder. */
  detector: { path: string; size: number; pad_value: number; conf: number; iou: number; weights_origin: string; kind: 'pose'; fp16?: ModelVariant };
  gallery: { path: string; rows: number; dimension: number; dtype: string };
  /** Reads set code and edition (Yu-Gi-Oh!); loaded on first use. Absent: printings stay open. */
  printing?: ModelVariant & { characters: string[] };
  /** Finds the texts on the card that `printing` reads; loaded on first use. Absent: only the card's frame shows where they are. */
  textDetector?: ModelVariant;
  /** 1st Edition stamp of old Pokémon cards. Absent: their edition stays open. */
  stamp?: StampTemplate;
  /** Finds the set logo on reverse holos of the later EX sets; loaded on first use. Absent: their finish stays open. */
  setLogo?: ModelVariant;
  /** Finds the foil pattern of Legendary Collection reverse holos; loaded on first use. Absent: their finish stays open. */
  foilPattern?: ModelVariant;
  /** Games with gallery rows in this bundle. */
  games?: string[];
  /** Official logo per game for the game picker; `monochromeDark`: black artwork, inverted on dark backgrounds. */
  logos?: Record<string, { path: string; sha256: string; monochromeDark?: boolean }>;
  /** Content hash of every part of the bundle. */
  components: Record<'encoder' | 'detector' | 'gallery' | 'catalog' | 'prices', string>;
  catalog: string;
  prices: string;
  /** Date of the bundled prices; the server's weekly prices replace them unless older. */
  prices_date?: string;
  thresholds_calibrated: boolean;
}

/** Where the time of reading a card went: finding its texts, finding the gaps in its frame, reading strips (and how many). */
export interface ReadSteps { detectMs: number; gapsMs: number; stripsMs: number; strips: number }

export type ToWorker =
  | { type: 'init'; baseUrl: string; manifest: BundleManifest; identities: string[]; preferWebGPU: boolean; phoneCompute: PhoneCompute }
  | { type: 'detect'; captureId: number; bitmap: ImageBitmap }
  /** `games`: search only gallery rows of these games (null: all). */
  | { type: 'recognize'; captureId: number; instanceId: string; revision: number; quad: Quad; games: string[] | null }
  /** `drop`: also free the worker's capture-sized buffer (batch mode keeps nothing between pages). */
  | { type: 'release'; captureId: number; drop?: boolean }
  /** Display-only crop at a larger size from the same full-resolution capture. */
  | { type: 'crop'; requestId: number; captureId: number; quad: Quad; width: number; height: number }
  /** Re-check a saved canonical crop (already straightened, encoder-contract size). */
  | { type: 'embed'; requestId: number; bitmap: ImageBitmap; games: string[] | null }
  | { type: 'fingerprint'; requestId: number; bitmap: ImageBitmap }
  /** Batch mode: straightened crops of one card from the held capture, encoded for storage. */
  | { type: 'extract'; requestId: number; captureId: number; quad: Quad; display: { width: number; height: number }; thumb: { width: number; height: number }; zone: boolean }
  /** Read set code and edition among these catalog codes: from the held capture, a stored zone or a photo of one card. */
  | { type: 'read-printing'; requestId: number; source: { captureId: number; quad: Quad } | { zone: ImageBitmap } | { photo: ImageBitmap }; codes: string[] }
  /** Look for a printed mark: in the held capture or on a stored display crop. Answered by `printing-read`. */
  | { type: 'read-mark'; requestId: number; source: { captureId: number; quad: Quad } | { card: ImageBitmap }; mark: CardMark }
  /** Dev only: the held capture as JPEG (training uploads). */
  | { type: 'encode-capture'; requestId: number; captureId: number; quality: number };

export interface Quality {
  /** Short side of the card in capture pixels. */
  shortSide: number;
  /** The card reaches the edge of the image: part of it may be missing and the frame is not reliable. */
  cut?: boolean;
  /** Fraction of near-saturated pixels in the rectified crop (glare heuristic, uncalibrated). */
  glare: number;
}

export type RecognitionStep = 'rectified' | 'embedded' | 'searched';

export type FromWorker =
  | { type: 'progress'; stage: string; loaded?: number; total?: number }
  /** `provider` runs the encoder, `detector` the detector. `downloaded`: bytes of models that came from the server instead of the device's store. */
  | { type: 'ready'; provider: Provider; detector: Provider; threads: number; downloaded: number; fallbackReason?: string; loadMs: number }
  | { type: 'detected'; captureId: number; width: number; height: number; boxes: OrientedBox[]; quads: Quad[]; ms: number }
  | { type: 'step'; captureId: number; instanceId: string; revision: number; step: RecognitionStep; crop?: ImageBitmap; at: number }
  | { type: 'recognized'; captureId: number; instanceId: string; revision: number; hits: Hit[]; quality: Quality; ms: { rectify: number; embed: number; search: number } }
  | { type: 'provider-fallback'; provider: Provider; reason: string }
  | { type: 'cropped'; requestId: number; bitmap: ImageBitmap }
  | { type: 'searched'; requestId: number; hits: Hit[] }
  /** canonical: PNG (exact encoder-contract pixels); display/thumb/zone (set code and edition line in full detail): JPEG. */
  | { type: 'extracted'; requestId: number; canonical: Blob; display: Blob; thumb: Blob; zone?: Blob; quality: Quality; appearance: string }
  | { type: 'printing-read'; requestId: number; reading: PrintingReading | null; ms: number; steps?: ReadSteps }
  | { type: 'fingerprinted'; requestId: number; appearance: string }
  | { type: 'encoded'; requestId: number; blob: Blob }
  | { type: 'debug'; stage: string; data: Record<string, unknown> }
  | { type: 'error'; captureId?: number; instanceId?: string; revision?: number; requestId?: number; message: string };
