// UI-thread side of the inference worker; implements the session's Recognizer interface.
import { trace } from '../debug';
import { note } from '../diagnostics';
import type { RecognitionJob, RecognitionOutput, Recognizer } from '../session/page';
import type { Hit } from '../recognition/gallery';
import type { CardMark } from '../recognition/policy';
import type { PrintingReading } from '../recognition/printing';
import type { Quad } from '../vision/image';
import type { OrientedBox } from '../vision/quad';
import type { PhoneCompute } from './compute';
import type { BundleManifest, FromWorker, Provider, Quality, RecognitionStep, ToWorker } from './protocol';

export interface ExtractedCrops {
  appearance: string;
  canonical: Blob;
  display: Blob;
  thumb: Blob;
  zone?: Blob;
  quality: Quality;
}

interface Pending<T> {
  resolve: (v: T) => void;
  reject: (e: Error) => void;
}

export interface RuntimeStatus {
  stage: 'loading' | 'ready' | 'failed';
  detail: string;
  provider: Provider | null;
  fallbackReason?: string;
  loadMs?: number;
  /** Download progress 0..1 across all model files, while loading. */
  progress?: number;
}

export class WorkerRecognizer implements Recognizer {
  private readonly worker: Worker;
  private ready: Promise<void>;
  private detects = new Map<number, Pending<{ width: number; height: number; boxes: OrientedBox[]; quads: Quad[]; ms: number }>>();
  private jobs = new Map<string, Pending<RecognitionOutput> & { onStep: (s: RecognitionStep, crop?: ImageBitmap) => void }>();
  private crops = new Map<number, Pending<ImageBitmap>>();
  private searches = new Map<number, Pending<Hit[]>>();
  private extracts = new Map<number, Pending<ExtractedCrops>>();
  private fingerprints = new Map<number, Pending<string>>();
  private readings = new Map<number, Pending<PrintingReading | null>>();
  private encodes = new Map<number, Pending<Blob>>();
  private nextCrop = 1;
  /** What the detector runs on; `status.provider` is for the encoder. */
  detectorOn: Provider | null = null;
  status: RuntimeStatus = { stage: 'loading', detail: 'Starting', provider: null };
  private downloads = new Map<string, { loaded: number; total: number }>();
  /** Called when the worker dies (e.g. out of memory); the page cannot recover without a reload. */
  onCrash: (message: string) => void = () => {};
  onStatus: (s: RuntimeStatus) => void = () => {};

  constructor(baseUrl: string, private readonly manifest: BundleManifest, identities: string[], preferWebGPU: boolean, phoneCompute: PhoneCompute = 'single') {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    let markReady: () => void = () => {};
    let fail: (e: Error) => void = () => {};
    this.ready = new Promise((res, rej) => { markReady = res; fail = rej; });
    this.ready.catch(() => {});
    this.worker.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      if (m.type === 'progress') {
        if (this.status.stage === 'ready') return; // a model loaded on demand
        if (m.stage === 'sessions') {
          this.setStatus({ ...this.status, detail: 'Preparing models…', progress: 1 });
        } else {
          this.downloads.set(m.stage, { loaded: m.loaded ?? 0, total: m.total ?? 0 });
          let loaded = 0, total = 0;
          for (const d of this.downloads.values()) { loaded += d.loaded; total += d.total; }
          const mb = (b: number) => (b / 1e6).toFixed(0);
          this.setStatus({ ...this.status, progress: total ? loaded / total : undefined,
            detail: total ? `Downloading ${mb(loaded)} of ${mb(total)} MB` : `Loading ${m.stage}` });
        }
      } else if (m.type === 'ready') {
        this.setStatus({ stage: 'ready', detail: 'Ready', provider: m.provider, fallbackReason: m.fallbackReason, loadMs: m.loadMs });
        this.detectorOn = m.detector;
        note('ready', { provider: m.provider, detector: m.detector, threads: m.threads, loadMs: Math.round(m.loadMs), downloadedMB: +(m.downloaded / 1e6).toFixed(1), ...(m.fallbackReason ? { reason: m.fallbackReason.slice(0, 200) } : {}) });
        markReady();
      } else if (m.type === 'provider-fallback') {
        note('fallback', { provider: m.provider, reason: m.reason.slice(0, 200) });
        this.setStatus({ ...this.status, provider: m.provider, fallbackReason: m.reason });
      } else if (m.type === 'detected') {
        note('detect', { ms: Math.round(m.ms), cards: m.quads.length });
        this.detects.get(m.captureId)?.resolve(m);
        this.detects.delete(m.captureId);
      } else if (m.type === 'step') {
        const job = this.jobs.get(key(m));
        if (job) job.onStep(m.step, m.crop);
        else m.crop?.close();
      } else if (m.type === 'recognized') {
        note('recognize', { rectifyMs: Math.round(m.ms.rectify), embedMs: Math.round(m.ms.embed), searchMs: Math.round(m.ms.search) });
        this.jobs.get(key(m))?.resolve(m);
        this.jobs.delete(key(m));
      } else if (m.type === 'debug') {
        trace(`worker:${m.stage}`, m.data);
      } else if (m.type === 'cropped') {
        this.crops.get(m.requestId)?.resolve(m.bitmap);
        this.crops.delete(m.requestId);
      } else if (m.type === 'searched') {
        this.searches.get(m.requestId)?.resolve(m.hits);
        this.searches.delete(m.requestId);
      } else if (m.type === 'fingerprinted') {
        this.fingerprints.get(m.requestId)?.resolve(m.appearance);
        this.fingerprints.delete(m.requestId);
      } else if (m.type === 'extracted') {
        this.extracts.get(m.requestId)?.resolve(m);
        this.extracts.delete(m.requestId);
      } else if (m.type === 'printing-read') {
        note('read', { ms: m.ms, ...m.steps, code: !!m.reading?.code });
        this.readings.get(m.requestId)?.resolve(m.reading);
        this.readings.delete(m.requestId);
      } else if (m.type === 'encoded') {
        this.encodes.get(m.requestId)?.resolve(m.blob);
        this.encodes.delete(m.requestId);
      } else if (m.type === 'error') {
        const err = new Error(m.message);
        note('error', { message: m.message.slice(0, 200) });
        if (m.requestId !== undefined) {
          this.crops.get(m.requestId)?.reject(err);
          this.crops.delete(m.requestId);
          this.searches.get(m.requestId)?.reject(err);
          this.searches.delete(m.requestId);
          this.extracts.get(m.requestId)?.reject(err);
          this.extracts.delete(m.requestId);
          this.fingerprints.get(m.requestId)?.reject(err);
          this.fingerprints.delete(m.requestId);
          this.readings.get(m.requestId)?.reject(err);
          this.readings.delete(m.requestId);
          this.encodes.get(m.requestId)?.reject(err);
          this.encodes.delete(m.requestId);
        } else if (m.instanceId !== undefined && m.captureId !== undefined && m.revision !== undefined) {
          const k = key({ captureId: m.captureId, instanceId: m.instanceId, revision: m.revision });
          this.jobs.get(k)?.reject(err);
          this.jobs.delete(k);
        } else if (m.captureId !== undefined) {
          this.detects.get(m.captureId)?.reject(err);
          this.detects.delete(m.captureId);
        } else {
          this.setStatus({ stage: 'failed', detail: m.message, provider: null });
          fail(err);
        }
      }
    };
    this.worker.onerror = (e) => {
      e.preventDefault();
      const message = e.message || 'Inference worker stopped (possibly out of memory)';
      // Every pending request fails (collection re-checks and batch jobs included), so nothing waits forever.
      for (const p of [...this.detects.values(), ...this.jobs.values(), ...this.crops.values(), ...this.searches.values(),
        ...this.extracts.values(), ...this.fingerprints.values(), ...this.readings.values(), ...this.encodes.values()]) p.reject(new Error(message));
      this.detects.clear(); this.jobs.clear(); this.crops.clear(); this.searches.clear(); this.extracts.clear(); this.encodes.clear();
      this.fingerprints.clear(); this.readings.clear();
      this.setStatus({ stage: 'failed', detail: message, provider: null });
      fail(new Error(message));
      this.onCrash(message);
    };
    this.worker.postMessage({ type: 'init', baseUrl, manifest, identities, preferWebGPU, phoneCompute });
  }

  private setStatus(s: RuntimeStatus) {
    this.status = s;
    this.onStatus(s);
  }

  whenReady(): Promise<void> {
    return this.ready;
  }

  async detect(captureId: number, bitmap: ImageBitmap) {
    await this.ready;
    return new Promise<{ width: number; height: number; boxes: OrientedBox[]; quads: Quad[]; ms: number }>((resolve, reject) => {
      this.detects.set(captureId, { resolve, reject });
      this.worker.postMessage({ type: 'detect', captureId, bitmap }, [bitmap]);
    });
  }

  recognize(job: RecognitionJob, onStep: (step: RecognitionStep, crop?: ImageBitmap) => void): Promise<RecognitionOutput> {
    return new Promise((resolve, reject) => {
      this.jobs.set(key(job), { resolve, reject, onStep });
      this.worker.postMessage({ type: 'recognize', ...job });
    });
  }

  /** Larger straightened crop for display, from the same capture. */
  displayCrop(captureId: number, quad: Quad, width = 630, height = 880): Promise<ImageBitmap> {
    const requestId = this.nextCrop++;
    return new Promise((resolve, reject) => {
      this.crops.set(requestId, { resolve, reject });
      this.worker.postMessage({ type: 'crop', requestId, captureId, quad, width, height });
    });
  }

  /** Embed and search a saved canonical crop (collection re-check). The bitmap is transferred. */
  async search(bitmap: ImageBitmap, games: string[] | null = null): Promise<Hit[]> {
    await this.ready;
    const requestId = this.nextCrop++;
    return new Promise((resolve, reject) => {
      this.searches.set(requestId, { resolve, reject });
      this.worker.postMessage({ type: 'embed', requestId, bitmap, games }, [bitmap]);
    });
  }

  /** Batch mode: storable crops of one card from the held capture. */
  async fingerprint(blob: Blob): Promise<string> {
    if (this.status.stage === 'failed') throw new Error(this.status.detail);
    const bitmap = await createImageBitmap(blob);
    const requestId = this.nextCrop++;
    return new Promise((resolve, reject) => {
      this.fingerprints.set(requestId, { resolve, reject });
      this.worker.postMessage({ type: 'fingerprint', requestId, bitmap }, [bitmap]);
    });
  }

  /** Set code and edition of a card, from the held capture or a stored zone; null without a reader in the bundle. */
  async readPrinting(source: { captureId: number; quad: Quad } | Blob, codes: string[]): Promise<PrintingReading | null> {
    if (!this.manifest.printing) return null;
    await this.ready;
    const from = source instanceof Blob ? { zone: await createImageBitmap(source, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }) } : source;
    return this.requestReading(from, codes, 'zone' in from ? [from.zone] : []);
  }

  /** Set code and edition of the largest card in a photo (consumed); null when it shows no card. */
  async readPhoto(photo: ImageBitmap, codes: string[]): Promise<PrintingReading | null> {
    if (!this.manifest.printing) { photo.close(); return null; }
    await this.ready;
    return this.requestReading({ photo }, codes, [photo]);
  }

  /** Whether a card carries a mark, from the held capture or its stored display crop; null without its reader in the bundle. */
  async readMark(source: { captureId: number; quad: Quad } | Blob, mark: CardMark): Promise<PrintingReading | null> {
    if (!(typeof mark === 'object' ? this.manifest.printing : mark === 'set-logo' ? this.manifest.setLogo : mark === 'foil-pattern' ? this.manifest.foilPattern : this.manifest.stamp)) return null;
    await this.ready;
    if (!(source instanceof Blob)) return this.request((requestId) => ({ type: 'read-mark', requestId, source, mark }), []);
    const card = await createImageBitmap(source, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    return this.request((requestId) => ({ type: 'read-mark', requestId, source: { card }, mark }), [card]);
  }

  private requestReading(source: Extract<ToWorker, { type: 'read-printing' }>['source'], codes: string[], transfer: Transferable[]): Promise<PrintingReading | null> {
    return this.request((requestId) => ({ type: 'read-printing', requestId, source, codes }), transfer);
  }

  private request(message: (requestId: number) => ToWorker, transfer: Transferable[]): Promise<PrintingReading | null> {
    const requestId = this.nextCrop++;
    return new Promise((resolve, reject) => {
      this.readings.set(requestId, { resolve, reject });
      this.worker.postMessage(message(requestId), transfer);
    });
  }

  extract(captureId: number, quad: Quad, zone = false): Promise<ExtractedCrops> {
    if (this.status.stage === 'failed') return Promise.reject(new Error(this.status.detail));
    const requestId = this.nextCrop++;
    return new Promise((resolve, reject) => {
      this.extracts.set(requestId, { resolve, reject });
      this.worker.postMessage({ type: 'extract', requestId, captureId, quad, display: { width: 630, height: 880 }, thumb: { width: 63, height: 88 }, zone: zone && !!this.manifest.printing });
    });
  }

  /** Dev only: the held capture as JPEG. */
  encodeCapture(captureId: number, quality = 0.9): Promise<Blob> {
    const requestId = this.nextCrop++;
    return new Promise((resolve, reject) => {
      this.encodes.set(requestId, { resolve, reject });
      this.worker.postMessage({ type: 'encode-capture', requestId, captureId, quality });
    });
  }

  /** `drop`: also free the worker's capture buffer (nothing capture-sized kept until the next capture). */
  release(captureId: number, drop = false): void {
    for (const [k, job] of this.jobs) {
      if (k.startsWith(`${captureId}|`)) { job.reject(new Error('released')); this.jobs.delete(k); }
    }
    this.worker.postMessage({ type: 'release', captureId, drop });
  }
}

function key(m: { captureId: number; instanceId: string; revision: number }): string {
  return `${m.captureId}|${m.instanceId}|${m.revision}`;
}
