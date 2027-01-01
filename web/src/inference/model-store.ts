// The bundle's model files in Cache Storage, each under its content hash: an update downloads only what changed.
import type { BundleManifest } from './protocol';

export interface ModelFile { path: string; sha256: string }

const STORE = 'tcg-models';
/** Stores of earlier app versions, one per bundle; their files are taken over when the content is the same. */
const OLD_STORES = 'tcg-bundle-';

export const fileUrl = (base: string, file: ModelFile) => `${base}${file.path}?v=${file.sha256.slice(0, 16)}`;

/** Every model file the app can load from this bundle. */
export function modelFiles(m: BundleManifest): ModelFile[] {
  return [encoderFile(m, false), encoderFile(m, true), detectorFile(m), galleryFile(m), m.printing, m.textDetector, m.setLogo, m.foilPattern]
    .filter((f): f is ModelFile => !!f).map(({ path, sha256 }) => ({ path, sha256 }));
}
/** WebGPU runs the fp16 encoder, WASM the int8 one; both use the fp16 detector (each where the bundle has it). */
export const encoderFile = (m: BundleManifest, gpu: boolean): ModelFile =>
  (gpu ? null : m.encoder.int8) ?? m.encoder.fp16 ?? { path: m.encoder.path, sha256: m.components.encoder };
export const detectorFile = (m: BundleManifest): ModelFile => m.detector.fp16 ?? { path: m.detector.path, sha256: m.components.detector };
export const galleryFile = (m: BundleManifest): ModelFile => ({ path: m.gallery.path, sha256: m.components.gallery });

/** Cache Storage can be unavailable (private mode) or full: the app then works without it. */
const attempt = async <T>(work: () => Promise<T>): Promise<T | null> => { try { return await work(); } catch { return null; } };

async function isFile(bytes: ArrayBuffer, file: ModelFile): Promise<boolean> {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return [...hash].map((b) => b.toString(16).padStart(2, '0')).join('') === file.sha256;
}

/** The same file from the store of an earlier version, moved into the present one. */
async function takeOver(base: string, file: ModelFile, store: Cache): Promise<ArrayBuffer | null> {
  for (const name of await caches.keys()) {
    if (!name.startsWith(OLD_STORES)) continue;
    const old = await (await caches.open(name)).match(base + file.path, { ignoreSearch: true });
    const bytes = await old?.arrayBuffer();
    if (!bytes || !(await isFile(bytes, file))) continue;
    await attempt(() => store.put(fileUrl(base, file), new Response(bytes))); // no space: used without storing
    return bytes;
  }
  return null;
}

/** A model file, from the store or the server. `progress` is called while it downloads, never for a stored file. */
export async function loadModelFile(base: string, file: ModelFile, progress: (loaded: number, total: number) => void): Promise<ArrayBuffer> {
  const url = fileUrl(base, file), store = await attempt(() => caches.open(STORE));
  if (store) {
    const stored = await attempt(async () => (await (await store.match(url))?.arrayBuffer()) ?? takeOver(base, file, store));
    if (stored) return stored;
  }
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`Failed to load ${url} (${response.status})`);
  const total = Number(response.headers.get('content-length')) || undefined, reader = response.body.getReader();
  // One buffer when the size is known (no chunk list + copy: big models are tight on phones).
  let bytes = new Uint8Array(total ?? 0), loaded = 0, lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.byteLength > bytes.byteLength) {
      const grown = new Uint8Array(Math.max(bytes.byteLength * 2, loaded + value.byteLength));
      grown.set(bytes.subarray(0, loaded));
      bytes = grown;
    }
    bytes.set(value, loaded);
    loaded += value.byteLength;
    if (performance.now() - lastPost > 150) {
      progress(loaded, total ?? loaded);
      lastPost = performance.now();
    }
  }
  progress(loaded, loaded);
  const exact = (loaded === bytes.byteLength ? bytes : bytes.slice(0, loaded)).buffer as ArrayBuffer;
  // Stored only with the expected content: a release can replace the file during the download.
  if (store) await attempt(async () => { if (await isFile(exact, file)) await store.put(url, new Response(exact)); });
  return exact;
}

/** Deletes every stored file this bundle does not use, and the stores of earlier versions. */
export async function dropOldModels(base: string, files: readonly ModelFile[]): Promise<void> {
  await attempt(async () => {
    const store = await caches.open(STORE), wanted = new Set(files.map((f) => new URL(fileUrl(base, f), 'https://any.invalid').href));
    const key = (request: Request) => new URL(request.url, 'https://any.invalid').href;
    for (const request of await store.keys()) if (!wanted.has(key(request))) await store.delete(request);
    // Files that are loaded on first use only are taken over before their old store goes.
    for (const file of files) if (!(await store.match(fileUrl(base, file)))) await takeOver(base, file, store);
    for (const name of await caches.keys()) if (name.startsWith(OLD_STORES)) await caches.delete(name);
  });
}
