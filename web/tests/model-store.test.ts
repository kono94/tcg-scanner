import { createHash } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { dropOldModels, fileUrl, loadModelFile, type ModelFile } from '../src/inference/model-store';

const BASE = 'https://scanner.test/bundle/';
const bytes = (text: string) => new TextEncoder().encode(text);
const file = (path: string, text: string): ModelFile => ({ path, sha256: createHash('sha256').update(text).digest('hex') });
const text = (b: ArrayBuffer) => new TextDecoder().decode(b);

/** Cache Storage in memory. */
class MemoryCache {
  entries = new Map<string, Uint8Array>();
  full = false;
  async match(url: string | Request, options?: { ignoreSearch?: boolean }) {
    const wanted = typeof url === 'string' ? url : url.url;
    const key = [...this.entries.keys()].find((k) => (options?.ignoreSearch ? k.split('?')[0] === wanted.split('?')[0] : k === wanted));
    return key ? new Response(this.entries.get(key)!.slice()) : undefined;
  }
  async put(url: string, response: Response) {
    if (this.full) throw new Error('QuotaExceededError');
    this.entries.set(url, new Uint8Array(await response.arrayBuffer()));
  }
  async keys() { return [...this.entries.keys()].map((url) => ({ url }) as Request); }
  async delete(request: Request) { return this.entries.delete(request.url); }
}

let stores: Map<string, MemoryCache>, server: Map<string, string>, fetched: string[];
const open = (name: string) => { if (!stores.has(name)) stores.set(name, new MemoryCache()); return stores.get(name)!; };
const load = (f: ModelFile) => loadModelFile(BASE, f, () => {});

beforeEach(() => {
  stores = new Map(); server = new Map(); fetched = [];
  vi.stubGlobal('caches', { open: async (n: string) => open(n), keys: async () => [...stores.keys()], delete: async (n: string) => stores.delete(n) });
  vi.stubGlobal('fetch', async (url: string) => {
    fetched.push(url);
    const body = server.get(url.slice(BASE.length).split('?')[0]);
    return body === undefined ? new Response(null, { status: 404 }) : new Response(body);
  });
});
afterEach(() => { vi.unstubAllGlobals(); });

describe('model store', () => {
  it('downloads only the file that changed and deletes its old content', async () => {
    const encoder = file('encoder', 'E1'), reader = file('reader', 'R1'), newer = file('reader', 'R2');
    server.set('encoder', 'E1').set('reader', 'R1');
    await load(encoder); await load(reader);
    await dropOldModels(BASE, [encoder, reader]);
    server.set('reader', 'R2'); fetched = [];
    expect(text(await load(encoder))).toBe('E1');
    expect(text(await load(newer))).toBe('R2');
    await dropOldModels(BASE, [encoder, newer]);
    expect(fetched).toEqual([fileUrl(BASE, newer)]);
    expect([...open('tcg-models').entries.keys()].sort()).toEqual([fileUrl(BASE, encoder), fileUrl(BASE, newer)].sort());
  });

  it('takes identical files over from an earlier version and deletes its store', async () => {
    const encoder = file('encoder', 'E1'), reader = file('reader', 'R2'), logo = file('logo', 'L1');
    for (const [path, body] of [['encoder', 'E1'], ['reader', 'R1'], ['logo', 'L1']]) open('tcg-bundle-old').entries.set(`${BASE}${path}?v=old`, bytes(body));
    open('someone-elses').entries.set('x', bytes('x'));
    server.set('reader', 'R2');
    expect(text(await load(encoder))).toBe('E1');
    expect(text(await load(reader))).toBe('R2');
    await dropOldModels(BASE, [encoder, reader, logo]);
    expect(text(await load(logo))).toBe('L1');
    expect(fetched).toEqual([fileUrl(BASE, reader)]);
    expect([...stores.keys()].sort()).toEqual(['someone-elses', 'tcg-models']);
  });

  it('does not store a file whose content is not the expected one', async () => {
    const reader = file('reader', 'R2');
    server.set('reader', 'R1');
    await load(reader);
    expect(open('tcg-models').entries.size).toBe(0);
  });

  it('works without storage and with a full one', async () => {
    const encoder = file('encoder', 'E1');
    server.set('encoder', 'E1');
    open('tcg-models').full = true;
    expect(text(await load(encoder))).toBe('E1');
    vi.stubGlobal('caches', undefined);
    expect(text(await load(encoder))).toBe('E1');
    expect(fetched).toHaveLength(2);
  });
});
