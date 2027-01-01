import { describe, expect, it } from 'vitest';
import { Catalog } from '../src/recognition/catalog';
import { loadPages, savePage, totals } from '../src/collection/store';
import type { PriceService } from '../src/prices/service';
import { KEEP_OPEN } from '../src/recognition/checklist';
import { PageSession, pageCounts, reviewStatus, type RecognitionJob, type RecognitionOutput, type Recognizer } from '../src/session/page';
import { boxCorners, type OrientedBox } from '../src/vision/quad';

const ids = ['onepiece:en:OP01-001', 'onepiece:en:OP01-002', 'onepiece:en:OP01-003', 'onepiece:en:OP01-004'];
const catalog = new Catalog(ids.map((id) => ({ id, game: 'onepiece', language: 'en', cardId: id.split(':')[2], name: id, family: id, finish: 'unknown', printing: 'unknown' })));
const prices: PriceService = { description: 'test', quotes: async (list) => new Map(list.map((id) => [id, null])) };
const bitmap = () => ({ width: 1000, height: 800, close() {} }) as unknown as ImageBitmap;
const grid = (n: number): OrientedBox[] => Array.from({ length: n }, (_, i) => ({ cx: 100 + (i % 3) * 200, cy: 100 + Math.floor(i / 3) * 250, w: 220, h: 160, angle: Math.PI / 2, score: 0.9 }));
const tick = () => new Promise((r) => setTimeout(r, 0));

type Plan = (job: RecognitionJob, index: number) => Promise<RecognitionOutput> | 'hang';

function fake(boxes: OrientedBox[], plan: Plan) {
  const calls: RecognitionJob[] = [];
  const released: number[] = [];
  const recognizer: Recognizer = {
    detect: async () => ({ width: 1000, height: 800, boxes, quads: boxes.map(boxCorners), ms: 5 }),
    recognize: (job, onStep) => {
      calls.push(job);
      onStep('rectified');
      onStep('embedded');
      onStep('searched');
      const r = plan(job, calls.length - 1);
      return r === 'hang' ? new Promise(() => {}) : r;
    },
    release: (id) => released.push(id),
  };
  return { recognizer, calls, released };
}

const hit = (i: number, score = 0.8): RecognitionOutput => ({
  hits: [{ identity: ids[i % ids.length], row: 0, score }, { identity: ids[(i + 1) % ids.length], row: 1, score: 0.3 }],
  quality: { shortSide: 200, glare: 0 }, ms: { rectify: 1, embed: 1, search: 1 },
});

describe('page session', () => {
  it('processes nine cards independently, keeping duplicate copies', async () => {
    const { recognizer, calls } = fake(grid(9), async (_j, i) => (i === 4 ? { ...hit(0, 0.2), quality: { shortSide: 200, glare: 0.3 } } : hit(i % 2)));
    const s = new PageSession(recognizer, { catalog, prices, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    await tick();
    expect(calls).toHaveLength(9);
    expect(pageCounts(s.page)).toMatchObject({ found: 9, ready: 8, attention: 1, checking: 0 });
    expect(s.page.instances[4].reason).toBe('glare');
    expect(s.page.status).toBe('settled');
    // Two pockets with the same identity are two physical copies.
    const same = s.page.instances.filter((i) => i.decision?.kind === 'matched' && i.decision.top.identity === ids[0]);
    expect(same.length).toBeGreaterThan(1);
  });

  it('supports zero and more than nine detections without padding or truncation', async () => {
    const zero = new PageSession(fake([], async () => hit(0)).recognizer, { catalog, prices, preferredLanguage: () => 'en' });
    await zero.capture(bitmap());
    expect(zero.page.status).toBe('settled');
    expect(zero.page.instances).toHaveLength(0);
    const many = new PageSession(fake(grid(14), async (_j, i) => hit(i)).recognizer, { catalog, prices, preferredLanguage: () => 'en' });
    await many.capture(bitmap());
    expect(many.page.instances).toHaveLength(14);
    const limited = new PageSession(fake(grid(14), async (_j, i) => hit(i)).recognizer, { catalog, prices, preferredLanguage: () => 'en', maxInstances: 10 });
    await limited.capture(bitmap());
    expect(limited.page.instances).toHaveLength(10);
    expect(limited.page.overLimit).toBe(4);
  });

  it('times out a stuck card without blocking the others, and ignores its late result', async () => {
    let release: (v: RecognitionOutput) => void = () => {};
    const { recognizer } = fake(grid(3), (_j, i) => (i === 0 ? new Promise((r) => { release = r; }) : Promise.resolve(hit(i))));
    const s = new PageSession(recognizer, { catalog, prices, preferredLanguage: () => 'en', cardTimeoutMs: 20 });
    await s.capture(bitmap());
    expect(s.page.instances[0]).toMatchObject({ state: 'needs-attention', reason: 'timeout' });
    expect(pageCounts(s.page).ready).toBe(2);
    release(hit(0));
    await tick();
    expect(s.page.instances[0].state).toBe('needs-attention');
  });

  it('retries one card at the back of the queue and skips another', async () => {
    let attempt = 0;
    const { recognizer, calls } = fake(grid(2), async (job) => (job.instanceId.endsWith(':1') && attempt++ === 0 ? hit(0, 0.1) : hit(1)));
    const s = new PageSession(recognizer, { catalog, prices, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    expect(s.page.instances[0].state).toBe('needs-attention');
    s.retry(s.page.instances[0].id);
    await tick();
    await tick();
    expect(s.page.instances[0].state).toBe('confirmed');
    expect(calls.at(-1)?.revision).toBe(1);
    expect(s.page.status).toBe('settled');
  });

  it('drops results from a previous page generation', async () => {
    let finish: (v: RecognitionOutput) => void = () => {};
    const { recognizer, released } = fake(grid(1), () => new Promise((r) => { finish = r; }));
    const s = new PageSession(recognizer, { catalog, prices, preferredLanguage: () => 'en' });
    const done = s.capture(bitmap());
    await tick();
    s.nextPage();
    finish(hit(0));
    await done;
    expect(s.page.instances).toHaveLength(0);
    expect(s.page.pageNumber).toBe(2);
    expect(released).toContain(1);
  });

  it('refuses a second batch while one is active', async () => {
    const { recognizer } = fake(grid(1), () => 'hang');
    const s = new PageSession(recognizer, { catalog, prices, preferredLanguage: () => 'en', cardTimeoutMs: 50 });
    void s.capture(bitmap());
    await tick();
    await expect(s.capture(bitmap())).rejects.toThrow('already active');
  });

  it('saves idempotently per revision', async () => {
    const s = new PageSession(fake(grid(2), async (_j, i) => hit(i)).recognizer, { catalog, prices, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    s.markSaved();
    s.markSaved();
    expect(s.page.savedRevision).toBe(1);
    expect(s.page.instances).toHaveLength(2);
  });
});

describe('user corrections', () => {
  it('resolves a needs-attention card by choosing a candidate, and "none" never counts as recognized', async () => {
    const s = new PageSession(fake(grid(2), async () => hit(0, 0.1)).recognizer, { catalog, prices, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    expect(s.page.instances.every((i) => i.state === 'needs-attention')).toBe(true);
    s.choose(s.page.instances[0].id, ids[2]);
    expect(s.page.instances[0]).toMatchObject({ state: 'confirmed', userChoice: { identity: ids[2] } });
    s.chooseNone(s.page.instances[1].id);
    expect(s.page.instances[1].state).toBe('skipped');
    expect(pageCounts(s.page)).toMatchObject({ ready: 1, skipped: 1 });
  });
});

describe('card backs', () => {
  const backCatalog = new Catalog([
    ...ids.map((id) => ({ id, game: 'onepiece', language: 'en', cardId: id.split(':')[2], name: id, family: id, finish: 'unknown', printing: 'unknown' })),
    { id: 'back:onepiece', game: 'onepiece', language: 'any', cardId: 'back', name: 'Card back', family: 'back:onepiece', finish: 'n/a', printing: 'n/a', kind: 'back' as const },
  ]);
  const backHit = (score = 0.85): RecognitionOutput => ({
    hits: [{ identity: 'back:onepiece', row: 9, score }, { identity: ids[0], row: 0, score: 0.3 }],
    quality: { shortSide: 200, glare: 0 }, ms: { rectify: 1, embed: 1, search: 1 },
  });

  it('settles backs in their own terminal state: not ready, not attention, not priced', async () => {
    const quoted: string[][] = [];
    const spy: PriceService = { description: 'spy', quotes: async (list) => { quoted.push([...list]); return new Map(list.map((id) => [id, null])); } };
    const { recognizer } = fake(grid(9), async (_j, i) => (i === 2 || i === 6 ? backHit() : hit(i)));
    const s = new PageSession(recognizer, { catalog: backCatalog, prices: spy, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    await tick();
    expect(s.page.status).toBe('settled');
    expect(pageCounts(s.page)).toMatchObject({ found: 9, ready: 7, backs: 2, attention: 0, checking: 0, skipped: 0 });
    const backs = s.page.instances.filter((i) => i.state === 'back');
    expect(backs.map((i) => i.number)).toEqual([3, 7]);
    for (const b of backs) {
      expect(b).toMatchObject({ reason: null, value: null, valueState: 'idle' });
      expect(b.decision?.kind).toBe('back');
    }
    // Only real matches are priced.
    expect(quoted.flat()).not.toContain('back:onepiece');
    expect(quoted).toHaveLength(7);
    // A back cannot be skipped, but the user can still correct it to a card.
    s.skip(backs[0].id);
    expect(s.instance(backs[0].id)?.state).toBe('back');
    s.choose(backs[0].id, ids[1]);
    expect(s.instance(backs[0].id)).toMatchObject({ state: 'confirmed', userChoice: { identity: ids[1] } });
    expect(pageCounts(s.page)).toMatchObject({ ready: 8, backs: 1 });
  });

  it('keeps a weak back hit as needs-attention, never as a match', async () => {
    const { recognizer } = fake(grid(1), async () => backHit(0.5));
    const s = new PageSession(recognizer, { catalog: backCatalog, prices, preferredLanguage: () => 'en' });
    await s.capture(bitmap());
    expect(s.page.instances[0]).toMatchObject({ state: 'needs-attention', reason: 'match-unclear' });
  });

  it('never saves backs to the collection, and a page with backs is not partial', async () => {
    const store = new Map<string, string>();
    const g = globalThis as { localStorage?: unknown };
    const previous = g.localStorage;
    g.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v), removeItem: (k: string) => void store.delete(k) };
    try {
      const { recognizer } = fake(grid(3), async (_j, i) => (i === 1 ? backHit() : hit(i)));
      const s = new PageSession(recognizer, { catalog: backCatalog, prices, preferredLanguage: () => 'en' });
      await s.capture(bitmap());
      expect(await savePage(s.page, backCatalog)).toBe(true);
      const [saved] = loadPages();
      expect(saved.cards.map((c) => c.number)).toEqual([1, 3]);
      expect(saved.cards.every((c) => c.identity && !c.identity.startsWith('back:'))).toBe(true);
      expect(saved.partial).toBe(false);
      expect(totals([saved]).cards).toBe(2);
    } finally {
      g.localStorage = previous;
    }
  });
});

describe('reading the card is part of the scan', () => {
  const art = { game: 'yugioh', language: 'en', family: 'art', name: 'Slifer', finish: 'unknown', printing: 'unknown' };
  const printed = new Catalog([{ ...art, id: 'art', cardId: '1', kind: 'artwork' as const }, { ...art, id: 'a', cardId: 'AAA-EN001' }, { ...art, id: 'b', cardId: 'BBB-EN002' }]);
  const quote = (amount: number) => ({ amount, currency: 'EUR', basis: 'x', asOf: '', source: '' });
  const priced: PriceService = { description: 'test', quotes: async (list) => new Map(list.map((id) => [id, quote(id === 'b' ? 90 : 1)])) };
  const found = async (): Promise<RecognitionOutput> => ({ ...hit(0), hits: [{ identity: 'art', row: 0, score: 0.8 }] });
  const reading = { code: 'AAA-DE001', language: 'de', edition: null };
  const session = (readPrinting: NonNullable<Recognizer['readPrinting']>, cards = 1, options = {}, service = priced) =>
    new PageSession({ ...fake(grid(cards), found).recognizer, readPrinting }, { catalog: printed, prices: service, preferredLanguage: () => 'en', ...options });
  const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

  it('a page is not settled and a card not confirmed before its set code is read', async () => {
    let answer: (r: typeof reading) => void = () => {};
    const s = session(() => new Promise((r) => { answer = r; }));
    const states: string[] = [];
    s.subscribe(() => { const c = s.page.instances[0]; if (c) states.push(`${s.page.status} ${c.state} ${c.value?.cue?.kind ?? '-'}`); });
    const done = s.capture(bitmap());
    await wait(5);
    expect(s.page).toMatchObject({ status: 'processing', instances: [{ state: 'verifying', step: 'read' }] });
    answer(reading);
    await done;
    await tick();
    expect(s.page).toMatchObject({ status: 'settled', instances: [{ state: 'confirmed', decision: { preferred: { id: 'a' } } }] });
    // The 90 € printing was possible until the code was read: the user is never asked about it.
    expect(states.filter((x) => x.includes('check-variant'))).toEqual([]);
  });

  it('matches every card before reading the first one', async () => {
    const order: string[] = [];
    const s = session(async () => { order.push(s.page.instances.map((i) => (i.matchedAt !== null ? 'm' : '-')).join('')); return reading; }, 3);
    await s.capture(bitmap());
    expect(order).toEqual(['mmm', 'mmm', 'mmm']);
  });

  it('a reader that hangs holds the page up once and leaves the versions open', async () => {
    let calls = 0;
    const s = session(() => { calls++; return new Promise(() => {}); }, 3, { readTimeoutMs: 20 });
    await s.capture(bitmap());
    await tick();
    expect(calls).toBe(1);
    expect(s.page.status).toBe('settled');
    expect(s.page.instances.every((i) => i.state === 'confirmed' && i.value?.cue?.kind === 'check-variant')).toBe(true);
  });

  it('waits for prices before it settles, but not forever', async () => {
    const s = session(async () => reading, 1, { priceWaitMs: 20 }, { description: 'slow', quotes: () => new Promise(() => {}) });
    await s.capture(bitmap());
    expect(s.page.status).toBe('processing');
    await wait(40);
    expect(s.page.status).toBe('settled');
  });

  it('a reading that arrives after the page was left changes nothing', async () => {
    let answer: (r: typeof reading) => void = () => {};
    const s = session(() => new Promise((r) => { answer = r; }));
    const done = s.capture(bitmap());
    await wait(5);
    s.nextPage();
    answer(reading);
    await done;
    expect(s.page).toMatchObject({ status: 'empty', instances: [] });
  });
});

describe('answers of the user', () => {
  const art = { id: 'yugioh:en:art', game: 'yugioh', language: 'en', cardId: 'art', name: 'Shien', family: 'f', finish: 'unknown', printing: 'unknown', kind: 'artwork' as const };
  const print = (finish: string) => ({ id: `yugioh:en:STON-EN013:${finish}`, game: 'yugioh', language: 'en', cardId: 'STON-EN013', name: 'Shien', family: 'f', finish, printing: 'Strike of Neos' });
  const cards = new Catalog([art, print('Super Rare'), print('Ultimate Rare')]);
  const q = (amount: number, first: number) => ({ amount, currency: 'EUR', basis: 'test', asOf: '2026-12-31', source: 'test', finish: 'Unlimited', finishes: [{ finish: '1st Edition', amount: first }] });
  const priced: PriceService = { description: 'test', quotes: async (list) => new Map(list.map((id) => [id, id.endsWith('Super Rare') ? q(3.83, 4.19) : id.endsWith('Ultimate Rare') ? q(35, 94) : null])) };
  const scanned = async () => {
    const { recognizer } = fake(grid(1), async () => ({ ...hit(0), hits: [{ identity: art.id, row: 0, score: 0.9 }] }));
    const s = new PageSession({ ...recognizer, readPrinting: async () => ({ code: 'STON-DE013', language: 'de', edition: null }) }, { catalog: cards, prices: priced, preferredLanguage: () => 'de' });
    await s.capture(bitmap());
    await tick();
    const id = s.page.instances[0].id;
    return { s, id, status: () => reviewStatus(s.instance(id)!, cards), price: () => s.instance(id)!.value?.preferred?.amount ?? null };
  };

  it('settle a card, one that changes nothing in price is not asked', async () => {
    const { s, id, status, price } = await scanned();
    expect(status()).toBe('ask');
    s.answer(id, 'rarity', 'Super Rare');
    expect([status(), price()]).toEqual(['done', 3.83]);
    s.answer(id, 'rarity', 'Ultimate Rare');
    expect(status()).toBe('ask');
    s.answer(id, 'edition', '1st Edition');
    expect([status(), price()]).toEqual(['done', 94]);
  });

  it('a card kept open keeps its versions and is not checked by the user', async () => {
    const { s, id, status } = await scanned();
    s.answer(id, 'rarity', KEEP_OPEN);
    s.answer(id, 'edition', KEEP_OPEN);
    expect(status()).toBe('kept');
    expect(s.instance(id)!.userChoice).toBeNull();
    expect((s.instance(id)!.decision as { plausible: unknown[] }).plausible).toHaveLength(2);
  });
});
