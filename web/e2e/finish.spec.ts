import { expect, test } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

// Reverse holos and other versions of later EX cards through the app's own path: match, held capture
// and stored crop, set logo or foil pattern, decision. Real cards cut out of videos (they were also used to train the
// readers, so this checks the browser against Python, not their accuracy).
const folder = join(import.meta.dirname, '../../datasets/curated/finish'), labels = join(folder, 'labels.json');
interface Labelled { file: string; source: string; card: string; finish?: string; logo?: boolean }
// Many of these reverse holos look most like the same picture in another set; the pattern settles that too.
const PATTERN = ['tL0cVyZfRd0', 'GUdq-X7CrnA', 'PGoQqy7LUXE', 'iedVscFIWYw'], PLAIN = ['jjeK6bGEroA', '-JYWLJ66Uvo'];
type Row = Labelled & { reverse: boolean };

const CASES = [
  { mark: 'set-logo', rows: (all: Labelled[]): Row[] => all.filter((c) => c.logo !== undefined).map((c) => ({ ...c, reverse: c.logo! })) },
  { mark: 'foil-pattern', rows: (all: Labelled[]): Row[] => all.filter((c) => [...PATTERN, ...PLAIN].includes(c.source) && c.finish).map((c) => ({ ...c, reverse: c.finish === 'R' })) },
];

for (const { mark, rows: rowsOf } of CASES) test(`reverse holos are told by their ${mark} like in Python`, async ({ page }) => {
  test.skip(!existsSync(labels), 'labelled finishes are not checked out');
  const all = rowsOf((JSON.parse(readFileSync(labels, 'utf8')) as { cards: Labelled[] }).cards);
  const spread = (reverse: boolean) => { const own = all.filter((c) => c.reverse === reverse); return own.filter((_, i) => i % Math.floor(own.length / 8) === 0).slice(0, 8); };
  const cards = [...spread(true), ...spread(false)];
  await page.route('**/test-cards/*', (r) => r.fulfill({ body: readFileSync(join(folder, 'cards', decodeURIComponent(r.request().url().split('/').pop()!))), contentType: 'image/jpeg' }));
  await page.goto('/?wasm');
  await page.waitForFunction(() => 'tcgDebug' in window);
  const rows = await page.evaluate(async ({ files, mark }) => {
    const { ready, recognizer: r } = (window as unknown as { tcgDebug: { ready(): Promise<void>; recognizer: any } }).tcgDebug;
    await ready.call((window as any).tcgDebug);
    const src = '/src/recognition/';
    const [{ Catalog }, policy] = await Promise.all(['catalog', 'policy'].map((m) => import(/* @vite-ignore */ `${src}${m}.ts`)));
    const catalog = new Catalog((await (await fetch('/bundle/catalog.json')).json()).cards), out = [];
    for (const [n, file] of files.entries()) {
      const image = await createImageBitmap(await (await fetch(`/test-cards/${file}`)).blob()), x = 40, y = 30, { width: W, height: H } = image;
      const c = new OffscreenCanvas(W + 80, H + 60), ctx = c.getContext('2d')!;
      ctx.fillStyle = '#4a3a30'; ctx.fillRect(0, 0, c.width, c.height); ctx.drawImage(image, x, y);
      const quad = [[x, y], [x + W - 1, y], [x + W - 1, y + H - 1], [x, y + H - 1]], captureId = 6000 + n;
      await r.detect(captureId, await createImageBitmap(c));
      const { hits } = await r.recognize({ captureId, instanceId: '0', revision: 0, quad, games: ['pokemon'] }, () => {});
      const d = policy.decideMatch(hits, catalog, { preferredLanguage: 'en', languageFromSetting: true }), t = performance.now();
      const held = await r.readMark({ captureId, quad }, mark), ms = Math.round(performance.now() - t);
      const stored = await r.readMark((await r.extract(captureId, quad)).display, mark);
      const m = policy.applyPrinting(d, hits, held, catalog, 'en');
      out.push({ file, matched: d.preferred?.cardId ?? d.kind, settled: m.preferred?.cardId ?? m.kind, marks: policy.cardMarks(d, catalog), held: held.reverse, stored: stored.reverse, ms });
    }
    return out;
  }, { files: cards.map((c) => c.file), mark });
  console.log(rows.map((r, i) => `${r.file} ${cards[i].card}: ${r.matched} -> ${r.settled} ${r.marks} ${r.held}/${r.stored} ${r.ms} ms`).join('\n'));
  for (const [i, r] of rows.entries()) {
    const wrong = !cards[i].reverse; // open is allowed, the opposite is not
    expect([r.held, r.stored], r.file).not.toContain(wrong);
  }
  expect(rows.filter((r) => r.held !== null).length).toBeGreaterThan(11);
  expect(rows.filter((r) => r.marks.includes(mark)).length).toBeGreaterThan(7);
});
