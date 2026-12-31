import { expect, test } from '@playwright/test';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

// Pokémon cards whose picture exists in several sets, through the app's own path: match, collector number from the held
// capture and from the stored crop, decision. Phone photos of German cards the picture alone puts into the wrong
// set, and reference scans of old reprints.
const data = join(import.meta.dirname, '../../datasets'), captures = join(data, 'sources/phone/captures/2026-10-18'), gallery = join(data, 'curated/recognition/gallery/pokemon/en');
const PHOTOS = [{ photo: '1792325259030_p49', picture: 'sv08.5-022', card: 'sv03.5-134' }, { photo: '1792325219679_p45', picture: 'sv08.5-022', card: 'sv03.5-134' }];
const SCANS = ['base1-4', 'base4-4', 'lc-3', 'base2-1', 'base4-5', 'base5-19', 'xy12-1', 'neo2-31'];

test('the collector number settles the set of a reprinted picture', async ({ page }) => {
  test.skip(!existsSync(captures) || !existsSync(gallery), 'phone captures or references are not checked out');
  const scan = (id: string) => join(gallery, id, readdirSync(join(gallery, id)).find((f) => /^reference-.*\.(webp|jpg|png)$/.test(f))!);
  await page.route('**/test-cards/*', (r) => {
    const name = decodeURIComponent(r.request().url().split('/').pop()!), file = name.includes('_p') ? join(captures, `${name}.jpg`) : scan(name);
    return r.fulfill({ body: readFileSync(file), contentType: file.endsWith('webp') ? 'image/webp' : file.endsWith('png') ? 'image/png' : 'image/jpeg' });
  });
  await page.goto('/?wasm');
  await page.waitForFunction(() => 'tcgDebug' in window);
  const input = [...PHOTOS.map((p) => ({ file: p.photo, card: p.card, picture: p.picture as string | null, quads: (JSON.parse(readFileSync(join(captures, `${p.photo}.json`), 'utf8')) as { detections: { quad_capture_px: number[][] }[] }).detections.map((d) => d.quad_capture_px) })),
    ...SCANS.map((card) => ({ file: card, card, picture: null, quads: null as number[][][] | null }))];
  const rows = await page.evaluate(async (input) => {
    const { ready, recognizer: r } = (window as unknown as { tcgDebug: { ready(): Promise<void>; recognizer: any } }).tcgDebug;
    await ready.call((window as any).tcgDebug);
    const src = '/src/recognition/';
    const [{ Catalog }, policy] = await Promise.all(['catalog', 'policy'].map((m) => import(/* @vite-ignore */ `${src}${m}.ts`)));
    const catalog = new Catalog((await (await fetch('/bundle/catalog.json')).json()).cards), out = [];
    for (const [n, { file, card, picture, quads }] of input.entries()) {
      const image = await createImageBitmap(await (await fetch(`/test-cards/${file}`)).blob()), x = 40, y = 30, W = quads ? image.width : 480, H = quads ? image.height : Math.round((480 * image.height) / image.width);
      const c = new OffscreenCanvas(quads ? W : W + 80, quads ? H : H + 60), ctx = c.getContext('2d')!;
      ctx.fillStyle = '#4a3a30'; ctx.fillRect(0, 0, c.width, c.height); ctx.drawImage(image, quads ? 0 : x, quads ? 0 : y, W, H);
      const captureId = 7000 + n;
      await r.detect(captureId, await createImageBitmap(c));
      for (const quad of quads ?? [[[x, y], [x + W - 1, y], [x + W - 1, y + H - 1], [x, y + H - 1]]]) {
        const { hits } = await r.recognize({ captureId, instanceId: '0', revision: 0, quad, games: ['pokemon'] }, () => {});
        const d = policy.decideMatch(hits, catalog, { preferredLanguage: 'en', languageFromSetting: true });
        if (d.kind !== 'matched' || (picture && d.preferred.cardId !== picture)) continue;
        const mark = policy.cardMarks(d, catalog).find((m: unknown) => typeof m === 'object'), t = performance.now();
        const held = mark && await r.readMark({ captureId, quad }, mark), ms = Math.round(performance.now() - t);
        const stored = mark && await r.readMark((await r.extract(captureId, quad)).display, mark);
        const m = held?.number ? policy.applyPrinting(d, hits, held, catalog, 'en') : d;
        out.push({ file, card, matched: d.preferred.cardId, settled: m.preferred.cardId, open: m.plausible.length, held: held?.number, stored: stored?.number, ms });
      }
    }
    return out;
  }, input);
  console.log(rows.map((r) => `${r.file}: ${r.matched} -> ${r.settled} (${r.held} / ${r.stored}) ${r.ms} ms`).join('\n'));
  expect(rows.length).toBe(PHOTOS.length + SCANS.length);
  for (const r of rows) expect([r.settled, r.open, r.held], r.file).toEqual([r.card, 1, r.stored]);
});
