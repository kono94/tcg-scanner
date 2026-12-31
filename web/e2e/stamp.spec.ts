import { expect, test } from '@playwright/test';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

// Old Pokémon cards through the app's own path: match, held capture and stored crop, stamp, decision.
// Rendered from catalog references (no photographed 1st Edition cards are available), each with its stamp and with it painted over.
const gallery = join(import.meta.dirname, '../../datasets/curated/recognition/gallery/pokemon/en');
const CARDS = ['base1-17', 'base3-5', 'neo1-21', 'base1-73', 'neo1-105', 'neo2-20'];

test('the 1st Edition stamp is read on Pokémon, Trainer and Energy cards', async ({ page }) => {
  test.skip(!existsSync(gallery), 'references are not checked out');
  await page.route('**/test-refs/*', (r) => {
    const dir = join(gallery, r.request().url().split('/').pop()!), file = readdirSync(dir).filter((f) => /\.(webp|png|jpg)$/.test(f)).sort()[0];
    return r.fulfill({ body: readFileSync(join(dir, file)), contentType: `image/${file.split('.').pop()!.replace('jpg', 'jpeg')}` });
  });
  await page.goto('/?wasm');
  await page.waitForFunction(() => 'tcgDebug' in window);
  const rows = await page.evaluate(async (ids) => {
    const { ready, recognizer: r } = (window as unknown as { tcgDebug: { ready(): Promise<void>; recognizer: any } }).tcgDebug;
    await ready.call((window as any).tcgDebug);
    const src = '/src/recognition/';
    const [{ Catalog }, policy, { stampRegion }] = await Promise.all(['catalog', 'policy', 'stamp'].map((m) => import(/* @vite-ignore */ `${src}${m}.ts`)));
    const catalog = new Catalog((await (await fetch('/bundle/catalog.json')).json()).cards), out = [];
    for (const [n, erase] of [false, true].entries()) {
      const W = 300, H = 419, c = new OffscreenCanvas(1200, 1100), ctx = c.getContext('2d')!, quads: number[][][] = [];
      ctx.fillStyle = '#4a3a30'; ctx.fillRect(0, 0, c.width, c.height);
      for (const [i, id] of ids.entries()) {
        const x = 60 + (i % 3) * 380, y = 70 + Math.floor(i / 3) * 500, place = catalog.get(`pokemon:en:${id}`).stamp;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(await createImageBitmap(await (await fetch(`/test-refs/${id}`)).blob()), x, y, W, H);
        if (erase) {
          // Cover the stamp with the card's own colour beside it.
          const s = stampRegion(place), k = W / 630, left = s.x + s.width - 74, top = place === 'top' ? s.y + s.height - 71 : s.y + 22;
          const px = ctx.getImageData(x + (left + 56) * k, y + (top + (place === 'left' ? 48 : 24)) * k, 1, 1).data;
          ctx.fillStyle = `rgb(${px[0]},${px[1]},${px[2]})`; ctx.fillRect(x + (left - 6) * k, y + (top - 6) * k, 64 * k, 61 * k);
        }
        quads.push([[x, y], [x + W, y], [x + W, y + H], [x, y + H]]);
      }
      await r.detect(5000 + n, await createImageBitmap(c));
      for (const [i, quad] of quads.entries()) {
        const { hits } = await r.recognize({ captureId: 5000 + n, instanceId: String(i), revision: 0, quad, games: ['pokemon'] }, () => {});
        const d = policy.decideMatch(hits, catalog, { preferredLanguage: 'en', languageFromSetting: true }), place = policy.cardMarks(d, catalog).find((m: unknown) => typeof m === 'string' && m !== 'foil-pattern');
        const held = place && await r.readMark({ captureId: 5000 + n, quad }, place), t = performance.now();
        const stored = place && await r.readMark((await r.extract(5000 + n, quad)).display, place);
        const m = held ? policy.applyPrinting(d, hits, held, catalog, 'en') : d;
        out.push({ id: ids[i], erase, matched: m.preferred?.cardId ?? m.kind, held: held?.edition ?? null, stored: stored?.edition ?? null, ms: Math.round(performance.now() - t) });
      }
    }
    return out;
  }, CARDS);
  console.log(rows.map((r) => `${r.id}${r.erase ? ' plain' : ''}: ${r.matched} ${r.held}/${r.stored} ${r.ms} ms`).join('\n'));
  for (const r of rows.filter((x) => !x.erase)) expect([r.matched, r.held, r.stored], r.id).toEqual([r.id, '1st Edition', '1st Edition']);
  // An uneven patch may leave it open; it must never be taken for a stamp.
  const plain = rows.filter((r) => r.erase);
  expect(plain.filter((r) => r.held === '1st Edition' || r.stored === '1st Edition')).toEqual([]);
  expect(plain.filter((r) => r.held === 'Unlimited').length).toBeGreaterThan(2);
});
