// Model files across app updates, and the ways an iPhone can compute (desktop Chrome posing as one; not a phone test).
import { expect, test, type Page } from '@playwright/test';

test.skip(!process.env.E2E_ALL, 'loads the full models several times');

const KEY = 'tcg-scanner-settings-v1';
const ready = (page: Page) => page.evaluate(async () => { await (window as any).tcgDebug.ready(); return (window as any).tcgDebug.runtime(); });
const open = async (page: Page) => {
  await page.goto('/');
  await page.waitForFunction(() => (window as any).tcgDebug);
  return ready(page);
};
const stores = (page: Page) => page.evaluate(async () => Object.fromEntries(await Promise.all((await caches.keys()).map(async (n) =>
  [n, (await (await caches.open(n)).keys()).map((r) => new URL(r.url).pathname.split('/').pop()!).sort()]))));

test('an update downloads only the changed file and removes the old store', async ({ page }) => {
  const models: string[] = [];
  page.on('request', (r) => { const m = /\/bundle\/([^?]+\.(?:onnx|f16))\?/.exec(r.url()); if (m) models.push(m[1]); });
  await open(page);
  expect(models.length).toBeGreaterThanOrEqual(3);
  await expect.poll(async () => Object.keys(await stores(page))).toEqual(['tcg-models']);
  const kept = (await stores(page))['tcg-models'];

  models.length = 0;
  await open(page);
  expect(models).toEqual([]);

  // The store of an earlier app version: the same files under that bundle's version, but another gallery.
  await page.goto('/bundle/manifest.json'); // the app is not running meanwhile
  await page.evaluate(async () => {
    const now = await caches.open('tcg-models'), old = await caches.open('tcg-bundle-0123456789abcdef');
    for (const request of await now.keys()) {
      const url = request.url.replace(/\?v=.*/, '?v=0123456789abcdef');
      await old.put(url, url.includes('gallery') ? new Response('an older gallery') : (await now.match(request))!);
    }
    await caches.delete('tcg-models');
  });
  await open(page);
  expect(models).toEqual(['gallery.f16']);
  await expect.poll(() => stores(page)).toEqual({ 'tcg-models': kept });
});

test('a computer runs detector and encoder on WebGPU', async ({ page }) => {
  await page.goto('/');
  test.skip(!(await page.evaluate(async () => (await (navigator as any).gpu?.requestAdapter())?.features.has('shader-f16'))), 'no GPU for fp16 here');
  expect((await open(page)).provider).toBe('webgpu');
  expect(await page.evaluate(() => (window as any).tcgDebug.recognizer.detectorOn)).toBe('webgpu');
});

test.describe('as an iPhone', () => {
  test.use({ userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1' });

  for (const [way, detector] of [['single', 'wasm'], ['detector', 'webgpu']] as const) {
    test(`computes with "${way}"`, async ({ page }) => {
      await page.addInitScript(([key, w]) => localStorage.setItem(key, JSON.stringify({ rev: 4, phoneCompute: w })), [KEY, way] as const);
      expect((await open(page)).provider).toBe('wasm');
      expect(await page.evaluate(() => (window as any).tcgDebug.recognizer.detectorOn)).toBe(detector);
      expect(await page.evaluate(() => localStorage.getItem('tcg-compute-in-use'))).toBe(way === 'single' ? null : way);
      expect((await open(page)).provider).toBe('wasm'); // a reload is not a crash
      expect(await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!).phoneCompute, KEY)).toBe(way);
    });
  }

  test('goes back to one thread after the page died in use', async ({ page }) => {
    await page.goto('/');
    await page.evaluate((key) => { localStorage.setItem(key, JSON.stringify({ rev: 4, phoneCompute: 'detector' })); localStorage.setItem('tcg-compute-in-use', 'detector'); }, KEY);
    expect((await open(page)).provider).toBe('wasm');
    expect(await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!).phoneCompute, KEY)).toBe('single');
  });
});
