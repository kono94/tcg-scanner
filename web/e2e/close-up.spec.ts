import { expect, test } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

// A saved Yu-Gi-Oh! card with an open printing: a close-up photo settles it, a photo of another card does not.
const root = join(import.meta.dirname, '../..'), day = '2026-12-25', file = '1798233036493_17d9983f_p28.jpg';
const labelFile = join(root, `datasets/review/phone-printings/${day}.json`), image = join(root, `datasets/sources/phone/captures/${day}/${file}`);
const FAMILY = 'Macro Cosmos';

test('a close-up settles the printing of a saved card', async ({ page }) => {
  test.skip(!existsSync(labelFile) || !existsSync(image), 'labelled captures are not checked out');
  const cards = (JSON.parse(readFileSync(labelFile, 'utf8')).cards as { capture: string; quad: number[][]; set_code: string | null }[]).filter((c) => c.capture === file);
  const right = cards.find((c) => c.set_code === 'EOJ-DE057')!, wrong = cards.find((c) => c.set_code && c.set_code !== 'EOJ-DE057')!;
  await page.route('**/test-captures/*', (r) => r.fulfill({ body: readFileSync(image), contentType: 'image/jpeg' }));
  await page.addInitScript(() => localStorage.setItem('tcg-test-run', '1'));
  await page.goto('/');
  // The artwork with every printing still possible, as a page scan saves it when the code is unreadable.
  await page.evaluate(async (name) => {
    const all = (await (await fetch('/bundle/catalog.json')).json()).cards as { id: string; name: string; family: string; kind?: string; cardId: string }[];
    const art = all.find((c) => c.name === name && c.kind === 'artwork')!;
    const versions = all.filter((c) => c.family === art.family && c.kind !== 'artwork').map((c) => c.id);
    localStorage.setItem('tcg-scanner-sessions-v2', JSON.stringify({ activeId: null, sessions: [{ id: 's-e2e', name: 'Close-up', startedAt: '2026-12-25T10:00:00Z', nextCapture: 2, named: true }] }));
    localStorage.setItem('tcg-scanner-collection-v1', JSON.stringify([{ key: 'p1', sessionId: 's-e2e', pageNumber: 1, revision: 1, savedAt: '2026-12-25T10:00:00Z', partial: false, single: false, cards: [
      { number: 1, identity: art.id, name, cardId: art.cardId, state: 'confirmed', languageAssumed: false, checkedByUser: false, checkVariant: true, versions, preferredId: art.id, value: null, thumb: null, hasCrop: false }] }]));
  }, FAMILY);
  await page.reload();
  await page.locator('.hbtn', { hasText: 'Collection' }).click({ timeout: 60000 });
  await page.getByRole('button', { name: 'All cards' }).click();
  await page.locator('.crow2').click();
  await expect(page.locator('.savedcard .potential')).toBeVisible();
  if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/closeup-before.png` });

  /** A photo of one card: that part of the capture, enlarged. */
  const photograph = async (quad: number[][]) => {
    await page.evaluate(async (q) => {
      const full = await createImageBitmap(await (await fetch('/test-captures/x.jpg')).blob());
      const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]), m = 30, x = Math.max(0, Math.min(...xs) - m), y = Math.max(0, Math.min(...ys) - m);
      const w = Math.max(...xs) + m - x, h = Math.max(...ys) + m - y, c = new OffscreenCanvas(w * 2, h * 2);
      c.getContext('2d')!.drawImage(full, x, y, w, h, 0, 0, w * 2, h * 2);
      const data = new DataTransfer();
      data.items.add(new File([await c.convertToBlob({ type: 'image/jpeg', quality: 0.95 })], 'photo.jpg', { type: 'image/jpeg' }));
      const input = document.querySelector<HTMLInputElement>('input[aria-label="Close-up photo"]')!;
      input.files = data.files;
      input.dispatchEvent(new Event('change'));
    }, quad);
  };
  await photograph(wrong.quad);
  await expect(page.getByText('not readable or belongs to another card')).toBeVisible({ timeout: 60000 });
  await expect(page.getByText(/Read on the card/)).toHaveCount(0);
  await photograph(right.quad);
  await expect(page.getByText(/Read on the card: EOJ-DE057 · German/)).toBeVisible({ timeout: 60000 });
  await expect(page.locator('.savedcard .vid')).toHaveText('EOJ-EN057');
  if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/closeup-after.png` });
  // The same card, not a copy.
  expect(await page.evaluate(() => JSON.parse(localStorage.getItem('tcg-scanner-collection-v1')!)[0].cards.length)).toBe(1);
});
