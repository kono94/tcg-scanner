// The review after a scan, with a known reading: one card with its questions and the zoom, then three cards in one photo.
import { expect, test, type Page } from '@playwright/test';

const SUPER = 'yugioh:en:EEN-EN024:SR', ULTIMATE = 'yugioh:en:EEN-EN024:UtR', DAY = '2099-01-01';
const quote = (amount: number, first: number) => ({ amount, basis: 'cardmarket:avg30', finish: 'Unlimited', finishes: { '1st Edition': { amount: first } } });
const shots = process.env.SHOTS_DIR;

/** `editions`: what the reader says about the edition of each card, after `readMs`; the detector finds that many cards. */
async function scan(page: Page, editions: (string | null)[], readMs = 0) {
  await page.addInitScript(() => {
    localStorage.setItem('tcg-test-run', '1');
    localStorage.setItem('tcg-scanner-settings-v1', JSON.stringify({ mode: 'manual', games: ['yugioh'], rev: 4 }));
  });
  await page.route('**/prices/latest.json', (r) => r.fulfill({ json: { schema_version: 2, snapshot_date: DAY, markets: { EUR: {
    currency: 'EUR', source: 'Cardmarket (30-day average)', as_of: { cardmarket: DAY }, quotes: { [SUPER]: quote(3.83, 4.19), [ULTIMATE]: quote(35, 94) },
  } } } }));
  await page.goto('/?mock=4QxpRG4E6d0-312-324.webm');
  const button = page.getByRole('button', { name: 'Scan now' });
  await expect(button).toBeEnabled({ timeout: 60000 });
  await page.evaluate(({ editions, readMs }) => {
    const r = (window as any).tcgDebug.recognizer, detect = r.detect.bind(r), recognize = r.recognize.bind(r);
    let n = 0;
    r.detect = async (...args: unknown[]) => {
      const found = await detect(...args), w = found.width / (editions.length + 1), h = Math.min(w * 1.4, found.height * 0.9);
      n = 0;
      const quads = editions.map((_, i) => { const x = w * (i + 0.5), y = found.height * 0.05, c = w * 0.9; return [[x, y], [x + c, y], [x + c, y + h], [x, y + h]]; });
      return { ...found, quads, boxes: quads.map(([[x, y]]) => ({ cx: x + w * 0.45, cy: y + h / 2, w: w * 0.9, h, angle: 0, score: 0.9 })) };
    };
    r.recognize = async (...args: unknown[]) => ({ ...await recognize(...args), quality: { shortSide: 600, glare: 0 }, hits: [{ identity: 'yugioh:en:78004197', row: 0, score: 0.9 }] });
    r.readPrinting = async () => { await new Promise((done) => setTimeout(done, readMs)); return { code: 'EEN-DE024', language: 'de', edition: editions[n++], line: 0.72 }; };
  }, { editions, readMs });
  await button.click();
}
const fact = (page: Page, name: string) => page.locator(`.viewer .f-${name}`);

test('one card: questions one at a time, zoom, save', async ({ page }, info) => {
  await scan(page, [null]);
  const card = page.getByRole('dialog', { name: 'Card 1', exact: true });
  await expect(card.getByRole('status')).toHaveText('2 questions for you', { timeout: 60000 });
  await expect(card.locator('.cprice')).toHaveText('€3.83 to €94');
  await expect(fact(page, 'code')).toContainText('EEN-DE024');
  await expect(fact(page, 'language')).toContainText('German');
  await expect(fact(page, 'edition')).toContainText('comes next');
  if (shots) await page.screenshot({ path: `${shots}/r1-question.png` });

  // A cheap version ends the questions; the edition is assumed and can still be changed.
  await card.getByRole('button', { name: /^Super Rare/ }).click();
  await expect(card.getByRole('status')).toHaveText('All set');
  await expect(fact(page, 'edition')).toContainText('only €0.36 apart');
  await expect(card.locator('.cprice')).toHaveText('€3.83');

  // The expensive one needs the edition too.
  await fact(page, 'rarity').click();
  await card.getByRole('button', { name: /^Ultimate Rare/ }).click();
  await expect(card.getByRole('heading', { name: 'Does it say “1. Auflage”?' })).toBeVisible();
  await expect(card.getByRole('status')).toHaveText('1 question for you');
  await card.getByRole('button', { name: 'Not sure, keep it open' }).click();
  await expect(card.getByRole('status')).toHaveText('Kept open');
  await expect(card.locator('.cprice')).toHaveText('€35 to €94');
  await fact(page, 'edition').click();
  await card.getByRole('button', { name: /^Yes, 1st Edition/ }).click();
  await expect(card.locator('.cprice')).toHaveText('€94');

  // The zoom starts with the whole card; browser Back closes only the zoom.
  await card.getByRole('button', { name: 'Enlarge your scan', exact: true }).click();
  const zoom = page.locator('.zoom');
  await expect(zoom.locator('.zlevel')).toHaveText('1.0×');
  await zoom.getByRole('button', { name: /^Set code EEN-DE024/ }).click();
  await expect(zoom.locator('.zlevel')).not.toHaveText('1.0×');
  await zoom.getByRole('button', { name: 'Whole card' }).click();
  await expect(zoom.locator('.zlevel')).toHaveText('1.0×');
  await zoom.getByRole('slider').fill('3');
  await expect(zoom.locator('.zlevel')).not.toHaveText('1.0×');
  await page.goBack();
  await expect(zoom).toHaveCount(0);
  await expect(card).toBeVisible();

  // Everything that can be tapped is big enough for a thumb, also on a short screen.
  for (const height of [844, 664]) {
    await page.setViewportSize({ width: 390, height });
    const small = await card.locator('button').evaluateAll((all) => all.map((b) => b.getBoundingClientRect()).filter((r) => r.height && (r.height < 43.5 || r.width < 43.5)).length);
    expect(small).toBe(0);
    await page.screenshot({ path: info.outputPath(`card-${height}.png`) });
  }
  await expect(card.locator('.shot.cat')).toBeHidden();

  await card.getByRole('button', { name: 'Save and scan next' }).click();
  await expect(page.getByText('Added as card 1')).toBeVisible();
  await expect(page.locator('.chip')).toContainText('1 card');
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('tcg-scanner-collection-v1')!)[0]);
  expect([saved.single, saved.cards[0].preferredId, saved.cards[0].checkedByUser]).toEqual([true, 'yugioh:en:EEN-EN024:UtR', true]);
  await page.locator('.homebtn').click();
  await page.locator('.hbtn', { hasText: 'Collection' }).click();
  await expect(page.locator('.crow2')).toHaveCount(1);
  await expect(page.locator('.prow')).toHaveCount(0);
  if (shots) await page.screenshot({ path: `${shots}/r2-collection.png` });
  await page.locator('.crow2').click();
  await expect(page.locator('.savedcard')).toContainText('Card 1');
  if (shots) await page.screenshot({ path: `${shots}/r3-saved.png` });
  await page.getByRole('button', { name: 'Enlarge your scan' }).click();
  await expect(page.locator('.zoom .zlevel')).toHaveText('1.0×');
  await page.getByRole('button', { name: 'Close zoom' }).click();
  await expect(page.locator('.savedcard')).toBeVisible();
});

test('several cards: the page shows who needs the user, and leads through them', async ({ page }) => {
  await scan(page, [null, '1st Edition', null]);
  const review = page.locator('.review'), viewer = page.locator('.viewer');
  await expect(review.getByRole('status')).toHaveText('3 cards need you', { timeout: 60000 });
  await expect(review.locator('.tile')).toHaveCount(3);
  await review.getByRole('button', { name: 'Check 3 cards' }).click();
  await expect(viewer.locator('.jumps button')).toHaveCount(3);
  await viewer.getByRole('button', { name: /^Super Rare/ }).click();
  // After the answer the card stays until the user goes on.
  await expect(viewer).toHaveAttribute('aria-label', 'Card 1 of 3');
  await expect(viewer.locator('.jumps button').first()).toHaveAccessibleName('Card 1, Ready');
  await viewer.getByRole('button', { name: 'Next: card 2' }).click();
  await viewer.getByRole('button', { name: /^Ultimate Rare/ }).click();
  await expect(viewer.getByRole('status')).toHaveText('All set');
  await viewer.getByRole('button', { name: 'Next: card 3' }).click();
  await viewer.getByRole('button', { name: 'Not sure, keep it open' }).click();
  await viewer.getByRole('button', { name: 'Not sure, keep it open' }).click();
  await viewer.getByRole('button', { name: 'Back to the page', exact: true }).click();
  await expect(review.getByRole('status')).toHaveText('1 card stays open');
  await expect(review.locator('.ptotal')).toContainText('€98 + 1 open');
  await review.getByRole('button', { name: 'Scan next page' }).click();
  await expect(page.getByText('Page 1 saved · 3 cards')).toBeVisible();

  // The page becomes three single cards; values and pictures stay.
  await page.locator('.homebtn').click();
  await page.locator('.hbtn', { hasText: 'Collection' }).click();
  await page.locator('.prow').click();
  const rows = async () => (await page.locator('.crow2').allInnerTexts()).map((t) => t.replace(/card \d+/, '')).sort();
  await expect(page.locator('.crow2')).toHaveCount(3);
  const before = await rows();
  if (shots) await page.screenshot({ path: `${shots}/s1-page.png` });
  await page.getByRole('button', { name: 'Split into single cards' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Split' }).click();
  await expect(page.locator('.crow2')).toHaveCount(3);
  await expect(page.locator('.prow')).toHaveCount(0);
  expect(await rows()).toEqual(before);
  if (shots) await page.screenshot({ path: `${shots}/s2-split.png` });
  await page.locator('.crow2').last().click();
  await expect(page.locator('.savedcard').getByRole('button', { name: 'Enlarge your scan' })).toBeVisible();
});

test('a scan can be dropped without saving it', async ({ page }) => {
  await scan(page, [null]);
  await page.getByRole('button', { name: 'Drop this scan' }).click({ timeout: 60000 });
  await expect(page.getByText('Scan dropped, nothing saved')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Scan now' })).toBeEnabled();
  expect(await page.evaluate(() => JSON.parse(localStorage.getItem('tcg-scanner-collection-v1') ?? '[]').length)).toBe(0);
});

test('the progress panel stays up while the card is read', async ({ page }) => {
  await scan(page, [null], 2500);
  const panel = page.locator('.loupe.show');
  await expect(panel).toContainText('Reading the card…', { timeout: 60000 });
  await expect(panel.locator('.s4')).toHaveText(['Rectify', 'Embed', 'Search', 'Verify', 'Read']);
  await expect(panel.locator('.s4.done')).toHaveCount(4);
  await expect(panel.locator('.s4.on')).toHaveText('Read');
  await page.waitForTimeout(600);
  if (shots) await page.screenshot({ path: `${shots}/r0-reading.png` });
  await expect(page.getByRole('dialog', { name: 'Card 1', exact: true })).toBeVisible();
  await expect(panel).toHaveCount(0);
});

test('a shared scan carries the technical notes of the scans before it', async ({ page }) => {
  const sent: any[] = [];
  await page.route('**/api/capture?*', (r) => { sent.push(JSON.parse(new URL(r.request().url()).searchParams.get('meta')!)); return r.fulfill({ status: 204 }); });
  await scan(page, [null]);
  await expect.poll(() => sent.length, { timeout: 60000 }).toBe(1);
  const whats = (i: number) => sent[i].notes_since_last_upload.map((n: any) => n.what);
  expect(whats(0)).toContain('boot');
  await expect(page.getByRole('dialog', { name: 'Card 1', exact: true })).toBeVisible({ timeout: 60000 });
  await page.getByRole('button', { name: 'Drop this scan' }).click();
  await page.getByRole('button', { name: 'Scan now' }).click();
  await expect.poll(() => sent.length, { timeout: 60000 }).toBe(2);
  expect(whats(1)).not.toContain('boot');
  expect(sent[1].device.phone_compute).toBe('single');
});
