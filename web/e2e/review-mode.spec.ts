// "Start with the open cards": the first card that needs the user opens after the page settles.
import { expect, test } from '@playwright/test';

test('review mode starts with the cards that need the user and records choices', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('tcg-test-run', '1'));
  await page.addInitScript(() => localStorage.setItem('tcg-scanner-settings-v1', JSON.stringify({ mode: 'manual', reviewMode: 'review' })));
  await page.goto('/?mock=' + (process.env.MOCK ?? '4QxpRG4E6d0-312-324.webm'));
  await expect(page.locator('.title')).not.toHaveText('Loading models', { timeout: 120000 });
  await page.waitForTimeout(1500);
  await page.getByRole('button', { name: 'Scan now' }).click();
  await expect(page.locator('.viewer')).toBeVisible({ timeout: 60000 });
  const total = await page.locator('.jumps button').count();
  for (let i = 0; i < 4 && (await page.locator('.cand').count()); i++) {
    await page.locator('.cand').first().click();
    await page.getByRole('button', { name: 'This is it' }).click();
    const open = page.getByRole('button', { name: 'Not sure, keep it open' });
    while (await open.count()) await open.click();
    const next = page.getByRole('button', { name: /^Next: card/ });
    if (!(await next.count())) break;
    await next.click();
  }
  const checked = await page.evaluate(() => (window as any).tcgDebug.page().instances.filter((c: any) => c.userChoice).length);
  console.log('cards to check', total, '| checked by user', checked);
  expect(checked).toBeGreaterThanOrEqual(1);
});
