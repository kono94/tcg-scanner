// Prices from the weekly price job: current value, 7-day trend and the price chart of a saved card; the
// value history of the collection, a binder and a page.
import { expect, test } from '@playwright/test';

const ID = 'pokemon:en:swsh3-136';
const SHARD = 496; // shard_of(ID, 512)
const thumb = 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=';
const seeded = {
  sessions: { activeId: null, sessions: [{ id: 's-e2e', name: 'Price Binder', startedAt: '2026-10-19T10:00:00Z', nextCapture: 2, named: true }] },
  pages: [{ key: 'page-e2e-1', sessionId: 's-e2e', pageNumber: 1, revision: 1, savedAt: '2026-10-19T10:00:00Z', partial: false, single: false, cards: [
    { number: 1, identity: ID, name: 'Furret', cardId: 'swsh3-136', state: 'confirmed', languageAssumed: false, checkedByUser: true, versions: [ID], preferredId: ID,
      value: { currency: 'EUR', preferred: 1, low: 1, high: 1, cue: false }, thumb, hasCrop: false },
  ] }],
};
const DAYS = Array.from({ length: 60 }, (_, i) => new Date(Date.UTC(2099, 0, 1 + i)).toISOString().slice(0, 10));
const AMOUNTS = DAYS.map((_, i) => 400 + Math.round(120 * Math.sin(i / 9)) + i * 3);
const last = AMOUNTS[AMOUNTS.length - 1] / 100;

for (const colorScheme of ['dark', 'light'] as const) {
  test(`saved card shows the served price and its history (${colorScheme})`, async ({ page }) => {
    await page.emulateMedia({ colorScheme });
    await page.addInitScript((data) => {
      localStorage.setItem('tcg-test-run', '1');
      localStorage.setItem('tcg-scanner-sessions-v2', JSON.stringify(data.sessions));
      localStorage.setItem('tcg-scanner-collection-v1', JSON.stringify(data.pages));
    }, seeded);
    await page.route('**/prices/latest.json', (r) => r.fulfill({ json: {
      schema_version: 2, snapshot_date: DAYS[59], fx: { USD_EUR: 0.9, date: DAYS[59], source: 'test' }, history: { shards: 512, since: DAYS[0] },
      markets: { EUR: { currency: 'EUR', source: 'Cardmarket (30-day average)', as_of: { cardmarket: DAYS[59] }, quotes: { [ID]: { amount: last, basis: 'cardmarket:avg30', avg7: last * 1.1 } } } },
    } }));
    await page.route(`**/prices/history/${SHARD}.json`, (r) => r.fulfill({ json: { dates: { 'cardmarket-pokemon': DAYS }, cards: { [ID]: { 'cardmarket-pokemon': AMOUNTS } } } }));
    await page.goto('/');
    await page.locator('.hbtn', { hasText: 'Collection' }).click({ timeout: 60000 });
    await expect(page.getByText(`Cardmarket (30-day average), ${DAYS[59]}`)).toBeVisible();
    await page.getByRole('button', { name: 'All cards' }).click();
    await page.locator('.crow2').click();

    await expect(page.locator('.savedcard .big')).toHaveText(`€${last.toFixed(2)}`);
    await expect(page.getByText(`7-day average €${(last * 1.1).toFixed(2)} · ▲ 10%`)).toBeVisible();
    const plot = page.getByRole('slider', { name: /Cardmarket price since 1 Jan 2099/ });
    await expect(plot).toBeVisible();
    await plot.scrollIntoViewIfNeeded();
    if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/price-${colorScheme}.png` });

    // The value under the pointer, then by keyboard.
    const box = (await plot.boundingBox())!;
    await page.mouse.move(box.x + 1, box.y + box.height / 2);
    await expect(page.locator('.phist figcaption .on')).toHaveText(`€${(AMOUNTS[0] / 100).toFixed(2)} · 1 Jan 2099`);
    if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/price-${colorScheme}-hover.png` });
    await plot.focus();
    await page.keyboard.press('ArrowRight');
    await expect(plot).toHaveAttribute('aria-valuetext', `€${(AMOUNTS[1] / 100).toFixed(2)}, 2 Jan 2099`);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  });
}

const OTHER = 'onepiece:en:OP01-120_p1';
const OTHER_SHARD = 428; // shard_of(OTHER, 512)

for (const colorScheme of ['dark', 'light'] as const) {
  test(`totals open the value history of their cards (${colorScheme})`, async ({ page }) => {
    await page.emulateMedia({ colorScheme });
    const card = (number: number, id: string, name: string) => ({ ...seeded.pages[0].cards[0], number, identity: id, name, cardId: id.split(':')[2], versions: [id], preferredId: id });
    const saved = (key: string, sessionId: string, pageNumber: number, cards: object[]) => ({ ...seeded.pages[0], key, sessionId, pageNumber, cards });
    await page.addInitScript((data) => {
      localStorage.setItem('tcg-test-run', '1');
      localStorage.setItem('tcg-scanner-sessions-v2', JSON.stringify(data.sessions));
      localStorage.setItem('tcg-scanner-collection-v1', JSON.stringify(data.pages));
    }, {
      sessions: { activeId: null, sessions: [seeded.sessions.sessions[0], { ...seeded.sessions.sessions[0], id: 's-two', name: 'Second Binder', startedAt: '2026-10-18T10:00:00Z' }] },
      // Two copies of Furret and one Shanks; the other binder has one Furret.
      pages: [saved('page-a', 's-e2e', 1, [card(1, ID, 'Furret'), card(2, ID, 'Furret'), card(3, OTHER, 'Shanks')]), saved('page-b', 's-two', 1, [card(1, ID, 'Furret')])],
    });
    await page.route('**/prices/latest.json', (r) => r.fulfill({ json: {
      schema_version: 2, snapshot_date: DAYS[59], fx: { USD_EUR: 0.9, date: DAYS[59], source: 'test' }, history: { shards: 512, since: DAYS[0] },
      markets: { EUR: { currency: 'EUR', source: 'Cardmarket (30-day average)', as_of: { cardmarket: DAYS[59] },
        quotes: { [ID]: { amount: last, basis: 'cardmarket:avg30' }, [OTHER]: { amount: 10, basis: 'cardmarket:avg30' } } } },
    } }));
    let failing = true;
    await page.route(`**/prices/history/${SHARD}.json`, (r) => r.fulfill({ json: { dates: { 'cardmarket-pokemon': DAYS }, cards: { [ID]: { 'cardmarket-pokemon': AMOUNTS } } } }));
    await page.route(`**/prices/history/${OTHER_SHARD}.json`, (r) => failing ? r.abort() : r.fulfill({ json: { dates: { 'cardmarket-onepiece': DAYS },
      cards: { [OTHER]: { 'cardmarket-onepiece': DAYS.map((_, i) => (i < 30 ? null : i < 45 ? 750 : 1000)) } } } }));
    await page.goto('/');
    await page.locator('.hbtn', { hasText: 'Collection' }).click({ timeout: 60000 });
    const money = (v: number) => `€${v.toFixed(v < 10 ? 2 : 0)}`;
    const total = (name: string, v: number) => page.getByRole('button', { name: `Value of ${name}: ${money(v)}. Price history` });
    const first = AMOUNTS[0] / 100;

    // The whole collection; a failed download is reported and tapping again retries.
    const all = total('the collection', 3 * last + 10);
    await all.click();
    await expect(page.getByText('The price history could not be loaded.')).toBeVisible();
    failing = false;
    await all.click();
    await expect(all).toHaveAttribute('aria-expanded', 'false');
    await all.click();
    const plot = page.getByRole('slider', { name: /Cardmarket value since 1 Jan 2099/ });
    await expect(plot).toHaveCount(1);
    // It ends at the total shown, and starts with the first known price of a card that is priced later.
    await expect(plot).toHaveAttribute('aria-valuetext', `${money(3 * last + 10)}, 1 Mar 2099`);
    await plot.focus();
    await page.keyboard.press('Home');
    await expect(plot).toHaveAttribute('aria-valuetext', `${money(3 * first + 7.5)}, 1 Jan 2099`);
    await expect(page.getByText('The 4 cards counted in this value, at past prices. 1 has no price that far back')).toBeVisible();

    // One binder, below its own heading, next to the open collection chart.
    const binder = total('Price Binder', 2 * last + 10);
    // The area to tap is larger than the text.
    const box = (await binder.boundingBox())!;
    await page.mouse.click(box.x + 4, box.y - 10);
    await expect(plot).toHaveCount(2);
    await expect(plot.nth(1)).toHaveAttribute('aria-valuetext', `${money(2 * last + 10)}, 1 Mar 2099`);
    if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/value-${colorScheme}.png` });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await total('Second Binder', last).click();
    await expect(plot).toHaveCount(3);
    await expect(plot.nth(2)).toHaveAttribute('aria-valuetext', `${money(last)}, 1 Mar 2099`);

    // A page; the charts in the list stay open for the way back.
    await page.locator('.prow').first().click();
    await expect(plot).toHaveCount(0);
    await total('page 1', 2 * last + 10).click();
    await expect(plot).toHaveCount(1);
    if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/value-page-${colorScheme}.png` });
    await page.locator('.back').click();
    await expect(plot).toHaveCount(3);
    await binder.click();
    await expect(plot).toHaveCount(2);
  });
}
