// The captured photo full screen and back: the outlines stay on the cards. The camera light: offered only where the camera has one.
import { expect, test, type Page } from '@playwright/test';

/** Largest distance (px) between an outline and where the capture shows that card in the current panel. */
const offset = (page: Page, zoom: number) => page.evaluate((zoom) => {
  const { captureSize, instances } = (window as any).tcgDebug.page(), cam = document.querySelector('.cam')!, w = cam.clientWidth, h = cam.clientHeight;
  const scale = Math.min(w / captureSize.width, h / captureSize.height) * zoom;
  const paths = [...cam.querySelectorAll<SVGGraphicsElement>('svg path.br')].map((p) => p.getBBox());
  return Math.max(...instances.map((c: any, i: number) => {
    const xs = c.quad.map((p: number[]) => (w - captureSize.width * scale) / 2 + p[0] * scale), ys = c.quad.map((p: number[]) => (h - captureSize.height * scale) / 2 + p[1] * scale), b = paths[i];
    return Math.max(Math.abs(Math.min(...xs) - b.x), Math.abs(Math.min(...ys) - b.y), Math.abs(Math.max(...xs) - b.x - b.width), Math.abs(Math.max(...ys) - b.y - b.height));
  }));
}, zoom);

for (const [shape, size] of Object.entries({ portrait: { width: 390, height: 844 }, landscape: { width: 844, height: 390 } })) {
  test(`outlines stay on the cards full screen and back (${shape} screen)`, async ({ page }) => {
    await page.setViewportSize(size);
    await page.addInitScript(() => {
      localStorage.setItem('tcg-test-run', '1');
      localStorage.setItem('tcg-scanner-settings-v1', JSON.stringify({ mode: 'manual', rev: 4 }));
    });
    await page.goto('/?mock=4QxpRG4E6d0-312-324.webm');
    await expect(page.getByRole('button', { name: 'Scan now' })).toBeEnabled({ timeout: 60000 });
    await page.getByRole('button', { name: 'Scan now' }).click();
    await page.getByRole('button', { name: 'Close, back to the photo' }).click({ timeout: 60000 });
    const zoom = 1 / 0.9;
    expect(await offset(page, zoom)).toBeLessThan(1);
    for (let i = 0; i < 2; i++) {
      await page.getByRole('button', { name: 'Show captured image full screen' }).click();
      await expect(page.locator('.cam')).toHaveClass(/expanded/);
      await page.waitForTimeout(150);
      expect(await offset(page, 1)).toBeLessThan(1);
      if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/full-${shape}.png` });
      await page.getByRole('button', { name: 'Shrink captured image' }).click();
      await page.waitForTimeout(150);
      expect(await offset(page, zoom)).toBeLessThan(1);
    }
    // Browser Back out of the full screen leaves nothing over Home.
    await page.getByRole('button', { name: 'Show captured image full screen' }).click();
    await page.goBack();
    await expect(page.locator('.start.home')).toBeVisible();
    await expect(page.locator('.cam')).not.toHaveClass(/expanded/);
  });
}

for (const hasLight of [true, false]) {
  test(`camera light: ${hasLight ? 'on, off while not scanning, on again' : 'not offered without one'}`, async ({ page }) => {
    await page.addInitScript((hasLight) => {
      localStorage.setItem('tcg-test-run', '1');
      localStorage.setItem('tcg-scanner-settings-v1', JSON.stringify({ mode: 'manual', rev: 4 }));
      const w = window as any;
      w.light = [];
      Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => {
        const c = document.createElement('canvas'); c.width = 720; c.height = 1280;
        const g = c.getContext('2d')!; let n = 0;
        setInterval(() => { g.fillStyle = ++n % 2 ? '#333' : '#343434'; g.fillRect(0, 0, 720, 1280); }, 100);
        const stream = c.captureStream(10), track = stream.getVideoTracks()[0];
        track.getCapabilities = () => (hasLight ? { torch: true } : {}) as MediaTrackCapabilities;
        track.applyConstraints = async (k) => { w.light.push((k as any).advanced[0].torch); };
        return stream;
      } });
    }, hasLight);
    await page.goto('/');
    await page.getByRole('button', { name: 'New binder…', exact: true }).click({ timeout: 60000 });
    await page.getByRole('button', { name: 'Start', exact: true }).click();
    const scan = page.getByRole('button', { name: 'Scan now' }), light = page.getByRole('button', { name: 'Light', exact: true });
    await expect(scan).toBeEnabled({ timeout: 60000 });
    if (!hasLight) { await expect(light).toHaveCount(0); return; }
    const calls = () => page.evaluate(() => (window as any).light);
    await expect(light).toHaveAttribute('aria-pressed', 'false');
    await light.click();
    await expect(light).toHaveAttribute('aria-pressed', 'true');
    expect(await calls()).toEqual([true]);
    const hint = page.getByText('Tilt the card so the light does not reflect');
    await expect(hint).toBeVisible();
    await page.waitForTimeout(300);
    if (process.env.SHOTS_DIR) await page.screenshot({ path: `${process.env.SHOTS_DIR}/light.png` });
    await expect(page.locator('.toast.show')).toHaveCount(0);
    await scan.click();
    await expect(page.getByRole('heading', { name: 'No cards found' })).toBeVisible({ timeout: 60000 });
    await expect(light).toHaveCount(0);
    expect(await calls()).toEqual([true, false]);
    await page.getByRole('button', { name: 'Scan again' }).first().click();
    await expect(light).toHaveAttribute('aria-pressed', 'true');
    expect(await calls()).toEqual([true, false, true]);
    await light.click();
    await expect(light).toHaveAttribute('aria-pressed', 'false');
    // Leaving the scanner releases the camera; the light starts off next time.
    await light.click();
    await page.locator('.homebtn').click();
    await page.getByRole('button', { name: /^Continue/ }).first().click();
    await expect(light).toHaveAttribute('aria-pressed', 'false', { timeout: 20000 });
  });
}
