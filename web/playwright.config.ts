import { defineConfig } from '@playwright/test';

// E2E_PORT: separate dev servers for parallel checkouts (worktrees); the server is reused per port.
const port = Number(process.env.E2E_PORT ?? 5179);

export default defineConfig({
  testDir: 'e2e',
  // Default run: the two end-to-end flows (single page: scan, check, next page, collection; batch:
  // scan pages, reload, review at the end), plus the questions and zoom of the card review, the full-screen photo and the camera light, collection export/import, screen navigation, prices, the close-up of a card, the 1st Edition stamp and the reverse holo's logo or foil, and the number of reprints. Others run by name.
  testMatch: process.env.E2E_ALL ? '**/*.spec.ts' : ['**/check-flow.spec.ts', '**/card-review.spec.ts', '**/fullscreen-light.spec.ts', '**/batch-flow.spec.ts', '**/lifecycle.spec.ts', '**/batch-safety.spec.ts', '**/collection-transfer.spec.ts', '**/navigation.spec.ts', '**/price-history.spec.ts', '**/close-up.spec.ts', '**/stamp.spec.ts', '**/finish.spec.ts', '**/number.spec.ts'],
  timeout: 90000,
  // Each worker loads the whole model bundle and runs WASM inference; more in parallel overload a laptop.
  workers: 2,
  use: { baseURL: `https://localhost:${port}`, ignoreHTTPSErrors: true, viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, channel: 'chrome' },
  webServer: { command: `npx vite --port ${port} --strictPort`, url: `https://localhost:${port}`, ignoreHTTPSErrors: true, reuseExistingServer: true, timeout: 60000 },
});
