import { expect, test } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

// The labelled phone captures through the app's own path: match, stored zone, reader, decision.
// PRINTING_SHARD=i/n runs part of them. No reading may be wrong; how many stay open is reported.
const root = join(import.meta.dirname, '../..'), day = '2026-12-25';
const labelFile = join(root, `datasets/review/phone-printings/${day}.json`), captures = join(root, `datasets/sources/phone/captures/${day}`);
interface Label { capture: string; face: string; quad: number[][]; set_code: string | null; language?: string; edition?: string | null }
interface Row { capture: string; code: string | null; edition: string | null; preferred: string | null; ms: number }

test('labelled Yu-Gi-Oh! captures are read without a wrong printing or edition', async ({ page }) => {
  test.skip(!existsSync(labelFile) || !existsSync(captures), 'labelled captures are not checked out');
  test.setTimeout(600000);
  const [part, of] = (process.env.PRINTING_SHARD ?? '0/1').split('/').map(Number);
  const labels = (JSON.parse(readFileSync(labelFile, 'utf8')).cards as Label[]).filter((l) => l.face === 'front');
  const files = [...new Set(labels.map((l) => l.capture))].filter((_, i) => i % of === part);
  await page.route('**/test-captures/*', (r) => r.fulfill({ body: readFileSync(join(captures, r.request().url().split('/').pop()!)), contentType: 'image/jpeg' }));
  await page.goto('/?wasm');
  await page.waitForFunction(() => 'tcgDebug' in window);
  const rows: (Row & { label: Label })[] = [];
  for (const [n, file] of files.entries()) {
    const own = labels.filter((l) => l.capture === file);
    const got = await page.evaluate(async ({ file, quads, id }) => {
      const w = window as unknown as { tcgDebug: { ready(): Promise<void>; recognizer: any }; tcgCatalog?: any };
      await w.tcgDebug.ready();
      const src = '/src/recognition/';
      const [{ Catalog }, policy] = await Promise.all([import(/* @vite-ignore */ `${src}catalog.ts`), import(/* @vite-ignore */ `${src}policy.ts`)]);
      w.tcgCatalog ??= new Catalog((await (await fetch('/bundle/catalog.json')).json()).cards);
      const r = w.tcgDebug.recognizer, out: Row[] = [];
      await r.detect(id, await createImageBitmap(await (await fetch(`/test-captures/${file}`)).blob()));
      for (const [i, quad] of quads.entries()) {
        const { hits } = await r.recognize({ captureId: id, instanceId: String(i), revision: 0, quad, games: ['yugioh'] }, () => {});
        const { zone } = await r.extract(id, quad, true);
        const codes = policy.printingCodes(hits, w.tcgCatalog), t = performance.now();
        const reading = await r.readPrinting(zone, codes);
        const d = policy.applyPrinting(policy.decideMatch(hits, w.tcgCatalog, { preferredLanguage: 'de' }), hits, reading, w.tcgCatalog, 'de');
        out.push({ capture: file, code: reading.code, edition: reading.edition, preferred: d.kind === 'matched' ? d.preferred?.cardId ?? null : d.kind, ms: performance.now() - t });
      }
      return out;
    }, { file, quads: own.map((l) => l.quad), id: 1000 + n });
    got.forEach((g, i) => rows.push({ ...g, label: own[i] }));
  }
  const edition = (l: Label) => ({ first: '1st Edition', limited: 'Limited', 'none printed': 'Unlimited' })[l.edition ?? ''] ?? null;
  const key = (c: string) => c.replace(/-[A-Z]{1,2}(?=(SE)?\d)/, '-').replace(/-(SE)?0+/, '-$1');
  const coded = rows.filter((r) => r.label.set_code), dated = rows.filter((r) => edition(r.label));
  const wrong = [...coded.filter((r) => r.code && key(r.code) !== key(r.label.set_code!)), ...dated.filter((r) => r.edition && r.edition !== edition(r.label))];
  const ms = rows.map((r) => r.ms).sort((a, b) => a - b);
  console.log(`printing ${coded.filter((r) => r.code).length}/${coded.length}, edition ${dated.filter((r) => r.edition).length}/${dated.length}, wrong ${wrong.length}, median ${Math.round(ms[ms.length >> 1])} ms`);
  expect(wrong.map((r) => [r.label.set_code, r.code, r.label.edition, r.edition])).toEqual([]);
  // A part has too few cards for a meaningful rate; read the counts above across the parts.
  if (of === 1) expect(coded.filter((r) => r.code).length / coded.length).toBeGreaterThan(0.75);
});
