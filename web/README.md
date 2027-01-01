# Browser scanner

Vite + TypeScript scanner using the stable-frame cycle from `docs/CAPTURE_CYCLE.md`:
stability check → one capture → four-corner detection (YOLOv8s-pose) → perspective warp →
DINOv2/ArcFace embedding → exact cosine search → match/value policy → review. Inference
runs in a worker with onnxruntime-web: WebGPU with the fp16 encoder, falling back to WASM
with the int8 encoder; both use the fp16 detector. Status: in use on phones; automated checks run on desktop Chrome with a test video.
Thresholds are uncalibrated. The detector combines synthetic pretraining with AI-reviewed
real-corner fine tuning; phone performance remains unverified.

Current bundle `69ab4ce9` (`web/public/bundle/manifest.json` records the full provenance):
encoder from `models/card-encoder/dinov2-arcface-gpu-20261017`, detector
`models/corner-detector/corners-s640-v4-ft` at 640 px (box confidence 0.6), 24,581 English/German
Pokémon and One Piece card rows, 14,777 English Yu-Gi-Oh! artwork rows and 7 card-back rows.

## Games

Home and Settings show the games in the bundle as toggle tiles with their official logos from the
bundle (`logos/`; default: Pokémon and One Piece; at least one stays selected). Recognition searches only gallery rows of the selected games
(`gameMask` in `src/recognition/gallery.ts`), so a card is never matched to an unselected game;
margins are measured within that scope too. Single-page scans use the selection at capture time;
batch pages store it (`SavedPage.games`) and their queued cards are searched with it after a reload.
Manual catalog search still covers every game, selected games first.

Yu-Gi-Oh! gallery rows are artworks (`kind: 'artwork'`): the printing (set code × rarity) is not
visible to retrieval, so a match shows the artwork, lists every printing of the card as a plausible
version (value range) and asks for set code and rarity when they change the price. The answers price exactly that
printing. As the last step of the scan, a small reader looks for the set code and edition on the card and settles
the printing when it can (`src/recognition/printing.ts`, rules in `docs/OCR_IDENTITY.md`): from the held
capture in single mode, from a stored full-detail strip (`SavedCrops.zone`) in batch mode. While it is
open, the saved card offers **Take a close-up**, a photo of that one card with the phone's camera app;
it updates the same card. Settings → Advanced has **High-resolution photos** (experimental, off): page captures
through `ImageCapture.takePhoto()` where the browser supports it, else the video frame.

## Setup

The fastest start is pulling the built artifacts with DVC (see the root README):
`dvc pull web/public/bundle web/public/media models/browser-export/gpu-20261017`, then step 4.
To build them yourself (defaults select the current GPU run and fine-tuned corner detector):

```bash
# 1. Export encoder + gallery + parity fixtures (writes runs/browser-export/<name>/)
.env/bin/python scripts/release/export_browser_models.py \
  --run models/card-encoder/dinov2-arcface-gpu-20261017 \
  --output runs/browser-export/<name>   # promote to models/browser-export/ when it ships
# 1b. int8 encoder for the WASM path: onnxruntime dynamic quantization (per-channel MatMul/Gemm
#     weights) of encoder.onnx -> encoder.int8.onnx. No script is committed.
# 1c. fp16 encoder (WebGPU) and detector (all paths) plus precision_report.json, comparing
#     fp32/fp16/int8 on the real labeled queries and held-out corner frames:
.env/bin/python scripts/release/compare_model_precisions.py --export models/browser-export/gpu-20261017
# 2. Assemble the versioned bundle (web/public/bundle, gitignored). Card-back rows are added
#    from datasets/curated/recognition/backs/manifest.json when present (--no-backs to omit);
#    scripts/catalog/acquire_card_backs.py (re)creates those references.
.env/bin/python scripts/release/build_browser_bundle.py \
  --export models/browser-export/gpu-20261017 \
  --encoder-int8 models/browser-export/gpu-20261017/encoder.int8.onnx --fp16 \
  --enrolled models/browser-export/gpu-20261017/enrolled/yugioh.json \
  --prices datasets/prices   # refresh first: scripts/release/update_prices.py
# The export's detector.onnx is the current detector; --detector-weights <best.pt> replaces it
# (re-exported per build, so the bundle version changes even for identical weights).
# Yu-Gi-Oh! rows: scripts/catalog/enroll_yugioh_gallery.py (references into datasets/curated,
# printings, fp32 embeddings into <export>/enrolled/).
# German Pokémon versions come from datasets/sources/catalog/pokemon-de-tcgdex/cards.json
# (saved TCGdex /v2/de/cards; refetch it to pick up new German cards).
# Game logos come from datasets/sources/catalog/game-logos (scripts/catalog/acquire_game_logos.py).
# 3. Optional: local test videos for the camera mock (web/public/media, gitignored)
node web/scripts/link-media.mjs
# 4. Run
cd web && npm install && npm run dev
```

Open `http://localhost:5173`. Choose **Scan**, **New binder…**, or a **Test video**. `?mock=<file>`
starts a test video directly. The video mock plays a local file and passes
`captureStream()` into the same path as `getUserMedia`. It is labeled in the UI and is
not a camera benchmark. Phones need HTTPS for camera access; a laptop's LAN HTTP
address does not count as localhost on the phone.

## Home, binders and the Collection

Home shows **Continue <binder>**, the workflow choice (**Single review** = review each
capture before the next, the default; **Batch review** = scan many pages, review at the end)
with a one-line explanation, then Collection (its subtitle reads `€X · N cards · M binders`:
matched cards with a known price, unknown prices never counted), Settings, **New binder…**
(optional name) and **Finish binder**. Binder headings in Collection show name and value,
the details below, then **Continue scanning**, **Rename** and **Delete** in one row.
Tapping the value of a binder, the whole collection or a page opens its value history
(`valueSeries` in `src/prices/history.ts`, rules in `docs/MATCH_AND_VALUE_POLICY.md`).
Confirmations and renaming use an in-app modal dialog (`src/ui/dialog.ts`, native
`<dialog>`), not the browser's `confirm()`/`prompt()`.

After a scan, one card opens as that card and several as a page overview; what each line and question means is in
`docs/SCANNER_UX.md` (Review of a scan).

The UI says binder → page → card; a card scanned on its own is a card of the binder, not a page
(`SavedPage.single`, `isSingle`), and takes no page number. `splitPage` turns a saved page into single cards. In code and storage a binder is still a scan session
and a page a capture/`SavedPage`. A new unnamed binder is called `Binder N`. Rename or
continue any binder from its Collection heading. Collection has two views: **Binders**
(binder → pages and single cards) and **All cards** (every saved card sorted by current value, with a
**Needs a check** filter). Sessions persist
across reloads and days. Starting another session parks the previous one; it does
not delete it, except an unnamed session that never saved a capture. On upgrade, the
legacy session stays active only if it was used within its old three-hour window. Both scan workflows share the session's page counter.

Saved pages appear as **Page 1**, **Page 2**, etc., single cards as **card N** in the order they were saved. A retry revises the
current capture; repeated saves are idempotent. New sessions start at 1; finishing
a batch, switching workflows, deleting a capture or reloading does not reset the
counter. Existing saved groups migrate without changing their keys, numbering,
quantities or stored crops. Existing duplicate display numbers are preserved.
Each binder in Collection also has **Delete**, including binders with no saved pages. The in-app confirmation removes that group's saved cards,
crop storage and session metadata, and retires its queue work. Other collections
and already uploaded training originals are unaffected.

The collection lives only in this browser. **Export** (Collection header) saves the whole collection as
a JSON file (`src/collection/transfer.ts`), through the share sheet where the browser can share files
and as a download otherwise. The file holds binders, pages and saved cards (identities, choices,
scan-time values, small thumbnails) but not the full crops. **Import** merges such a file into this
browser: pages already present are skipped (re-importing never doubles cards), existing binders keep
their names, imported cards cannot be re-checked from a crop, and cards still queued in the exporting
browser arrive as needing a check. There is no server sync and no account.

## Navigation, Back and installing as an app

Screens map to history routes below Home (`scan`, `scan/card`, `scan/review`, `scan/batch`,
`collection`, `collection/page`, `collection/page/card`, `settings`; `src/ui/history.ts`,
`App.route()`). Opening a deeper screen pushes a history entry, closing it with its own
control goes back to that entry, and switching to another tab goes back to Home first,
so the browser's Back/Forward and Android's Back gesture step out one screen at a time and
Back from any tab returns Home. The URL never changes. After a reload the app opens on Home
and walks the old entries back. Forward can reopen a tab, not a closed card or page.

The app is installable (`public/manifest.json`, icons in `public/icons/` rendered from
`icon.svg` by `node scripts/render-icons.mjs`). In a browser tab nothing changes except a
dismissible **Install as app** box on Home: an **Install** button where the browser offers a
prompt (Chromium, `beforeinstallprompt`; Chrome's own install bar is suppressed, its menu entry
stays), or *Share → Add to Home Screen* on iOS. Opened from the home screen
(`display-mode: standalone`, or `navigator.standalone` on older iOS; `src/ui/install.ts` sets
`html.standalone`), the app runs without browser toolbars: a bottom tab bar
(Home · Scan · Collection · Settings) replaces the Home link and Home's own Collection and
Settings buttons, the page review, card viewer and
full-screen photo cover it, and `theme-color` follows the app theme. No service worker: the
app needs the network to load as before. Checked in desktop Chrome only (installability via
DevTools, standalone layout by emulating the media query); the iOS status-bar style
(`default`), safe-area spacing and Android's Back gesture still need a phone.

## Camera lifecycle and responsiveness

Inside the scanner the camera stays held: while processing, reviewing a capture or
viewing a card its tracks are only disabled (instant resume, no new permission request), in
both workflows. Leaving the scanner (Home, Settings, Collection, the batch review) stops the
tracks, so the camera hardware and the phone's camera indicator turn off; returning to the
scanner acquires it again (`CameraHandle.suspend()/reopen()`, about a second, and possibly a
new permission prompt where the browser does not remember the grant, notably iOS). A failed
reopen releases the camera and returns Home with the error (no automatic retry). Returning to
acquisition requires fresh nonblank pixels and resets the stability dwell. Finishing a session,
hiding or leaving the browser page ends tracks and detaches the video. Test videos have no hardware and are only paused.

The bolt beside **Scan now** switches the camera light (`CameraHandle.setLight`, the `torch` capability). It is shown only
where the browser reports one. The light is off while a capture is processed or reviewed, comes back with the live
preview, and starts off after leaving the scanner. Checked with a fake camera, not on phones; light on sleeves and foil
can cause glare, so switching it on shows a short hint to tilt the card.

Model
sessions remain independent. Changed on 2026-10-20 from keeping one disabled stream across
Home/Settings/Collection visits. User-reported on an iPhone (Chrome on iOS, dev server): repeated
single scans keep the camera without a new permission notice; reopening after Home/Collection
shows the system's camera notice once. No controlled multi-device check.

Concurrent camera opens are coalesced; obsolete permission results are closed.
No automatic permission retry loop runs. Browser permission persistence is outside
the app's control: one prompt across reopens, reloads and restarts cannot be guaranteed. Physical Safari camera
indicator, power consumption, focus/restart timing and sustained performance still
need controlled checks. The iPhone 13 mini feedback is recorded in
[the archived work log](../archive/docs/PHONE_FEEDBACK_2026-10-17.md).

Rendering follows state changes and active presenter animations instead of an
unconditional frame loop throughout inference. Diagnostics log camera-open and
first nonblank-preview timing; these do not measure autofocus completion. Repeat
mode resumes camera delivery when acquiring the next replacement capture.

## Batch workflow (Settings → Scan workflow)

"Batch review" scans page after page (auto when steady or manual). In auto mode, entering
the scanner (e.g. **Continue <binder>**) only opens the live preview: automatic scanning
starts with **Start scanning** under the preview, **Pause scanning** stops it (`Scanning
paused` with a `Paused` box over the preview; **Continue scanning** resumes), and leaving the
scanner or losing the camera stops it again (a manual shutter button stays available
while it runs). Start scans the page in view after the steady dwell, without a page-turn
gate. Per capture:
detect → the worker writes each card's canonical crop (PNG, encoder-contract pixels), display
crop and thumbnail → IndexedDB → the capture is released (worker buffer dropped) → the page is saved
to the Collection with its cards `queued` → back to the live preview. During
processing and camera warm-up, one display-sized frozen capture stays visible;
muting the stream never intentionally exposes its black output. The full worker
capture is still released after extraction. `src/batch/session.ts`
then embeds + searches one stored crop at a time (FIFO across pages, yields to single-page work,
paused while hidden) and writes each result into the saved card. The queue is rebuilt from the
saved pages at boot, so a reload or killed tab loses nothing. Admission control: no capture while
90 cards wait (resumes at 60). Auto mode waits for a page turn (scene moved and differs from the
last capture; uncalibrated threshold) before the next automatic capture. When frame
delivery was suspended during extraction, a fresh steady image that differs from
the captured reference can establish a page turn that occurred during the gap.
The unchanged page remains gated, and the scene is rechecked up to the actual
capture rather than latching a temporary change. Uniform exposure shifts are
removed from the luma comparison. After a saved (or skipped repeat) page, a page-turn window
(Settings → Advanced → Time to turn the page, default 5 s; settings revision 3 raises
stored values below 5 s once) starts when the saved photo is replaced by the live preview.
During it no capture happens and a large `Turn the page · N s` instruction with an emptying
bar sits over the preview. Then `Hold steady · Scan in X s` with a filling bar: the steady
dwell counts only from the end of the window, so steadiness while turning does not
trigger a capture. If the scene still matches the previous page, `Turn the page · Waiting
for page N` stays up. A capture that found no cards only waits 1.5 s. The window is
separate from steady dwell and single-capture repeat cooldown. Timings are uncalibrated
and not device-verified.

After detection the found cards are outlined on the frozen capture. When the page is
stored, the frozen photo shows `Page N saved · K cards · turn the page` for at least 1.5
seconds and until fresh preview pixels arrive, instead of a `Starting camera` flash, so a
missed card can be seen before the page is turned. Each capture also gives a short
vibration (Settings → Capture feedback). Browsers without the Vibration API (iOS Safari)
play a soft click instead, once audio was unlocked by a tap. Neither is device-verified.

Before admission, rectified card appearances are compared one-to-one with saved
captures in the same named session. A repeat found by an **automatic** capture is
skipped silently: its crops are removed, nothing is saved, and a note says
`Already scanned (page N) · turn the page`; auto capture waits for a page turn again.
A repeat found by a **manual** Scan now is a **possible repeat**: excluded from saved
counts and background recognition, its reduced crops held for explicit
**Keep anyway**, which also works after reload. While a repeat is held, capture (auto and manual),
finishing the batch and switching or finishing the session wait for **Keep anyway**
or **Dismiss**; only Dismiss (or deleting its collection) discards the candidate.
Overridden captures record that decision.
These are uncalibrated appearance heuristics, not physical-card identity or a
guarantee of duplicate detection. Identical-looking physical pages may need
Keep anyway. Existing saved crops acquire signatures lazily with a bounded
48-card decoding budget per attempt; missing old crops cannot establish a match.

"Review" (finish the batch) lists
the cards that need the user and opens the Collection card screen for each. On desktop Chrome
(WebGPU) the stored-crop path gave identical top-1 identities and scores to direct recognition on
six cards of the test video; not measured on a phone.

## Phone reload diagnostics (dev server)

`debug.ts` keeps an "alive" marker in localStorage. Each boot logs `navigation` type and, for the
previous page of the origin, `previous-session` (ended with pagehide / bfcache / hmr-full-reload)
or `previous-session-unclean` (no pagehide: crash or tab killed) with its last breadcrumbs.
`hmr-full-reload` (client) and `server-file-*` (server) lines mark dev-server reloads, which also
reload a connected phone. Capture/page breadcrumbs carry what is alive on the UI thread
(display crops, still image, batch backlog); WebKit exposes no heap size.

"Share scans to improve recognition" (Settings → Advanced, **on by default**, can be turned off) POSTs each
capture with at least one detected card (JPEG plus detections, browser and the technical notes since the previous upload) to `/api/capture`, and each user
correction (crop plus decision) to `/api/feedback`. The dev server stores them under
`datasets/sources/phone/{captures,feedback}/<date>/` (automated runs: `runs/*-tests/`); a deployment
sends them to the upload service on the VPS ([deploy/README.md](../deploy/README.md)).
New uploads also carry persistent scan-session, capture and source-visit IDs,
plus reported browser user agent and execution provider. A source visit is one
document load; repeated physical views across visits must still be grouped during
dataset review. Uploaded geometry is an unverified detector proposal, not a label.

The notes (`notes_since_last_upload`, `src/diagnostics.ts`) say how long loading, detecting, recognizing and reading
took, how many MB of models were downloaded, which provider and how many threads were used, errors, and whether the
last visit ended cleanly or was killed, with its last breadcrumbs. They stay in memory and are sent only with a shared capture.

## Model files and updates

Each model file is kept in Cache Storage under its content hash (`src/inference/model-store.ts`), so an update downloads
only the files that changed. Files the current bundle does not use are deleted once the models are ready. Identical files
from the per-bundle stores of earlier app versions (`tcg-bundle-*`) are taken over, and those stores deleted.

On iPhones and iPads the models run on one WASM thread. Settings → Advanced offers WASM or, as a
test, WebGPU, which there runs the detector only. If the page dies on screen with it, the next start goes back to the CPU (`src/inference/compute.ts`).
Tried on one iPhone on 2027-01-01: with detector and encoder on WebGPU the page was closed in all 4 scans, after the card
was recognized and before its reading finished. With the detector only it was closed in the 4th scan, at the same point, with
high-resolution photos on; the detector took a third of the time, but recognizing and reading took longer than with WASM just
before (the phone may have been warm). Memory is the likely cause; WebKit does not report it.

## Card backs

Card backs are recognized by the normal search: the bundle appends gallery rows for
`back:pokemon` (international back) and `back:onepiece` (blue main-deck back), embedded
with the same fp32 encoder and tcg-full-card-v1 contract (`manifest.json` → `backs`,
`gallery.back_rows`). A confident back hit (score ≥ 0.65, margin ≥ 0.10 to the best
card; uncalibrated) gives the card state `back`: shown as a small `Back` pill and in
the page counts (`7 ready · 2 backs`), never matched, priced, reviewed or saved (in batch mode the card is removed from its saved page). See
`docs/MATCH_AND_VALUE_POLICY.md`.

`scripts/release/evaluate_card_backs.py` (2026-10-17, gpu-20261017 encoder, EN/DE gallery of
24,038 card rows + 6 back rows): none of the 298 real front crops (train/val/test) is
decided as a back or changes its top-1 (0 of 86 test queries changed); their best back
score is at most 0.34 (median 0.05). Over all card reference rows the closest to a back
is 0.57 (Poké Ball trainer art). Positives: 12/12 held-out real Pokémon back scans and
432/432 synthetic photo-like back views (perspective, glare, sleeve sheen, blur, JPEG,
corner noise; variants of a gallery reference scored leave-one-reference-out) are
decided as the right game's back, minimum score 0.77. The positives are few and partly
synthetic, with no phone captures of backs; the held-out real scans share one scan
session with two gallery references. The detector's recall on backs in binder photos is
unmeasured (on the 16-back scan it returned 9 card-sized boxes at 640 px).

## Checks

```bash
npm run typecheck
npm test          # parity with Python/OpenCV/Ultralytics fixtures, policy, cycle, session, presenter
npm run e2e       # Chrome via Playwright: test-video scan end to end
E2E_ALL=1 npx playwright test printing   # reader on the labelled phone captures (minutes; PRINTING_SHARD=i/n runs a part)
```

Vite allows one dev server per project. To run parts of the suite at the same time, start `npx vite --port 5179
--strictPort` first; every Playwright process then uses that server.

Unit tests read fixtures from `models/browser-export/gpu-20261017` and the sibling
`corner-decoder-fixture` (override with `TCG_EXPORT_DIR`). These fixtures exercise the current GPU encoder and pose detector. Without them, the parity suites are skipped rather than passed.

## Layout

- `src/vision/`: tcg-full-card-v1 warp/resize/normalize (bit-exact with OpenCV on the fixtures), pose (four-corner) decode, legacy OBB decode, NMS.
- `src/recognition/`: gallery search, catalog families, match policy, set-code and edition reader, collector number of reprints, 1st Edition stamp, reverse holos (set logo, foil pattern), value ranges.
- `src/capture/`: stability monitor and capture cycle (pure, timestamp-driven).
- `src/session/page.ts`: page instances, one bounded recognizer, retries, timeouts, generation guards.
- `src/batch/`: batch workflow (capture → stored crops → background recognition queue persisted in the Collection).
- `src/inference/`: worker protocol, worker, client.
- `src/ui/`: Darkroom view, crop-flight presenter, settings, screen history, install/standalone support.
- `src/prices/`: replaceable price service. It reads the server's weekly prices (`/prices/latest.json`), falls
  back to the bundle's `prices.json` when they are missing or older, looks for newer ones when the app
  returns to the foreground after six hours, and loads history shards when a chart opens: one for a
  card, those of all its cards for a binder or the collection (16 at a time, keeping only their series).
  Locally `/prices/` serves `runs/prices/data/public`, filled by
  `.env/bin/python deploy/scanner/price-service/card_prices.py once --data runs/prices/data --bundle web/public/bundle`.
