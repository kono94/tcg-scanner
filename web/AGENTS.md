# Browser Scanner Rules

Rules for work in `web/`, on top of the root [AGENTS.md](../AGENTS.md). Paths are relative to the repository root.

## Capture, Session And Value Rules

- For the single-page snapshot mode, keep at most one active capture batch with no queued timer batches. All detections/crops/overlays refer to the same immutable capture. A repeat capture replaces candidate page results; it never appends new physical copies automatically.
- Batch mode is the sanctioned exception: each capture is reduced to stored crops and released before the next, and its background recognition queue is persisted, FIFO, yields to single-page work, pauses while hidden and has explicit admission control (no capture while 90 cards wait, resume at 60). Auto capture waits for a page turn. Keep the queue rebuildable from saved pages.
- Stability dwell and repeat cooldown are separate configurable settings. Reset the dwell on scene motion or stale/missing samples; do not infer scene stillness solely from phone sensors. Countdown expiry never bypasses busy/lifecycle/quality checks.
- Use a bounded latest-frame buffer. Admission control must happen before work is appended to a serial queue or worker message queue.
- Bound recognition work globally and per track. Coalesce pending crops; expire stale jobs; schedule tracks fairly.
- Support at least nine independently progressing card instances from the outset. A bounded worker may process them sequentially; one slow/unknown card must not block the others or cause confirmed cards to be repeatedly scheduled first.
- Derive counts from actual instances. Do not pad to nine, truncate at nine, require nine for capture/review, or equate an expected pocket layout with detections. Resource limits must be explicit and surface partial results; process larger lists in bounded chunks/lazily.
- Keep page, physical card instance, track, and catalog identity separate. Two pockets containing the same card ID are two copies. Save each page instance idempotently; do not count tracker churn or refreshes as new copies.
- Tag work with session/page generation, capture ID/timestamp, instance ID/revision, and model/index version; include track IDs/revisions only in tracking modes. Reject obsolete results; callbacks must never create retired state.
- Use monotonic time for intervals and frame age. Stop/reset/background transitions must invalidate work and release retained frames/crops.
- In tracking modes, associate detections and tracks one-to-one and specify expiry in elapsed time; do not let a successful tracker keep a lost card alive indefinitely. Snapshot mode requires no cross-frame object association.
- Confirm snapshot identities with calibrated retrieval/detail evidence and review; repeated inference on identical pixels is not independent confirmation. Tracking modes may additionally use recent independent captures. A highest-ever score must not permanently lock recognition or finalize an unconfirmed card.
- Name coordinate spaces explicitly: raw sensor pixels, oriented source pixels, detector input/letterbox, normalized detections, crop pixels, preview/view pixels.
- Carry transforms and orientation with frames. Test aspect-fill/object-fit cropping, mirroring, all supported rotations, and corner ordering outside views.
- Keep price access behind a service protocol. Network requests do not belong in the camera/inference loop. Prices come from the server's weekly job (`deploy/scanner/price-service/card_prices.py`, served under `/prices/`); the bundle's `prices.json` is the fallback, built by the same module. Visitors' browsers never contact the price sources.
- Preferred card language is an explicit display/pricing fallback when observed language is unknown, never recognition evidence or a training label. Show `English assumed` or equivalent; preserve compatible alternatives and let observed language override the preference. A fallback must not silently confirm an exact printing.
- Every instance exposes a value status and a supported plausible-versions range in details/review. Keep preferred estimates distinct from the all-plausible-candidate range; do not hide valuable alternatives because they differ from the preferred language. Use compact `Check variant` indicators and a single-card investigation flow. Incomplete prices stay unknown, never zero; prices and recognition resolve independently. Follow `docs/MATCH_AND_VALUE_POLICY.md` for evidence, quote comparability and provisional saves.

## Scanner Overlay Rules

- Follow `docs/SCANNER_UX.md`. Use thin white acquisition outlines, a restrained white scan-line sweep on capture, compact per-card status badges, and one page-level instruction/progress area.
- Drive the UI from explicit semantic states: locating, stabilizing, queued, recognizing, verifying, confirmed, needs-attention, paused, and review. Do not infer state from confidence colors or label strings.
- A scan-line animation is capture feedback, not recognition percentage. Wait indicators must correspond to pending work; stop them on success, failure, pause, retirement, and timeout. Never add an artificial delay before showing a completed result.
- Show `Scan in X s` only for an armed, eligible capture countdown; motion resets it. Show processing/review states while busy, rather than a misleading next-scan deadline. Render snapshot boxes on the captured image, never on a moving live preview.
- Keep the card faces visible. Nine-card mode must not render nine large name/price labels; show details on selection or in review. Debug telemetry is opt-in.
- Show actual counts such as `6 ready · 2 checking · 1 needs attention`. Never invent a nine-card detection count from the expected layout or claim page completion while unresolved work remains.
- Provide targeted retry/skip and an explicit next-page action; invalidate page-generation work on page changes. Partial results remain reviewable and must not be presented as a complete page.
- Support reduced motion, non-color status cues, readable contrast, and touch targets on small phones. Geometry and recognition logic stay outside views.

## Browser Rules

- The scanner lives in `web/`. `scripts/release/export_browser_models.py` writes ONNX models plus golden fixtures; `scripts/release/build_browser_bundle.py` assembles the content-versioned bundle (defaults select the current GPU export, corner detector and `datasets/prices`; pass the int8 encoder, `--fp16` and `--enrolled models/browser-export/gpu-20261017/enrolled/yugioh.json` explicitly, otherwise the bundle loses those models and Yu-Gi-Oh!; full command in `web/README.md`). TypeScript preprocessing must stay bit-exact with `canonical.py` on those fixtures; rerun `npm test` after any contract change. After a new bundle: `dvc add web/public/bundle && dvc push`, commit the pointer, then deploy.
- Deploy by pushing a tag (`deploy/README.md`). When `web/public/bundle.dvc` or `datasets/reference-thumbnails.dvc` changed, run `deploy/push-artifacts.sh` before tagging. `deploy/deploy.sh` uploads the working tree by hand. The shared proxy (`deploy/proxy/`) is never deployed by a tag.
- The GPU path runs the fp16 encoder, the WASM/CPU path the int8 encoder, and both the fp16 detector (each when the bundle has it). Run `scripts/release/compare_model_precisions.py` after every export and check fp16/int8 parity against fp32 before shipping.
- Use HTTPS for physical-phone camera access; a laptop LAN HTTP address is not the phone's localhost.
- Keep inference off the main UI thread. Feature-detect capabilities, attempt the pinned runtime/model, and fall back from WebGPU to WASM on initialization or inference failure.
- Treat WASM threading as optional; it requires browser support and cross-origin isolation. Host matching runtime JS/WASM assets together.
- Stop camera tracks and invalidate pending work when hidden/stopped. Close transferred frame resources explicitly.
- Version and atomically update model/index/catalog caches. A shared URL must not serve incompatible cached artifacts.
- Device benchmarks must name phone, OS, browser, runtime version, execution provider, input size, catalog size, and warm-up/sustained duration.
