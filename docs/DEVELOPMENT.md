# Current development priorities

The browser scanner is implemented: stable-frame capture → ordered card corners →
perspective warp → fine-tuned DINOv2/ArcFace retrieval → match/value review.
Single-card and variable-card-count binder pages, single-page and persisted batch
workflows, card-back handling and local collection are supported. Evidence and
limitations are in [the browser README](../web/README.md) and
[bundle notes](BROWSER_BUNDLE.md).

Next work:

The [archived 2026-10-17 phone-feedback work log](../archive/docs/PHONE_FEEDBACK_2026-10-17.md)
records the iPhone 13 mini report, capture inventory and the session/camera changes.
The phone report is not a controlled benchmark. Its open items are folded into the
list below.

1. Verify physical iPhone/Safari and Android/Chrome: HTTPS camera access,
   orientation, WebGPU/WASM fallback, first/settled latency, memory, thermal
   behavior, sustained batches and background/resume. Record named devices and
   runtime/provider versions; desktop video mocks do not establish phone results.
2. Expand automated independent real-capture validation, preserving original
   pixels, source/session splits and auditable AI-reviewed corner/identity labels.
   Include single cards, binder pages, >9 cards, negatives, backs and difficult
   variants. No user transcription or manual dataset creation is required.
   Start with the uploaded phone captures (`datasets/sources/phone/captures/`, `datasets/sources/phone/feedback/`):
   AI visual review and exact-reference matching per instance, diagnosis of the
   three reported misses where source evidence permits, and session-grouped
   train/evaluation intake before any further training.
3. Calibrate identity/back/unknown and variant-review thresholds on permitted
   calibration data. Keep locked test captures out of selection; report precision,
   coverage, false accepts and per-scene latency with provenance and denominators.
4. Improve localization/retrieval only against declared baselines (detector:
   `scripts/detection/evaluate_corners_real.py` and `scripts/detection/compare_detectors_real.py`). Maintain the
   shared canonicalization contract and regenerate gallery/export fixtures after
   encoder changes. Similarity is the normal path; OCR is optional and bounded.
5. Fix the card outline on sleeved, hand-held cards. On the 20 Yu-Gi-Oh! photos uploaded on
   2027-01-01 (double sleeves, one card each) the worst corner is off by 2-15% of the card
   diagonal, measured against a SIFT alignment to the catalog picture. Cards are still
   recognized, but the crop can lose the edition text: one "1. Auflage" card was reported as
   Unlimited. Running the detector on a rescaled or tighter image did not help reliably.
   Promising: after the match, align the capture to the catalog picture (normalized
   correlation of small patches, coarse to fine, then a RANSAC homography) and crop again
   before reading. A Python prototype reached 0.6-3.7% in about 40 ms per card on a Mac; it is
   not in the app, its remaining errors are not reviewed, and wrong matches are not tested.

The former roadmap is [archived](../archive/ROADMAP_2026-10-17.md). Preserve source
images and current training/evaluation artifacts during further cleanup.
