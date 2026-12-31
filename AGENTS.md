# TCG Scanner Agent Guide

## Read First

- Read this guide before architectural changes and `docs/DEVELOPMENT.md` before choosing new work.
- The product is the browser scanner in `web/`; read `web/AGENTS.md` and `web/README.md` before changing it and `deploy/README.md` before hosting changes.
- Read `training/AGENTS.md` before any work on training, detection, catalogs, references, labels or datasets, also when the files are under `scripts/`, `datasets/`, `models/` or `tests/`.
- Data and training are automated: synthetic scenes with known identities/corners, AI-reviewed real video crops, acquired catalog references. Do not require the user to capture or label data manually. Expand automated real-domain validation in parallel; label synthetic results honestly.
- For training on the LAN GPU machine, read `docs/GPU_TRAINING.md`.
- For scanner interaction and overlays, read `docs/SCANNER_UX.md`.
- For preferred card language, ambiguous matches, price ranges and valuable-variant review cues, read `docs/MATCH_AND_VALUE_POLICY.md`.
- For encoder training, gallery enrollment, or retrieval changes, read `docs/RECOGNITION_DESIGN.md`.
- To add newly released One Piece or Pokémon sets to the gallery, follow `docs/ADD_CARD_SETS.md`.
- For video acquisition and real-crop mining, read `docs/VIDEO_MINING.md` and `docs/VIDEO_DATA_AUDIT.md`; keep detector proposals separate from exact identities and verified labels.
- For camera triggering and batch lifecycle, read `docs/CAPTURE_CYCLE.md`.
- For collection, annotation, and dataset schemas, read `docs/DATA_COLLECTION.md`.
- For image acquisition or SAMPLE watermark removal, read `docs/IMAGE_SOURCES.md`. Preserve originals and mark generated restorations as synthetic; do not silently promote them into canonical references or independent evaluation.
- `archive/` holds retired scripts and dated work logs (`archive/README.md` lists them); do not revive them without a reason.
- Distinguish implemented behavior, historical experiment results, proposals, and device-verified behavior in reports.

## Product Direction

Build a scanner that is easy to share through a phone-browser URL: camera capture, card localization, perspective correction, exact-card retrieval, local metadata, and a replaceable price service. The browser scanner in `web/` is the product (bundle `ec8eacd57d3590d5`, 2026-12-31: YOLOv8s-pose four-corner detector `models/corner-detector/corners-s640-v4-ft`, GPU-trained DINOv2-small/ArcFace encoder `dinov2-arcface-gpu-20261017`; fp16 encoder on WebGPU, int8 encoder on WASM, fp16 detector on both, 24,581 EN/DE Pokémon/One Piece card rows, 14,777 English Yu-Gi-Oh! artwork rows enrolled without encoder retraining, plus card-back rows). Users choose the games to recognize (default Pokémon + One Piece); search is limited to the selected games' rows. It is in use on phones; automated checks run on desktop Chrome with a test-video camera mock, and no controlled device benchmark exists yet. Thresholds are uncalibrated; the detector is fine-tuned on AI-reviewed real corners after synthetic pretraining. It deploys as a static site to a VPS (`deploy/`) and is installable as a home-screen web app (manifest, no service worker); the installed layout (bottom tabs) applies only in standalone display mode, and a browser tab keeps the normal layout. Browser Back/Forward move between in-app screens (`web/src/ui/history.ts`). The camera stays held inside the scanner and is released when leaving it.

Target enrollment-based recognition: adding reference images and metadata should not require expanding a classifier head. This is an architectural capability, not a guarantee of accuracy on unseen cards or games. One Piece and Pokémon are enrolled; additional games require data and explicit evaluation.

Use **similarity retrieval as the normal recognition path** after localization. OCR is an optional, bounded fast pass for exceptionally clear crops and selective shortlist verification; do not require OCR to succeed or finish repeated retries before similarity runs. When attempted, detect text regions across the rectified card, parse observed game-aware ID tokens and resolve against catalog records without a fixed ID location. A clear uniquely supported code can avoid visual encoding; ambiguous/absent OCR proceeds to retrieval. Quality and time gates need calibration on real captures. PaddleOCR is a candidate backend, not installed. Never invent missing digits or infer a printing from a shared base number. See `docs/OCR_IDENTITY.md`.

Keep the architecture shared across games. One Piece/Pokémon are the trained baseline; Yu-Gi-Oh! is enrolled from the zero-shot transfer evaluation (`docs/research/YUGIOH_ZERO_SHOT.md`: 163/179 reviewed crops top-1, heavy foil weakest). Yu-Gi-Oh! gallery rows are artworks; printings (set code × rarity) are catalog-only versions and stay unresolved until chosen. Defer Magic/sports expansion; catalog adapters and printing-resolution rules remain game-specific.

Single cards and multiple cards are equally required from the first implementation. A binder page with nine cards is a primary acceptance scenario, not a later enhancement. Give each captured card an independent instance/state and show a clean instruction/progress overlay throughout capture, recognition, confirmation, and page review.

Card count is variable. Nine is a benchmark scenario, never a fixed input shape, required grid, annotation length, or maximum. Collect scenes with zero, one, and arbitrary multiple cards, including more than nine; detection emits a variable-length instance list. Recognition/gallery images represent individual cards, and encoder mini-batch size is independent of scene card count.

Prefer stable-frame capture as the first scanning mode: lightweight scene-stability check → capture → detect → recognize → review on that fixed image. Continuous per-card tracking is optional later work. Provide configurable auto-when-steady, manual, and optional repeat-while-steady triggering as specified in `docs/CAPTURE_CYCLE.md`.

Two scan workflows exist (Home → workflow choice). **Single review** recognizes and reviews each capture before the next. **Batch review** (auto scanning starts only on an explicit Start, with a page-turn window after each page) detects, stores each card's canonical crop in IndexedDB, saves the page with cards `queued`, releases the capture and returns to the preview; a persisted background queue recognizes stored crops one at a time and survives reloads. See `web/README.md`.

Card backs are enrolled as gallery rows (`back:pokemon`, `back:onepiece`, `back:yugioh` TCG back; no OCG back). A confident back hit becomes the `back` state: shown and counted separately, never matched, priced, reviewed or saved as a card. Back thresholds are uncalibrated.

## Current Evidence Limits

- Do not describe existing validation scores as real-world accuracy or select deployment thresholds from them.
- Physical-phone performance is unbenchmarked and unknown rejection is uncalibrated. Counts, splits and what each score does and does not show are in `training/AGENTS.md`.

## Repo Map

- `web/`: the browser scanner (Vite + TypeScript, onnxruntime-web worker); rules in `web/AGENTS.md`, usage in `web/README.md`.
- `deploy/`: VPS hosting (shared Caddy HTTPS proxy, scanner stack with the upload and weekly price services, tag deploys); see `deploy/README.md`.
- `training/`: rules for training, data and labels in `training/AGENTS.md`.
- `training/recognition/`: card encoder trainer (`train_retrieval.py`), pinned backbone loader (`backbone.py`), shared canonical preprocessing (`canonical.py`), OCR/identity-evidence helpers.
- `training/detection/`: synthetic scene renderer (`scene_renderer.py`) and the YOLO-pose corner trainer (`train_detector.py`); see its README.
- `scripts/`: CLI tools grouped by stage (`catalog/`, `video/`, `curation/`, `detection/`, `release/`, `maintenance/`); index in `scripts/README.md`.
- `datasets/` (DVC): `curated/` (accepted gallery + labeled queries), `staging/`, `sources/` (catalog syncs incl. the original 1,399-card One Piece scrape, video excerpts/frames, phone captures), `review/` (AI review records behind `curated/`), `detection/` (real-corner labels, parity scenes), `prices/` (product ids, price sources and the seed of the price history), `reference-thumbnails/`; see `datasets/README.md` and `docs/DATASET_LAYOUT.md`.
- `models/` (DVC): pinned DINOv2-small weights, the deployed encoder and detector, browser exports and parity fixtures; see `models/README.md`.
- `runs/`: local scratch for training/experiment output, never versioned. A run is promoted by moving it into `models/` (or its data into `datasets/`), then `dvc add`, `dvc push` and committing the pointer. Do not write versioned inputs into `runs/`.
- `archive/`: retired scripts/tests, dated work logs and research, the original scraper notebook and the old roadmap; not maintained.

## Implementation Rules

- Preserve unrelated work, Python tooling, notebooks and model artifacts. Do not rewrite notebooks for unrelated fixes.
- Keep capture, inference, geometry, tracking, recognition policy, metadata, prices, and UI separate.
- Version preprocessing: full-card policy, aspect ratio/padding, RGB order, resize/interpolation, tensor layout, and exact channel normalization. Query and gallery must use the same contract.
- Use camera-localization and known-gallery-bounds adapters feeding the same canonicalizer/encoder-input stages. Do not force verified digital references through a detector, randomly augment gallery inserts, crop away identity text, or mix trained preprocessing contracts. Validate golden crops/tensors/embeddings across runtimes and rebuild the gallery when its contract changes.
- Export parity checks must compare real outputs across runtimes, not just tensor shapes. Missing or failed checks must be reported as unverified.

## Verification

Choose checks appropriate to the change. Documentation changes need link/path and diff checks; they do not require training. Useful existing commands, after installing dependencies and restoring required artifacts (`dvc pull`):

```bash
.env/bin/python -m unittest discover -s tests -v
cd web && npm run typecheck && npm test && npm run e2e
.env/bin/python scripts/detection/generate_detection_scenes.py --output runs/detection/smoke-scenes --train 8 --val 4 --workers 2
.env/bin/python scripts/detection/build_corner_dataset.py --scenes runs/detection/smoke-scenes --output runs/detection/smoke-corners --train 8 --val 4 --max-tilt 50
.env/bin/python training/detection/train_detector.py --data runs/detection/smoke-corners/dataset.yaml --from-scratch --epochs 1 --imgsz 320 --batch 4 --device cpu --name smoke
DEPLOY_HOST=user@VPS deploy/deploy.sh --dry-run
```

Web parity tests are skipped, not passed, when their fixtures are missing. Physical-phone testing remains mandatory for camera, orientation, latency, memory, thermal behavior and browser compatibility claims. Record unavailable tools and artifacts honestly.
