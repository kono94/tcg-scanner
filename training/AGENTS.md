# Training And Data Rules

Rules for training, detection, catalogs, references, labels and datasets, wherever the files are (`training/`, `scripts/`, `datasets/`, `models/`), on top of the root [AGENTS.md](../AGENTS.md). Paths are relative to the repository root.

## Current Evidence

- The original corpus has 1,399 One Piece reference images. The gallery contains 4,775 English One Piece, 19,806 physical English Pokémon, 154 Japanese One Piece and five Japanese Pokémon references; provider gaps remain. See `docs/DATASET_CLEANUP.md` and the live manifests.
- The retired classifier manual-evaluation fixtures duplicated training images; historical metrics from them are not an independent camera benchmark.
- The detector (YOLOv8s-pose, four card corners) is `corners-s640-v4-ft` at 640 px, with synthetic pretraining plus AI-reviewed real-corner fine tuning; the app ships an fp16 copy (23.0 MB raw / 21.2 MB gzip). Physical-phone performance is unbenchmarked. See `docs/BROWSER_BUNDLE.md`.
- The deployed encoder `dinov2-arcface-gpu-20261017` (trained and evaluated on 24,197 references; sets added later are only embedded, see `docs/ADD_CARD_SETS.md`; 6,000 classes, 4 trainable blocks, 2,100 steps) ranks the exact ID first for 20/24 validation and 85/86 test crops; earlier runs are in `docs/RETRIEVAL_TRAINING.md`. Validation is Pokémon and test is One Piece, from few videos with repeated views and AI-reviewed labels. These are retrieval diagnostics, not scanner accuracy, and unknown rejection is uncalibrated.
- Browser parity: encoder ONNX vs torch min cosine 0.9999996. On 298 real queries the fp16 encoder keeps the fp32 top-1 on 298 (min cosine 0.99999) and the int8 encoder on 296 (mean cosine 0.991); the fp16 detector finds the same 139/156 held-out real cards as fp32 (`precision_report.json`). The manifest marks in-browser runtime parity as unverified.

- Real queries: 298 AI-reviewed, reference-matched single-card crops across 158 catalog-art identities, split 188 train / 24 val / 86 test by source video. Repeated views are not distinct physical cards; these labels are not measured recognition accuracy or independent real-corner ground truth. Counts and the review history are in `docs/DATASET_CLEANUP.md` and `docs/VIDEO_DATA_AUDIT.md`.
- Catalog syncs are resumable; read their live manifests rather than claiming complete coverage. Pocket digital records stay separate from physical TCG references.

`ocr_identity.py` / `scripts/curation/propose_card_labels.py` provide a Tesseract OCR baseline; PaddleOCR remains a proposed backend. Frozen-encoder and GroundingDINO experiments are historical (`archive/docs/FOUNDATION_MODELS.md`). Prefer the working `.env/bin/python`.

Distinguish source videos, retained frames, repeated physical views, raw boxes, geometry-eligible crops and exact labeled examples. Similarity is the normal path; do not require high-quality training views to yield OCR codes before they can be assessed for visual retrieval.

## Detection Rules

- The detector predicts four ordered card corners (YOLOv8-pose) and crops by perspective warp; the OBB (rotated-rectangle) path is retired. Train corners on upright scenes: sideways cards make corner names ambiguous, upside-down cards are fine because corner order is geometric. Replace the detector only when it wins `scripts/detection/evaluate_corners_real.py` and `scripts/detection/compare_detectors_real.py`.
- Preserve true physical-edge annotations; do not turn axis-aligned or rotated boxes into claimed corner ground truth. Keep geometric corner order distinct from upright artwork orientation.

## Retrieval And Data Rules

- Use the normalized layout and manifests in `docs/DATASET_LAYOUT.md`; `datasets/curated/` is the accepted dataset, while acquisition and unresolved candidates remain staging data. Recognition query folders contain complete single-card crops only. Multiple-card scenes belong in detection data, where every relevant instance must be annotated before promotion. Preserve source frames/catalog originals and hashes when deleting rejected derived crops.
- The main agent itself must visually compare retained real-query crops with the actual reference artwork before assigning a catalog ID. OCR, local-feature and subagent results are only proposals. A high inlier count or matching character name is insufficient: shared text/layout and alternate artwork can yield convincing false matches. Missing source pixels must not be filled to turn partial cards into complete queries.
- Source video acceptance requires actual available format metadata of at least **1440p**, with **2160p/4K preferred**, plus a per-card pixel/detail check. A 4K title, upscaled output or tiny crop in a 4K frame does not establish readable identity evidence. Unknown-resolution sources stay candidates; the inspected 1080p One Piece excerpt is an acquisition-failure example, not eligible training footage under this requirement.
- Automatic labeling must require no user transcription or screening. OCR/catalog/visual/temporal evidence produce auditable proposals; ambiguous or conflicting cards are automatically quarantined or kept unlabeled. Do not guess a label just to increase coverage, nor equate a pseudo-label with independent ground truth.
- Treat encoder choice, training objective, and search policy as separate decisions. ArcFace trains angular embeddings; deployment still uses normalized similarity search. Retain historical baseline results and current-model comparisons and measure held-out identity/game performance before selecting a loss or larger model.
- The retrieval trainer is `training/recognition/train_retrieval.py`; read `docs/RETRIEVAL_TRAINING.md`. `configs/dinov2_arcface_gpu.yaml` (CUDA, LAN GPU machine per `docs/GPU_TRAINING.md`) produced the deployed encoder (`models/card-encoder/`). The earlier Apple-MPS pilot is historical and retired. Keep sampled-gallery validation scores separate from final full-catalog results. Never include held-out identities' references/aliases in training gradients or read test pixels for checkpoint selection. Training must not silently fall back to CPU operators.
- Direction: do not repeat frozen-encoder comparisons. Improve recognition by fine-tuning pretrained backbones with a retrieval objective, not by training from scratch. DINOv2-small/ArcFace is the deployed encoder, not a final choice; DINOv3/ConvNeXt/SigLIP-family candidates require their own availability, input, fine-tuning and deployment evidence. Rebuild gallery embeddings and the bundle after any encoder change; acquired references remain useful regardless of backbone.
- Separate catalog identity, visual family, reference image, derived descriptor, independent labeled query, and physical card instance. Preserve unresolved printing ambiguity; do not force identical visible designs into distinguishable image labels.
- Curate a bounded number of references per identity. Augmentations primarily belong in training; extra gallery templates need evidence and calibration that accounts for reference-count bias. Reserve expensive local/detail/OCR verification for ambiguous shortlists under the nine-card work budget.
- Normalize gallery and query embeddings; reject invalid/zero vectors. Cosine scores are similarities, not probabilities.
- Use a namespaced identity containing game, set, number, language, and printing/art variant when known. Preserve `_p1` and other existing variant IDs.
- Multiple reference images may map to one identity. Compute ambiguity against the next distinct identity, not another template of the same card.
- Include explicit unknown/retry outcomes, calibrated absolute and margin thresholds, and verification/review. Use temporal confirmation only when independent captures and their association are available; it is not required for the default fixed-image cycle.
- Start with exact matrix search for the present catalog. Add approximate search only after measuring its need and recall cost.
- Record encoder hash, preprocessing version, vector dimension/type, normalization, catalog hash, and identity mapping in the index manifest. Rebuild all embeddings after changing the encoder or preprocessing; reject mismatched artifacts.
- Separate training, calibration, and locked test captures by physical card/capture session/source. Check exact and near duplicates. Never put augmentations or neighboring video frames into different splits.
- For new-card generalization tests, hold identities out of encoder training but enroll their reference images at inference. Keep query photos independent of gallery images.
- Include not-enrolled cards, backs, non-cards, glare, sleeves, rotation, overlap, and visually similar variants. Do not force every crop to a known identity.
- Report counts, precision/coverage, unknown false accepts, retrieval recall, and end-to-end latency. Accuracy without dataset provenance and denominators is insufficient.
