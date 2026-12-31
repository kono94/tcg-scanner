# Scripts

Command-line tools grouped by pipeline stage. Run them from the repository root with the
project environment, for example `.env/bin/python scripts/release/update_prices.py --help`.

| Stage | Script | Does |
| --- | --- | --- |
| `catalog/` | `sync_pokemon_gallery.py` | resumable TCGdex English Pokémon catalog + images → `datasets/sources/catalog/pokemon-en-tcgdex`; `--german-names` refreshes the German card list |
| | `fill_pokemon_gallery_gaps.py` | exact-match pokemontcg.io images for TCGdex gaps |
| | `sync_onepiece_gallery.py`, `sync_onepiece_ja_gallery.py` | official Bandai English/Japanese card lists |
| | `sync_yugioh_gallery.py` | resumable YGOPRODeck English Yu-Gi-Oh! catalog (one record per artwork, TCG printings) + images → `datasets/sources/catalog/yugioh-en-ygoprodeck` |
| | `enroll_yugioh_gallery.py` | Yu-Gi-Oh! artworks into `datasets/curated` (references, printings, set prices) + fp32 embeddings for the bundle (`--enrolled`) |
| | `check_new_sets.py` | lists One Piece and Pokémon sets that are out but not enrolled (seconds, lists only); start of [ADD_CARD_SETS.md](../docs/ADD_CARD_SETS.md) |
| | `link_pokemon_reprints.py` | groups Pokémon cards that share one artwork across sets, with the printed totals of their sets → `datasets/curated/recognition/pokemon_reprints.json` (read by the bundle build) |
| | `acquire_game_logos.py` | pinned official game logos for the game picker → `datasets/sources/catalog/game-logos` (bundled, not in git) |
| | `acquire_card_backs.py` | pinned card-back references → `datasets/curated/recognition/backs` |
| | `enroll_references.py` | newly synced One Piece/Pokémon references into `datasets/curated`, embedded with the deployed encoder and appended to its gallery index and browser export; procedure in [docs/ADD_CARD_SETS.md](../docs/ADD_CARD_SETS.md) |
| `video/` | `mine_video_frames.py` | sharp, diverse frames from a local video excerpt |
| | `collect_video_frames.py` | validates mined-frame manifests into localization inputs |
| | `extract_detected_cards.py` | perspective crops of each detected card (corner detector) |
| `curation/` | `propose_card_labels.py` | OCR/catalog identity proposals (Tesseract) |
| | `propose_crop_review_batch.py`, `verify_card_geometry.py` | local-feature reference proposals and contact sheets for visual review |
| | `zero_shot_retrieval.py` | embeds a synced catalog with the deployed encoder and ranks detector crops against it (transfer checks) |
| | `build_reference_manifest.py` | one hashed reference manifest from the catalog sources |
| | `curate_datasets.py` | copies reviewed references/queries into `datasets/curated` |
| `detection/` | `generate_detection_scenes.py` | synthetic scenes with exact corners (renderer v4 by default) |
| | `real_corner_labels.py` | real-frame corner proposals, review sheets and labels |
| | `build_corner_dataset.py` | YOLO-pose dataset from synthetic scenes + reviewed real corners |
| | `evaluate_corners_real.py`, `compare_detectors_real.py`, `review_real_detections.py` | detector evaluation on real frames |
| | `make_scene_replay.py` | synthetic camera-mock video for the web e2e tests |
| `release/` | `export_browser_models.py` | ONNX export + parity fixtures → `models/browser-export/` |
| | `build_printing_reader.py` | set-code and edition reader → `models/printing-reader/` |
| | `build_stamp_reader.py` | 1st Edition stamp of old Pokémon cards → `models/printing-reader/pokemon-stamp.json` |
| | `build_reverse_readers.py` | Pokémon reverse holos: export of `training/recognition/train_set_logo.py` and `train_foil_pattern.py` runs → `models/printing-reader/set-logo.*`, `foil-pattern.*` |
| | `evaluate_printing.py` | that reader on the labelled phone captures: correct / wrong / open, and the missing-printing trap |
| | `build_browser_bundle.py` | content-versioned bundle → `web/public/bundle` |
| | `evaluate_card_backs.py` | card-back rows against real fronts and held-out backs |
| | `compare_model_precisions.py` | fp16 encoder/detector copies and fp32/fp16/int8 parity on real data |
| | `update_prices.py` | product ids and price sources for the bundle → `datasets/prices/` |
| | `backfill_price_history.py` | one-off: weekly TCGplayer prices since February 2024 → `datasets/prices/archive/` |
| | `build_ref_thumbnails.py` | deploy thumbnails → `datasets/reference-thumbnails` |
| `maintenance/` | `relayout_2026_10.py` | one-off move of versioned data out of `runs/` (also for the GPU PC mirror) |

How the stages fit together: [datasets/README.md](../datasets/README.md),
[docs/VIDEO_MINING.md](../docs/VIDEO_MINING.md) and [docs/GPU_TRAINING.md](../docs/GPU_TRAINING.md).
