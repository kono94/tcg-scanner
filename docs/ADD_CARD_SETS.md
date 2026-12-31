# Adding new card sets

How One Piece and Pokémon sets released after the last sync get into the gallery. New
cards are enrolled, not trained: their reference images are embedded with the deployed
encoder and appended ([RECOGNITION_DESIGN.md](RECOGNITION_DESIGN.md)). Yu-Gi-Oh! has its own
pair of scripts (`sync_yugioh_gallery.py`, `enroll_yugioh_gallery.py`) with the same
embedding contract.

Run everything from the repository root, one step at a time. The syncs resume where they
stopped. Keep a copy of the files named under "Writes" until the checks pass; on APFS
`cp -c` needs no extra space.

## 1. Find missing sets

```bash
.env/bin/python scripts/catalog/check_new_sets.py
```

Takes seconds: it compares the official One Piece series list and the TCGdex set list with
the gallery folders and downloads no cards. A set counts as missing when none of its cards is
enrolled, so new promotion cards of a series that is already there do not show up here; the
syncs find them. `--all` also names Pokémon sets without images at the source.

To confirm a release date, use the [One Piece product pages](https://en.onepiece-cardgame.com/products/),
`https://api.tcgdex.net/v2/en/sets/<id>`, or as a second source
`https://tcgcsv.com/tcgplayer/68/groups` (One Piece) and `/3/groups` (Pokémon).

## 2. Sync One Piece

```bash
.env/bin/python scripts/catalog/sync_onepiece_gallery.py
```

Reads every series of the official list and downloads the missing images. Writes
`manifest.json` and `cards/` in `datasets/sources/catalog/onepiece-en-bandai/`. Reading the 64
series takes 3 to 4 minutes, then about 2 seconds per image with `--workers 1` (default 3).

- After a lost connection the run still ends normally, with the failed images counted as
  `unavailable`. Run it again until that count is gone.
- Leave out `--sets`: it rewrites the manifest with only those series, and later steps read
  the manifest as the whole catalog.
- New cards also appear under *Promotion card* and *Other Product Card*, and booster series
  contain new artworks (`_pN`) of older numbers.
- `CARD_ID` in the script decides which IDs count as cards. A new product prefix has to be
  added there, otherwise its cards are skipped silently. `_rN` reprints are left out.

## 3. Sync Pokémon

The sync reads its saved copy of the card list, so move that copy out of the folder first
(other files inside the folder make the script stop):

```bash
mkdir -p runs/catalog-before-sync
mv datasets/sources/catalog/pokemon-en-tcgdex/{catalog_source,pocket_series_source}.json runs/catalog-before-sync/
.env/bin/python scripts/catalog/sync_pokemon_gallery.py
.env/bin/python scripts/catalog/sync_pokemon_gallery.py --german-names
```

The first run writes `catalog.json`, the manifests and `cards/` in `pokemon-en-tcgdex/`. The
second one only replaces `pokemon-de-tcgdex/cards.json`: a German card is a further version of
the enrolled English one, with the same image and gallery row. Both take 1 to 2 minutes.

- `--max-download-mib` (default 1536) counts all downloads so far, not this run. When the
  output says `cumulative byte budget reached`, run it again with a higher value.
- It stops below 3 GiB of free disk space (`--min-free-gib`).
- "some images failed" is normal for a few cards that TCGdex lists with an image it does not
  serve. They stay `pending`.

## 4. Admit and embed

```bash
.env/bin/python scripts/catalog/enroll_references.py --dry-run
.env/bin/python scripts/catalog/enroll_references.py --report runs/enrollment.json
```

Takes every synced card that has an image and no gallery row; 543 cards took half a minute. Images found by
`fill_pokemon_gallery_gaps.py` are not included. Writes, always by appending:

| Where | What |
| --- | --- |
| `datasets/curated/recognition/gallery/` | image (hard link) and sidecar per card |
| `datasets/curated/recognition/manifest.json`, `exact_reference_aliases.json`, `../curation_manifest.json` | gallery entries, cards with identical image bytes, count |
| `models/card-encoder/<run>/gallery_index.json`, `gallery_embeddings.npy` | references and float32 vectors |
| `models/browser-export/<run>/gallery.json`, `gallery.f16`, `export_report.json` | identities, float16 vectors, hashes |
| `models/browser-export/<run>/fixtures/encoder.json` | expected top hits of the web parity tests, where a new card enters them |

Before writing, it checks all recorded hashes and embeds 64 existing references again; below
a cosine of 0.9999 to the stored vectors it stops. In the output, `self_first` must equal
`new_references`. The report names the closest other card of each new one: values near 1 are
the same artwork under another number and cannot be told apart by the image alone.

`build_reference_manifest.py` and `curate_datasets.py` build a complete new
`datasets/curated` from reviewed inputs. They are not needed to add sets.

## 5. Prices

```bash
.env/bin/python scripts/release/update_prices.py
```

Looks up and checks the product ids of the new cards (`--links-only` repeats just the check) and refreshes all price sources in
`datasets/prices/`. Takes about 4 minutes. Run it after step 4, because it reads the identities from the browser
export. Cardmarket ids of a new One Piece set can appear weeks after TCGplayer's; a later run
adds them. A Pokémon card with a Cardmarket id is not looked up again, so a TCGplayer id that
appears later needs `--refresh-ids`, which looks up every card of all games again.

## 6. Bundle

`link_pokemon_reprints.py` reads the bundle and the bundle build reads its result, so the
bundle is built twice:

```bash
build() { .env/bin/python scripts/release/build_browser_bundle.py \
  --export models/browser-export/gpu-20261017 \
  --encoder-int8 models/browser-export/gpu-20261017/encoder.int8.onnx --fp16 \
  --enrolled models/browser-export/gpu-20261017/enrolled/yugioh.json --prices datasets/prices; }
build
.env/bin/python scripts/catalog/link_pokemon_reprints.py
build
.env/bin/python scripts/release/build_ref_thumbnails.py
```

## 7. Test and version

```bash
.env/bin/python -m unittest discover -s tests
cd web && npm run typecheck && npm test && npm run e2e && cd ..
.env/bin/dvc add datasets/sources/catalog datasets/curated datasets/prices datasets/reference-thumbnails \
  models/card-encoder/dinov2-arcface-gpu-20261017 models/browser-export/gpu-20261017 web/public/bundle
.env/bin/dvc push
```

`web/tests/gallery.test.ts` contains the number of gallery rows of the export. Commit the
`.dvc` files; deployment is described in [deploy/README.md](../deploy/README.md).

Enrolling makes a card searchable. It does not show how well real photos of the new set are
recognized; that needs reviewed captures.
