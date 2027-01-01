# Optional OCR fast pass and identity evidence

Latest direction, 2026-10-15: **similarity search handles the normal case**. OCR is an optional fast pass when crop quality is exceptional, and selective evidence for ambiguous shortlists. It must not become a required recognition stage or a slow retry loop ahead of retrieval. This shared pipeline uses catalog-specific identity rules; no user transcription or manual dataset labeling is required.

```text
capture → detect physical cards → source-resolution crop/rectification + quality
  → ordinary usable crop: encoder → similarity shortlist → selective verification
  → exceptionally clear crop: optional bounded OCR/code shortcut
      → unique supported code: catalog candidate
      → absent/ambiguous text or exhausted budget: similarity path immediately
  → insufficient/conflicting evidence: unresolved, never a forced exact label
```

We do not need to know the printed ID's location in advance: a text detector proposes regions; recognition supplies strings and confidence; syntax and catalog lookup find plausible ID evidence. Keep the bounding polygons/boxes and crop/source transforms with every token. An OCR result anywhere on a card is not necessarily its ID: attack damage, HP, copyright years, set totals and explanatory text also contain numbers.

PaddleOCR with text detection/oriented regions is a sensible backend to benchmark as a general reader; only the Yu-Gi-Oh! printing reader below uses its models. Tesseract is available locally with English/OSD/numeric models; Japanese recognition is not currently available, although Latin printed codes may still be readable. Record the backend, language/model/version, region confidence and source pixel size. OCR improvements cannot restore characters that glare, blur or low source resolution has erased.

## Yu-Gi-Oh! printing reader (implemented)

`training/recognition/printing.py` defines the contract `yugioh-printing-v3`, `training/recognition/print_line.py` finds the
line to read; `web/src/recognition/printing.ts` and `print-line.ts` are the browser version. It runs after the artwork match and only answers which known printing this is:

1. The part of the card from the lower artwork to the text box is cut from the full-resolution image, and the line with code and
   edition is looked for in two ways. A text detector (PP-OCRv6 tiny, 1 MB) marks all text in one pass; short texts on the right
   are read first. While the code is open, the gaps between picture frame and text box are read: two long edges with nothing
   between them in the middle of the card, which also shows faint print's place and the tilt. A nearly accepted code is read again
   closely around its strip. More strips must show the code than a complete different one, because a strip that cuts a code in half can fit another.
2. A small text recognizer (PP-OCRv6) scores every way the matched artworks' set codes are printed (English,
   German and the older region letters), and also reads freely.
3. A code counts only with a clear lead over the next printing, and only when the free reading is not much
   better. Otherwise the code stays open; the nearest code is never assigned.
4. The edition is read at the left end of the code's line. "Unlimited" (nothing printed) needs a readable code on a line where a
   card with right corners has it, no trace of an edition, and no text detected at that place; otherwise the edition stays open.
5. A close-up photo is read with the card's corners found at several sizes. The code must be readable, otherwise the photo changes
   nothing; the edition needs two readings that agree.

Evidence (2027-01-01, 32 phone captures of 4-pocket pages, one person's cards, labels read by AI from the crops):
Python and the browser each read 92 of 103 set codes and 97 of 107 editions, the rest stay open, none is wrong; with the true printing removed
from the candidates, 0 of 103 are accepted. Rules were adjusted after looking at all of these cards, so this is
development evidence, not an independent accuracy. With corners shifted by up to 2 % and 5 % of the card's width (one random shift each), 0 of 206
codes and 0 of 214 editions were wrong. Averaging several blurred images did not help; keeping the best single reading did.

Single cards held in the hand, tilted under the phone's light (21 views of 2027-01-01, one person, no labels; checked by eye):
Python reads 15 codes. The others are blurred, dark or badly outlined.

Cost: 6 strips per card on average, at most about 20. In desktop Chrome limited to one thread, as the app does on iPhones, 11 cards took
0.5 s in the median and 2.2 s at most; the text detector takes about as long as one strip.
On one iPhone (14 readings of 2027-01-01, times from the uploads, first reading after the start left out): 0.4 to 3.5 s, 1.9 s in the median;
the slow ones are mostly cards whose code is not found at once or cannot be read.

Finding the line on its own: the detector alone led to 79 of the 103 codes (it misses faint print), the gaps alone to 90.
On catalog images with a code printed on them, tilted, blurred and compressed (synthetic, 24 per layout), both read nearly all codes of effect, spell, trap, fusion, ritual,
synchro, Xyz, Link and token cards, none wrong; on Link cards the arrows keep about a third of the editions open, and 1 of 80 was wrong before detected text ruled out
"Unlimited". Pendulum cards have their code at the bottom left, which is not read.

Merging images, photos of Xyz, Link and other newer layouts, 9-pocket pages and cards in other languages are untested or unsupported.

## Pokémon 1st Edition stamp (`pokemon-stamp-v1`)

Implemented in `web/src/recognition/stamp.ts`; measured and explained in `training/recognition/stamp.py`. Only the ten English
sets from Base Set to Neo Destiny (and their German versions) have the stamp: left below the artwork on Pokémon, bottom left on
Trainers, top right on Energy. `scripts/release/build_stamp_reader.py` takes the stamp's image from the catalog references, which
show it themselves, and lists where each card carries it. 908 of 940 cards are listed; the others (mostly dark cards) stay open.

The place is compared with the stamp by normalised correlation: 0.82 or more is a 1st Edition. 0.6 or less rules it out, but only
on an evenly lit place without glare. Everything else stays open. Batch mode reads the stored display crop.

A card that is framed wrongly shows the place next to the stamp instead, so an absent stamp counts only when the yellow border
beside it has its usual width, and cards that reach the edge of the image are not read at all.

Evidence: on **one video** of a Team Rocket 1st Edition set in toploaders (195 views at about 190-450 px) the stamp was found 79
times and left open on nearly all other views; the only two views read as Unlimited show no stamp. Without the border check 11 views of
stamped cards were read as Unlimited. On **simulated** references (150-430 px, blurred, dimmed, compressed) no stamp was taken for
its absence without glare; covered by glare, about one in several hundred was. There is no German reference, so the German stamp
is assumed to look the same. No phone photo of a stamped card has been tested.

## Pokémon collector number (`pokemon-number-v1`)

759 groups of Pokémon cards share one picture across sets (Base Set / Base Set 2 / Legendary Collection / XY Evolutions, 151 / Prismatic
Evolutions); in 191 of them the versions differ in price by at least 3 times and €20. The picture match then often picks the wrong
set. `training/recognition/collector_number.py` (browser: `web/src/recognition/collector-number.ts`) reads the number with the text
model of the Yu-Gi-Oh! reader, **only for cards in such a group** and only among the numbers of that group. A number counts when it is
nearly as likely as the best free reading and clearly ahead of the next one, so a digit may look wrong as long as no other number of the group fits; it then settles the set, also against the picture's best
hit, and marks the named card cannot have (stamp, foil pattern) are dropped. Printed totals come from TCGdex (`printed_totals`
in `pokemon_reprints.json`). Promos and special numberings (H1, TG01) are not read. About 0.3 s per card in desktop Chrome.

| Test | Read | Wrong |
| --- | --- | --- |
| Reference scans of 260 cards from all sets | 260 | 0 |
| The same shrunk to 350 px card width, blurred, JPEG | 225 | 0 |
| Phone photos, October 2026: the 6 cards with a reprinted picture | 6 | 0 (the picture match had the wrong set on 4) |
| Phone photos, 200 other matched cards against numbers of cards with the same name | 127 | 1 (121/197 read as 122/197, a neighbour in the same set) |
| 190 phone photos against the numbers of a random group, the true version missing | 0 | 0 |
| Old cards cut out of binder videos, about 360 px, compressed | 2 of 125 | 0 |

The card has to be large and sharp: of the phone cards 230 to 260 px wide about one in ten was read, at 260 to 300 px about two in three. Old cards, whose number is
smaller, were only tested as scans and in video, not on phone photos. The four corrected cards are three different cards, all modern.

## Pokémon reverse holos (`pokemon-set-logo-v1`, `pokemon-foil-pattern-v1`)

Foil looks different under every light, so a general "does it shine" test does not transfer: trained on all footage but one
channel, it was right on about 77 % of that channel's cards. Two marks do not depend on the light and are read instead:

- **Set logo** (`training/recognition/set_logo.py`): every reverse holo from EX Team Rocket Returns to EX Power Keepers has the
  set's logo printed over the lower right of the artwork. Energies carry it elsewhere and are not read.
- **Foil pattern** (`training/recognition/foil_pattern.py`): Legendary Collection reverse holos are covered by a firework pattern,
  the border included. It also settles the set when the picture looks most like the same one in Base Set 2, Jungle, Fossil or Team Rocket,
  because those sets had no reverse holos. XY Evolutions had some and reuses 27 of the pictures: it stays possible, since no such card was
  available to test. The more valuable Legendary Collection version is then shown as the potential price, unless the picture itself matched it best.

Each is a small network (0.4 MB; about 30 ms for the logo and 100 ms for the pattern in desktop Chrome) that answers yes, no or open. "No" hides the price of the reverse holo, so
it needs a probability of 0.03 or less and speaks only about the sets the reader knows. Blur, glare and wrong frames are meant to stay open.

Evidence, on YouTube channels left out of training (views, not separate cards; sources in
[POKEMON_FINISH.md](research/POKEMON_FINISH.md)):

| Reader | Reverse holos found | Wrongly ruled out | Other cards ruled out | False reverse holos |
| --- | --- | --- | --- | --- |
| Set logo | 84 of 126 | 1 (very blurred) | 112 of 197 | 0 |
| Foil pattern | 21 of 42 | 0 | 319 of 418 | 0 |

By situation: Neo cards in binder pockets with glare 0 false of 159, cards in toploaders 0 false of 247. The networks in the app are trained on all
sources afterwards and have no independent score of their own. Not tested: phone photos, German cards, XY Evolutions reverse holos (same
pictures as Legendary Collection). The corner detector often misses hand-held Legendary Collection reverse holos or frames them
inside their foil border; such cards are never read at all.

**What did not work** (not in the app, finish stays open): a network of the same kind for Expedition, Aquapolis and Skyridge, trained on
Aquapolis and tested on a Skyridge binder of another channel, found 32 to 34 of 55 to 57 reverse holos but called 8 to 10 of about 90 other cards
reverse holo, nearly all of them holos (two labels were wrong and are corrected), also with the picture covered. For EX Ruby & Sapphire to FireRed & LeafGreen it found none of the
6 reverse holos of other channels with confidence. More footage of those sets, from several channels, is needed.

## Identity rules

| Game | Observed tokens | Required caution |
| --- | --- | --- |
| One Piece | `OP01-001`, `ST01-001`, `EB01-001`, `PRB01-001`, `P-001` | Printed base code may be shared by alternate artwork/printings. `_p1` is a gallery variant identifier, not a code OCR can invent from the printed base number. |
| Pokémon | Collector fraction such as `001/198`, `TG01/TG30`, set code/symbol, language and visible name | Collector fraction alone can recur across sets; foil/reverse/edition may not be resolved by the same digital front. Bare numerals are insufficient. |
| Yu-Gi-Oh! | Eight-digit passcode, printing set code, language/edition markings | Passcode identifies the underlying card; exact printing needs additional evidence. One passcode can have many artworks/sets/rarities. |
| Magic/sports, later | Game-specific identifiers and visual/categorical evidence | Keep extension points; do not claim these games are supported without catalog adapters and independent evaluation. |

Preserve raw observed strings. Whitespace/case normalization may be explicit, but no silent O/0 substitutions, missing-digit completion or fuzzy nearest-code assignment. A valid code absent from the enrolled catalog stays unresolved/not-enrolled; it must not be replaced with a visually similar enrolled card. If two plausible codes disagree, try another available clear view or stronger OCR automatically, then quarantine if still unresolved.

Direct resolution means a candidate at a declared catalog granularity, not proof of a genuine physical card or every finish/printing. A source image can be a proxy or a broadcast graphic. Keep identity, printing, physical instance, reference and evidence provenance separate.

A user's preferred card language is a display/pricing fallback only; it cannot
supply missing OCR evidence or label training data. Keep observed language unknown
when unreadable, label the assumption, and let clear observed language override
the preference. See [candidate/value policy](MATCH_AND_VALUE_POLICY.md).

## Fallback and data labels

Visual retrieval normally supplies the shortlist and can disambiguate artwork variants. Exact cosine search with a shared frozen encoder is the initial baseline; score and distinct-identity margin require calibration and are not probabilities. A selective OCR/detail pass can verify ambiguous candidates. Code/visual conflict is an uncertainty signal, not a reason to choose whichever score is larger. Skip the OCR shortcut when quality is insufficient; calibrate eligibility and a strict work budget from real crops rather than inventing universal thresholds.

Offline label proposals can combine readable code, catalog constraints, visual agreement and independent nearby views of the same physical card. Short-range propagation must stop at cuts, swaps or ambiguous occlusion. Stronger vision/LLM teachers can adjudicate candidates; their output remains auditable pseudo-label evidence. Low-evidence frames can still support generic card detection or unlabeled/self-supervised training.

Acquisition prefers 2160p/4K with a hard minimum 1440p available source format. Also retain crop dimensions/pixels-per-card, blur/glare and readable-detail signals: nominal video resolution alone does not guarantee correct IDs. Keep original videos/creator/session groups together across splits; adjacent frames and reuploads cannot provide independent validation.

## Current implementation boundary

`ocr_identity.py` / `scripts/curation/propose_card_labels.py` implement offline whole-card
Tesseract regions, bounded PSM 7 retries on observed ID-like regions, catalog lookup
and 0/180-degree orientation candidates. The retired frozen-MobileNet fallback was
removed. `identity_evidence.py` separately checks proposed visual/OCR agreement,
shared-token ambiguity and conflicts. PaddleOCR remains unimplemented. The browser
uses DINOv2/ArcFace similarity retrieval; this offline OCR tool is not its scheduler.

Evidence: region retries on 24 original One Piece reference fixtures produced seven exact high-confidence code reads, with four unique catalog candidates, two alternate-art ambiguities and one conflict. On 16 actual source-resolution GroundingDINO crop proposals, OCR resolved zero catalog identities. The observed Japanese Pokémon fraction `048/063` could not resolve against the English catalog. Preserve these failures rather than inferring that larger crops guarantee readable IDs. The browser now uses the fine-tuned retrieval encoder; no calibrated real-video exact-label accuracy or universal encoder performance has been established.
