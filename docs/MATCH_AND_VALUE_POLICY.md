# Match uncertainty, preferred language and value ranges

Status (2026-10-19): implemented in the app. Artwork-family matching and margins
(`web/src/recognition/policy.ts`), preferred language (EN/DE), plausible-versions value
ranges and the `Check variant` cue (`web/src/recognition/value.ts`) are live; thresholds
are uncalibrated. Parts of this page beyond those files remain direction.

## Language preference and candidate identity

Settings include **Preferred card language**, separately from interface language,
currency and market. Clear observed language overrides that preference. When
language is unknown, prefer a compatible candidate in the selected language for
ordering, metadata and a provisional estimate, labeled **English assumed** (or
the selected language). Do not label the fallback **English detected**.

Preserve compatible candidates in other languages and their value implications.
Do not filter them out before retrieval or hide a valuable alternative. If the
preferred language has no compatible entry or quote, show unavailable rather than
substituting another physical printing silently. A preference must not increase
recognition confidence, confirm an exact ID or become a training label.

Keep physical instance, underlying card, artwork, catalog printing, language,
finish and condition separate. Catalog adapters must establish cross-language
and printing-family relationships explicitly; a shared character name or base
code alone does not establish the same artwork. Preserve the candidate IDs,
supporting evidence, unresolved attributes and exclusion reasons. A raw top-K
list is a proposal, not automatically the plausible candidate set. Cosine
similarities are not probabilities. Price must not make a weak match credible.

Suggested fields: `observed_language`, `language_evidence_status`,
`preferred_language`, `effective_display_language`, `language_assumed`,
`preferred_candidate`, `plausible_candidates`, `unresolved_attributes`, and
`resolution_provenance`. Save assumed results as provisional. An explicit user
selection records user confirmation separately from observed evidence. Changing
preferences must not overwrite confirmed evidence or create another copy.

Implemented valuation rule (2026-10-17): an assumed language makes a value
provisional only when the card's language versions are priced differently (or one is
unpriced). A German Pokémon card has the same quote as its English version (one
Cardmarket product covers all languages), so language is not currently a value factor,
and such cards count as confirmed value. Condition is out of scope.

## Price flow

The same for all games; only the version step differs. Orange: the user is asked.

```mermaid
flowchart TD
  photo[Photo: find and cut out every card] -->|back| back[Counted, no price]
  photo -->|front| match{Clear match with one card?}
  match -->|no| pick[User: pick, search or decide later]
  match -->|yes| versions
  pick --> versions
  subgraph versions[Possible versions]
    pokemon["Pokémon: picture gives card and set. The collector number (reprinted pictures only), the 1st Edition stamp and the reverse holos of later EX sets and Legendary Collection are read. Open: finish of other sets, unreadable marks and numbers"]
    yugioh["Yu-Gi-Oh!: picture gives the artwork. Set code, language and edition are read. Open: unreadable parts, several rarities of one code"]
    onepiece["One Piece: picture gives number and art version. Open: foil of a few cards"]
  end
  versions --> price["Price of every possible version: Cardmarket, else TCGplayer ≈, else YGOPRODeck ≈ (Yu-Gi-Oh!), else unknown"]
  price --> two[Likely price and highest possible price]
  two --> more{"Does an open line change the price by 5 or more?"}
  more -->|yes| check["User: answer the questions, keep it open, or close-up of a saved card (Yu-Gi-Oh!)"]
  more -->|no| done[Price shown and saved]
  check --> done
  classDef user fill:#fde6d8,stroke:#b9480f,color:#171614
  class pick,check user
```

A set code read on the card can also settle an unclear Yu-Gi-Oh! match without asking.

## Likely and potential price

Every match has two values (`summarizeValue` in `web/src/recognition/value.ts`):

- **Likely:** the version the evidence supports. With the printing open it is the cheapest one, with only
  the finish open the quote's default finish; both are marked as assumed.
- **Potential:** the most expensive version not ruled out, shown as "Up to €80 if 1st Edition".

The opposite is shown too: a valuable price that assumes a finish says "Only €12 if Reverse holo" while a far
cheaper one is still open (`drop`, same limit as the check cue).

**What is asked:** after a scan the open facts (set code, language, rarity, edition or version) are lines of the card.
One is asked only if its answer can change the price by at least 5 (€ or $, `askGap` in `web/src/recognition/value.ts`),
given the answers so far. Below that the cheaper version is assumed and says so; the user can change it. The same limit
decides which saved cards "need a check". It is a product choice, not measured. A set or rarity
without a known price may be cheap, so a valuable one beside it is still asked.

A version is ruled out only by the user's choice or by a reliable reading. Something unreadable stays possible,
so a valuable version is never dropped silently. The review shows the cards with the highest potential first.

- **Finish and edition** (Normal, Holo, Reverse holo, Unlimited, 1st Edition, ...) are prices of one catalog
  card, not separate cards. TCGplayer lists them; Cardmarket does not name them. 1st Edition is
  never the assumed finish while another one is priced.
- **Same-artwork Pokémon reprints** (for example Jungle and Base Set 2) stay possible for a match while their own score
  is within 0.1 of the best (`REPRINT_GAP`, uncalibrated). The groups come from
  `scripts/catalog/link_pokemon_reprints.py`. The collector number read on the card settles which one it is
  ([OCR_IDENTITY.md](OCR_IDENTITY.md)); unread, they stay possible.
- **The 1st Edition stamp of Pokémon cards** (Base Set to Neo Destiny only) is read from the image (`docs/OCR_IDENTITY.md`).
  Found, it also rules out same-artwork sets that never had one, such as Base Set 2. Not there on a clearly visible
  place, it rules out the 1st Edition; Shadowless stays open. With glare or blur the edition stays open.
- **Yu-Gi-Oh! set code and edition** are read from the card (`docs/OCR_IDENTITY.md`). A German code stands for the
  English printing with the same set and number. Cardmarket has one price for all languages; a converted price is the
  US price of the English card. The app says which of the two it shows, and when a read edition has no price of its own.
- Foil is not recognized, and Pokémon and One Piece print marks are not read. They stay open and are covered by the potential price.

Quote basis per market:

- **EUR:** Cardmarket's 30-day average, else its trend price, else the same values of the
  foil product line. Yu-Gi-Oh! does not use the foil columns: Cardmarket does not say what they stand for there.
  1st Edition, Shadowless and Limited prices are converted from TCGplayer.
- **USD:** TCGplayer's market price of the first priced finish in the order Normal, Holofoil,
  Foil, Unlimited, Unlimited Holofoil, Reverse Holofoil, Limited, then the 1st Editions, so a 1st Edition
  price is assumed only when nothing else is priced. Yu-Gi-Oh! printings missing there use YGOPRODeck.
- A market without its own price shows the other one converted at the day's ECB rate, marked ≈.
- Details show the 7-day average against the 30-day price and the price history. A history
  line never mixes markets, sources or converted prices. It uses the selected market once that
  has 8 prices, otherwise the fuller one, and names the market it shows.
- Tapping the value of the collection, a binder or a page shows its history: the cards counted in
  that value now (every copy, not the cards owned back then) at their own past prices. It uses the
  market that holds the history of most of the value. Cards without prices there are converted at
  today's rate, so this line can mix sources. It starts once half of the value has a price. A card
  first priced later counts at its first known price until then, and a gap keeps the last price, so
  the line moves with prices only, never because a price is missing. The note below it says how many
  cards start later and when another market is shown.

## Value presentation

Every card has a persistent value-status indicator. Selected-card details and
page review always expose a range or **Value unknown**:

- **Preferred estimate:** price/range for the preferred compatible interpretation,
  with language, finish and condition assumptions visible.
- **Plausible versions range:** an envelope across all supported compatible
  language/printing/finish candidates, including versions not distinguishable in
  the image. Keep it available even when one interpretation is preferred.
- **Coverage/context:** priced versus plausible candidate count, source/market,
  currency, condition/finish basis, quote basis and update time.

The versions range is not a confidence interval, guaranteed sale price or expected
value. Do not probability-weight prices using cosine scores. Do not combine
currencies, raw and graded cards, or incompatible conditions/quote bases into an
unlabeled range. Any currency conversion records its own rate/source/time.
Graded alternatives stay separate unless physical grading is established.

Missing prices are unknown, never zero. Partial coverage shows **Range incomplete**;
an unpriced plausible candidate prevents claiming a known upper bound. Stale,
missing or failed lookups remain visible without endless waits. One supported
version still shows its available estimate/range and resolution status.

Keep price retrieval behind a replaceable service, independent of recognition.
Tag quotes with physical instance, capture/candidate revision and provenance so
late responses cannot reprice another card or an obsolete candidate set.

## Valuable-variant review and single-card investigation

Show **Check variant** when a supported compatible alternative could materially
change the value and language, edition, stamp or finish remains unresolved.
The limit is `askGap` (above); its default needs evaluation. Use all plausible candidates, not just the preferred-language
estimate. A weak unrelated expensive search hit must not trigger the cue.
Unknown quotes produce **Variant unpriced**, not a fabricated high-value claim.

Explain which alternative causes the cue and the distinguishing detail. Offer
**Inspect this card** for a closer single-card capture of the language, code,
stamp or foil detail. Preserve the rest of the binder page and update that same
physical instance; never count a rescan as an additional copy or automatically
assign a definitive condition/grade.

Keep corner brackets and compact instance badges. Every instance has a small,
non-color-only value/review indicator; do not cover nine card faces with nine
range labels. Details/review expose the full range and assumptions. Price and
recognition progress are separate: recognition must not keep spinning for prices.
Page totals separate confirmed values, provisional ranges and unpriced cards;
a provisional upper bound is not the collection's confirmed value.

Illustrative UI labels, not actual market quotes:

```text
Artwork matched · English assumed · Finish unconfirmed
Preferred estimate: €6–€12
Plausible versions: €6–€180 · 3 of 4 versions priced
Check variant · Range incomplete
[Inspect this card]
```

## Card backs (implemented in the browser scanner, 2026-10-17)

Binder pages often show a card face down. Backs are enrolled as special gallery
rows (`back:pokemon`, `back:onepiece`, `back:yugioh`; catalog `kind: 'back'`, own family, no
price), so the normal similarity search recognizes them:

- Best hit is a back with score ≥ 0.65 and a margin ≥ 0.10 to the best real
  card: the instance becomes **Card back** (session state `back`). Uncalibrated
  defaults (`DEFAULT_BACK_THRESHOLDS`, chosen from
  `scripts/release/evaluate_card_backs.py`; see `web/README.md`).
- A weaker back hit is never turned into a card match: it stays
  `match-unclear`/`not-found` (needs attention). A back close behind a card hit
  counts as the competitor for the card margin.
- A back is terminal and settled, but it is not a card: it is not priced, not
  reviewed or listed in the check flow, not counted as ready or needs-attention,
  does not make a page partial, and is **not saved** to the collection (so it
  never enters collection counts or totals). Page counts show it separately,
  e.g. `7 ready · 2 backs`; the overlay badge is a small `Back` pill.
- Backs are never offered as candidates, manual-search results or user choices.
  The user can still correct a misread back to a card by picking a front.
- Not covered: Japanese/Asian Pokémon backs, One Piece DON!! backs, the Japanese Yu-Gi-Oh! OCG back, empty
  pockets and other non-cards (these stay unresolved as before).

## Artwork matches with open printings (Yu-Gi-Oh!, 2026-10-21)

Yu-Gi-Oh! references are one image per artwork, while a card is printed in many sets and
rarities that look nearly identical. Gallery rows are artworks (catalog `kind: 'artwork'`, no
price); the card's printings (set code × rarity) are catalog-only entries in the same family.

- A match shows the artwork and lists every printing as a plausible version; `printing` stays
  unresolved. The preferred estimate is empty (the artwork has no price), so the value is the
  plausible-versions range. The user is asked when a printing is worth at least the question limit
  (5) more than the cheapest priced one. Cards whose printings cost about the same get no question.
- Answering set code and rarity (or the printing picker of a saved card) confirms one printing; that
  printing is then the exact version and is priced alone.
- YGOPRODeck does not map alternate artworks to set codes, so a card's printings belong to all of
  its artworks. Zero or missing set prices are unknown.
- The game picker limits search to the selected games' rows, so cards of an unselected game never
  match; with no selected game present, a crop ends as `not-found`/`match-unclear`.

## Acceptance and evaluation

- Unknown language plus English preference: English is assumed; a compatible
  Japanese higher-value alternative stays visible and can trigger review.
- Readable Japanese plus English preference: Japanese stays selected.
- Unresolved stamp/finish: show the supported range and identifying detail,
  without inventing an exact printing.
- Unrelated expensive top-K hit: exclude it from plausible versions and the cue.
- Unpriced plausible variant: incomplete range, unknown upper bound, never zero.
- Delayed/stale/missing prices: other cards finish and quote coverage stays visible.
- Closer capture, preference change or late quote: preserve physical-copy counts,
  confirmed evidence and candidate/capture revisions.

Report artwork-family recognition separately from exact language/printing
resolution, fallback usage, price coverage and review-cue precision/coverage.
Preference-assisted presentation does not improve measured exact-ID accuracy.

## Which shop product a card is

The product id decides the price, so ids from card databases are checked, never copied. Until 2026-12-31 they were copied from TCGdex
(Pokémon) and dotgg (One Piece); about 1,000 Pokémon cards had the price of another card with the same name.

- **Pokémon** (`scripts/release/pokemon_products.py`): the Cardmarket product has the card's name and attacks, and its id lies between the
  products of the neighbouring card numbers, because ids rise with the number inside a set. Promo sets do not follow this order.
- **One Piece** (`scripts/release/onepiece_products.py`): the release in Bandai's card list belongs to one Cardmarket set; versions of a code
  pair up in order. A pack's set is accepted when every card in it fits the American price.
- **Yu-Gi-Oh!**: matched by set contents (`match_yugioh_cardmarket`); a product claimed by two printings is dropped.
- Pokémon cards still open take the product of `reported-links.json`; if it reports nothing, the listed product holds unless the markets
  contradict each other.
- One product never serves two cards. American prices can cast doubt on a product, they do not pick a Pokémon product.
- `datasets/prices/product-ids.json` keeps the databases' ids in `listed`, the checked ones in `products` and the open ones in `unsure`.
  `manual-links.json` (identity -> product) holds the ones a person looked up; they win.

A card in `unsure` shows the range of both markets and does not count as confirmed value; without a second price it is marked as not
confirmed. The range also appears when the American price is more than 10 times higher. A far lower one does not question a confirmed
Cardmarket product: rare cards can have an American "market price" from a single odd sale (Scizor ex: $0.53, cheapest offer $250).

Evidence (2026-12-31): 1,079 corrections were published by others (TCGdex issue 2517, products from CardTrader). Matched without them, 884 of
these cards got a certain product here and 882 of them the same one. The user then looked up 25 valuable open cards: 13 of them are in the
published list, all with the same product, and for 7 more Pokémon cards it rightly reports no mistake. Since then the list
(`datasets/prices/reported-links.json`) settles cards that are open after matching and overrules the match, so it is no longer an independent
test. Open are 51 Pokémon and 241 One Piece cards.
