# Finish of Pokémon cards: footage and labels (2026-12-31)

Which finish a card has (normal, holo, reverse holo) decides its price on about 640 English cards (another finish at
least €20 and 3 times the cheapest). Catalog images do not show the finish, so the labels come from footage of real cards.

## Sources

Stills taken directly from public YouTube videos at up to 2160p, plus the own phone captures of October 2026. Only the cards
cut out by the corner detector are kept (`datasets/curated/finish/cards`, 400 x 559 JPEG). **Reuse rights are unknown** for all
videos. eBay and Cardmarket were not used: both forbid collecting their images automatically.

| Video | Channel | Shows | Situation |
| --- | --- | --- | --- |
| `tL0cVyZfRd0` | Grim Collects | Legendary Collection master set, normal left, reverse holo right | binder page |
| `2koWR4jt6ME` | Grim Collects | Aquapolis, same arrangement | binder page |
| `HXjr9VfipOc` | Grim Collects | EX era, same arrangement | binder page |
| `1Nnt7Fs_eqo` | Grim Collects | Team Rocket Returns to Dragon Frontiers, mostly without logo | in hand |
| `J68oeiXBKrA` | TCA Gaming | Skyridge, all three finishes | binder page |
| `ZjwamaNC8Mw` | TeamPokeColors | reverse holos of many sets | in hand |
| `chAQt9FVhEc` | Pokemon Holo | stamped cards, the logos of all ten later EX sets | binder page |
| `qoSCfjtrGRA`, `syIvhJoyk-Y` | TheCatsMeowth | Team Rocket Returns, Dragon Frontiers | binder page |
| `5eAgvBh3Mlc`, `K5gWyixNg6Q` | Avery Beckett | Ruby & Sapphire, Sandstorm holos | in hand |
| `iedVscFIWYw` | PokemonMaster556 | Legendary Collection reverse holos | in hand |
| `GUdq-X7CrnA` | Christen Thykjaer | Legendary Collection reverse holos, strong glare | sleeve or toploader, in hand |
| `PGoQqy7LUXE` | PrimetimePokemon | Legendary Collection reverse holos in dull light | sleeve, in hand |
| `-JYWLJ66Uvo` | johtogiraffe | Neo Genesis, holo and normal, pocket glare | binder page |
| `jjeK6bGEroA`, `1wSFcRRn5Y0` | Poké Maniac Frank | Team Rocket (holo and normal side by side), Jungle | toploader |
| `1iREJpnVuAI` | Trainer Dell | mixed holos | binder page |

## Labels

- **Grim Collects binders:** by place on the page (normal left, reverse holo right). A few are wrong where a page differs.
- **Everything else:** by eye on contact sheets by the AI, by visible foil or the printed set logo. Unclear cards were left out.
- `logo` says whether the set logo is visible in the artwork's lower right corner; energies are left out because they carry
  it further down.

The foil of Legendary Collection hides the set: many of its reverse holos are matched to the same picture in another set, and `card` holds
that match, not the true set. `train_foil_pattern.py` therefore goes by video.

Views of one card repeat, and several videos belong to one channel. Every test therefore leaves out **whole channels**.

## Missing

Reverse holos of XY Evolutions (same pictures as Legendary Collection), and of Expedition to Skyridge and EX Ruby & Sapphire to
FireRed & LeafGreen from more than one channel. Found but not downloaded, because YouTube asked for a signed-in account:
`CdRirWjZYws` (TheTradingCarder, Evolutions master set), `q0L3w1r3qoo` (PrimetimePokemon, Evolutions collection), `PSwREoXur3A` and
`0QF1jx2DhUs` (Pokemon Holo, single Evolutions reverse holos).
