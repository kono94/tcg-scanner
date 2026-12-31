#!/usr/bin/env python3
"""Group Pokemon cards that share one artwork across sets or finishes (Base Set / Base Set 2, holo / non-holo).

The groups let the app keep every such version possible until the printing is read. `printed_totals`
holds the number after the slash of each of their sets (TCGdex `cardCount.official`), for reading 4/102. Same name plus
encoder similarity proposes pairs; the artwork itself has to correlate in both reference images.
MIN_ART was set by eye on 2026-12-30: every one of the 81 pairs between 0.70 and 0.80 shows the same
art, and the different artworks found (e.g. Forretress hgss3-3 / col1-5) all score below 0.70.
Generic energy cards are left out.
"""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SETS_URL = 'https://api.tcgdex.net/v2/en/sets'
MIN_SIMILARITY = 0.72
MIN_ART = 0.7
GENERIC_ENERGY = re.compile(r'^(basic )?(grass|fire|water|lightning|psychic|fighting|darkness|metal|fairy|dragon) energy$', re.I)


def artwork_match(pair: tuple[str, str]) -> float:
    """Correlation of the artwork's centre in the other card, over a few scales; the worse direction counts."""
    a, b = (cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (300, 418), interpolation=cv2.INTER_AREA).astype('f4') for p in pair)
    worst = 1.0
    for own, other in ((a, b), (b, a)):
        patch = own[70:180, 60:240]
        worst = min(worst, max(float(cv2.matchTemplate(other[:300], cv2.resize(patch, None, fx=z, fy=z), cv2.TM_CCOEFF_NORMED).max())
                               for z in (0.86, 0.93, 1, 1.07, 1.15)))
    return worst


def printed_totals(sets: set[str]) -> dict[str, int]:
    request = urllib.request.Request(SETS_URL, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        official = {s['id']: s['cardCount']['official'] for s in json.load(response)}
    return {s: official[s] for s in sorted(sets) if official.get(s)}


def groups_of(pairs: list[tuple[str, str]]) -> list[list[str]]:
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x
    for a, b in pairs:
        parent[root(a)] = root(b)
    groups = collections.defaultdict(list)
    for x in parent:
        groups[root(x)].append(x)
    return sorted(sorted(g) for g in groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT / 'web/public/bundle')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/curated')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/curated/recognition/pokemon_reprints.json')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    catalog = json.loads((args.bundle / 'catalog.json').read_text())
    manifest = json.loads((args.bundle / 'manifest.json').read_text())
    cards, ids = {c['id']: c for c in catalog['cards']}, catalog['gallery_identities']
    rows = np.fromfile(args.bundle / 'gallery.f16', dtype='<f2').reshape(-1, manifest['gallery']['dimension']).astype('f4')
    named = collections.defaultdict(list)
    for i, identity in enumerate(ids):
        if identity.startswith('pokemon:en:') and not GENERIC_ENERGY.match(cards[identity]['name']):
            named[cards[identity]['name']].append(i)
    pairs = []
    for index in named.values():
        similarity = rows[index] @ rows[index].T
        pairs += [(ids[index[a]], ids[index[b]]) for a in range(len(index)) for b in range(a + 1, len(index)) if similarity[a, b] >= MIN_SIMILARITY]
    with ProcessPoolExecutor(args.workers) as pool:
        art = list(pool.map(artwork_match, [tuple(str(args.dataset / cards[i]['ref']) for i in p) for p in pairs], chunksize=50))
    groups = groups_of([(a[11:], b[11:]) for (a, b), score in zip(pairs, art) if score >= MIN_ART])
    totals = printed_totals({c.rsplit('-', 1)[0] for g in groups for c in g})
    args.output.write_text(json.dumps({'schema_version': 1, 'min_similarity': MIN_SIMILARITY, 'min_art': MIN_ART,
                                       'encoder_sha256': manifest['components']['encoder'], 'printed_totals': totals, 'groups': groups}, indent=0) + '\n')
    print(json.dumps({'pairs': len(pairs), 'groups': len(groups), 'cards': sum(map(len, groups)), 'largest': max(map(len, groups))}))


if __name__ == '__main__':
    main()
