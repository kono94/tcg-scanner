#!/usr/bin/env python3
"""List One Piece and Pokemon sets that are out but not in the gallery. Reads lists only; downloads no cards.

One Piece: series selector of the official card list. Pokemon: TCGdex sets, without Pokemon TCG Pocket.
A set counts as missing when none of its cards is enrolled. docs/ADD_CARD_SETS.md describes how to add one.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.catalog.sync_onepiece_gallery import parse_series  # noqa: E402

ONE_PIECE = 'https://en.onepiece-cardgame.com/cardlist/'
TCGDEX = 'https://api.tcgdex.net/v2/en'


def fetch(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60) as response:
        return response.read().decode()


def enrolled_sets(gallery: Path) -> tuple[set[str], set[str]]:
    """Set codes with at least one reference: (One Piece, Pokemon)."""
    one_piece = {p.name.split('-')[0].upper() for p in (gallery / 'onepiece/en').iterdir() if '-' in p.name}
    return one_piece, {p.name.rsplit('-', 1)[0] for p in (gallery / 'pokemon/en').iterdir() if '-' in p.name}


def missing_one_piece(labels: list[str], enrolled: set[str]) -> list[str]:
    """Series whose label names a code like [OP-18] or [OP14-EB04] and has a code without any enrolled card."""
    found = []
    for label in labels:
        codes = [f'{a}{int(n):02}' for part in re.findall(r'\[([^\]]+)\]', label.upper()) for a, n in re.findall(r'([A-Z]+)-?(\d+)', part)]
        if any(c not in enrolled for c in codes):
            found.append(' '.join(re.sub(r'<[^>]+>', ' ', label).split()))
    return found


def missing_pokemon(sets: list[dict], pocket: set[str], enrolled: set[str]) -> list[str]:
    return [s['id'] for s in sets if s['id'] not in pocket and s['id'] not in enrolled]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, default=ROOT / 'datasets/curated/recognition/gallery')
    parser.add_argument('--all', action='store_true', help='also Pokemon sets for which the source has no card images')
    args = parser.parse_args()
    one_piece, pokemon = enrolled_sets(args.gallery)
    with ThreadPoolExecutor(6) as pool:
        page, sets, pocket = pool.map(fetch, (ONE_PIECE, f'{TCGDEX}/sets', f'{TCGDEX}/series/tcgp'))
        missing = missing_pokemon(json.loads(sets), {s['id'] for s in json.loads(pocket)['sets']}, pokemon)
        details = [json.loads(d) for d in pool.map(fetch, [f'{TCGDEX}/sets/{s}' for s in missing])]
    print('One Piece, missing:')
    print('\n'.join(f'  {label}' for label in missing_one_piece([s['series_label'] for s in parse_series(page)], one_piece)) or '  none')
    print('Pokemon, missing:')
    today, rows, hidden = datetime.date.today().isoformat(), [], collections.Counter()
    for d in sorted(details, key=lambda d: d.get('releaseDate') or '', reverse=True):
        images = sum('image' in c for c in d['cards'])
        if not images and not args.all:
            hidden['sets'] += 1
            continue
        soon = ' (not released yet)' if (d.get('releaseDate') or '') > today else ''
        rows.append(f"  {d['id']} {d['name']}, {d.get('releaseDate')}{soon}: {len(d['cards'])} cards, {images} with image")
    print('\n'.join(rows) or '  none')
    if hidden:
        print(f"  ({hidden['sets']} more without card images at the source; --all lists them)")


if __name__ == '__main__':
    main()
