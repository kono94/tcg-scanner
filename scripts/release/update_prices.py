#!/usr/bin/env python3
"""Refresh the price inputs of the model bundle under datasets/prices/.

The deployed scanner gets its prices from the weekly `prices` service (deploy/scanner/price-service);
this script feeds the bundle with the same sources through the same module:

  product-ids.json   which Cardmarket / TCGplayer product each gallery identity is
  sources/*.json     today's values per source, composed into the bundle's fallback prices.json

Product ids come from TCGdex card records (Pokemon; our ids are TCGdex ids) and dotgg (One Piece:
English gallery ids match its 'en' rows, Japanese ids only its Japanese rows). Known ids are kept, so
a run only looks up new identities and those without a Cardmarket id; --refresh-ids looks up all.
TCGdex responses are cached under runs/prices/cache, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'deploy/scanner/price-service'))
import card_prices  # noqa: E402

DOTGG = 'https://api.dotgg.gg/cgfw/getcards?game=onepiece&mode=indexed'
TCGDEX = 'https://api.tcgdex.net/v2'


def number(value) -> int | None:
    try:
        return int(value) or None
    except (TypeError, ValueError):
        return None


def onepiece_ids(identities: list[str]) -> dict[str, dict]:
    data = card_prices.get_json(DOTGG)
    column = {name: i for i, name in enumerate(data['names'])}
    rows = {('en' if r[column['language']] == 'en' else 'ja', r[column['id']]): r for r in data['data']}
    found = {}
    for identity in identities:
        _game, language, card = identity.split(':', 2)
        row = rows.get((language, card))
        if row:
            found[identity] = {'cardmarket': number(row[column['cmid']]), 'tcgplayer': number(row[column['marketIds']])}
    return found


def pokemon_record(identity: str, cache: Path) -> dict:
    _game, language, card = identity.split(':', 2)
    path = cache / language / f'{card}.json'
    if not path.exists():
        try:
            pricing = card_prices.get_json(f'{TCGDEX}/{language}/cards/{card}').get('pricing')
        except HTTPError as e:
            if e.code != 404:
                raise
            pricing = None
        card_prices.write_json(path, {'pricing': pricing})
    pricing = json.loads(path.read_text())['pricing'] or {}
    finishes = [v for v in (pricing.get('tcgplayer') or {}).values() if isinstance(v, dict)]
    return {'cardmarket': number((pricing.get('cardmarket') or {}).get('idProduct')),
            'tcgplayer': next((number(v['productId']) for v in finishes if number(v.get('productId'))), None)}


def update_product_ids(identities: list[str], path: Path, cache: Path, workers: int, refresh: bool) -> dict:
    known = {} if refresh or not path.exists() else json.loads(path.read_text())['products']
    products: dict[str, dict[str, int]] = {f'{provider}-{game}': {} for provider in ('cardmarket', 'tcgplayer') for game in ('pokemon', 'onepiece')}
    for name in products:
        products[name] = {i: p for i, p in known.get(name, {}).items() if i in set(identities)}
    pokemon = [i for i in identities if i.startswith('pokemon:') and i not in products['cardmarket-pokemon']]
    print(f'looking up {len(pokemon)} Pokemon identities', flush=True)
    with ThreadPoolExecutor(workers) as pool:
        found = dict(zip(pokemon, pool.map(lambda i: pokemon_record(i, cache), pokemon)))
    found.update(onepiece_ids([i for i in identities if i.startswith('onepiece:')]))
    for identity, ids in found.items():
        for provider, product in ids.items():
            if product:
                products[f"{provider}-{identity.split(':')[0]}"][identity] = product
    result = {'schema_version': 1, 'updated': date.today().isoformat(), 'products': {n: dict(sorted(p.items())) for n, p in products.items()}}
    card_prices.write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gallery', type=Path, default=ROOT / 'models/browser-export/gpu-20261017/gallery.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/prices')
    parser.add_argument('--cache', type=Path, default=ROOT / f'runs/prices/cache/tcgdex-{date.today().isoformat()}')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--refresh-ids', action='store_true', help='look up every product id again')
    args = parser.parse_args()
    identities = json.loads(args.gallery.read_text())['identities']
    products = update_product_ids(identities, args.output / 'product-ids.json', args.cache, args.workers, args.refresh_ids)['products']
    print(json.dumps({'gallery': len(identities), **{name: len(ids) for name, ids in products.items()}}), flush=True)
    for name in card_prices.FETCHERS:
        source = card_prices.fetch_source(name, args.output / 'sources')
        print(f"{name}: {len(source['values'])} values, {source['date']}", flush=True)


if __name__ == '__main__':
    main()
