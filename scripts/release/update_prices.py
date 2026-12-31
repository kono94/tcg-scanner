#!/usr/bin/env python3
"""Refresh the price inputs of the model bundle under datasets/prices/.

The deployed scanner gets its prices from the weekly `prices` service (deploy/scanner/price-service);
this script feeds the bundle with the same sources through the same module:

  product-ids.json   which Cardmarket / TCGplayer product each gallery identity is
  sources/*.json     today's values per source, composed into the bundle's fallback prices.json

Product ids come from TCGdex card records (Pokemon; our ids are TCGdex ids) and dotgg (One Piece:
English gallery ids match its 'en' rows, Japanese ids only its Japanese rows). Known ids are kept, so
a run only looks up new identities and those without a Cardmarket id; --refresh-ids looks up all.
Yu-Gi-Oh! printings are matched to TCGplayer products by set code and rarity (TCGCSV product lists,
several hundred requests: only on the first run and with --refresh-ids).
TCGdex responses are cached under runs/prices/cache, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import re
import sys
import time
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


# Rarity names of our catalog (YGOPRODeck) -> TCGplayer's, tried when the same name finds nothing.
RARITY_ALIASES = {
    'shortprint': 'common', 'supershortprint': 'common', '2': 'common', '3': 'common', 'starfoil': 'starfoilrare',
    'collectorsrare': 'prismaticcollectorsrare', 'ultimaterare': 'prismaticultimaterare', 'starlightrare': 'starfoilrare',
    'normalparallelrare': 'parallelrare', 'ultraparallelrare': 'parallelrare', 'duelterminalnormalparallelrare': 'duelterminaltechnologycommon',
    'duelterminalrareparallelrare': 'duelterminaltechnologyrare', 'duelterminalsuperparallelrare': 'duelterminaltechnologysuperrare',
    'duelterminalultraparallelrare': 'duelterminaltechnologyultrarare',
}


def plain(text: str | None) -> str:
    return re.sub(r'[^a-z0-9]', '', (text or '').lower())


def match_yugioh_products(printings: list[dict], products: list[dict]) -> dict[str, int]:
    """Printing identity -> TCGplayer product, only where set code and rarity leave one product.

    `products` rows have productId, name, number (set code) and rarity. Several products of one code
    and rarity (alternate artworks, prize cards) are told apart by the plain card name; otherwise the
    printing stays unmatched and its price unknown.
    """
    by_code: dict[str, list[dict]] = {}
    for product in products:
        if product['number']:
            by_code.setdefault(product['number'].strip().upper(), []).append(product)
    codes: dict[str, int] = {}
    for printing in printings:
        codes[printing['set_code'].upper()] = codes.get(printing['set_code'].upper(), 0) + 1
    matched = {}
    for printing in printings:
        code, rarity, name = printing['set_code'].upper(), plain(printing['rarity']), plain(printing['name'])
        listed = by_code.get(code, [])
        found = [p for p in listed if plain(p['rarity']) == rarity]
        if not found and rarity in RARITY_ALIASES:
            found = [p for p in listed if plain(p['rarity']) == RARITY_ALIASES[rarity]]
        if not found and len(listed) == codes[code] == 1:
            found = listed  # one printing on both sides: only the rarity's name differs
        if len(found) > 1:
            found = [p for p in found if plain(p['name']) in (name, name + rarity)]
        if len(found) == 1:
            matched[printing['id']] = found[0]['productId']
    return matched


CARDMARKET_PRODUCTS = 'https://downloads.s3.cardmarket.com/productCatalog/productList/products_singles_{}.json'
MIN_SET_OVERLAP = 0.7
# A pair whose markets differ this many times over is a wrong match more likely than a bargain; cents below which it does not matter.
MAX_PRICE_RATIO, MIN_COMPARED = 10, 500


def match_yugioh_cardmarket(printings: list[dict], products: list[dict], us: dict[str, int], eu: dict[str, int]) -> dict[str, int]:
    """Printing identity -> Cardmarket product, only where one product is left.

    Cardmarket's list has card names and set numbers, no set codes or rarities. A set is recognized by its
    contents: the same names, each in as many versions; of equal ones the first Cardmarket set is the original.
    One code in several rarities is told apart by price order: `us` (printing -> US cents) against `eu`
    (product -> EUR cents). Several codes of one card in a set (older regional prints) stay unmatched.
    """
    sets: dict[str, dict[str, list[dict]]] = {}
    for printing in printings:
        sets.setdefault(printing['set_code'].split('-')[0].upper(), {}).setdefault(plain(printing['name']), []).append(printing)
    listed: dict[int, dict[str, list[int]]] = {}
    where: dict[str, set[int]] = {}
    for product in products:
        name = plain(re.sub(r'\s*\(V\.\s*\d+.*?\)', '', product['name']))
        listed.setdefault(product['idExpansion'], {}).setdefault(name, []).append(product['idProduct'])
        where.setdefault(name, set()).add(product['idExpansion'])
    matched = {}
    for cards in sets.values():
        best = (0.0, 0)
        for expansion in {e for name in cards for e in where.get(name, ())}:
            other = listed[expansion]
            common = sum(min(len(cards[n]), len(other[n])) for n in cards.keys() & other.keys())
            total = sum(max(len(cards.get(n, ())), len(other.get(n, ()))) for n in cards.keys() | other.keys())
            best = max(best, (common / total, -expansion))
        if best[0] < MIN_SET_OVERLAP:
            continue
        for name, versions in cards.items():
            found = listed[-best[1]].get(name, [])
            if len(found) != len(versions) or len({v['set_code'] for v in versions}) > 1:
                continue
            if len(found) > 1:
                if not all(v['id'] in us for v in versions) or not all(str(p) in eu for p in found):
                    continue
                versions, found = sorted(versions, key=lambda v: us[v['id']]), sorted(found, key=lambda p: eu[str(p)])
            for version, product in zip(versions, found):
                pair = sorted((us.get(version['id'], 0), eu.get(str(product), 0)))
                if not pair[0] or pair[1] < MIN_COMPARED or pair[1] <= pair[0] * MAX_PRICE_RATIO:
                    matched[version['id']] = product
    return matched


def tcgplayer_products(category: int, groups: list[int] | None = None) -> list[dict]:
    rows = []
    if groups is None:
        groups = [g['groupId'] for g in card_prices.get_json(f'{card_prices.TCGCSV}/tcgplayer/{category}/groups')['results']]
    for group in groups:
        time.sleep(0.1)  # requested by TCGCSV's usage guidelines
        for product in card_prices.get_json(f'{card_prices.TCGCSV}/tcgplayer/{category}/{group}/products')['results']:
            extra = {e['name']: e['value'] for e in product.get('extendedData', [])}
            rows.append({'productId': product['productId'], 'name': product['name'], 'number': extra.get('Number'), 'rarity': extra.get('Rarity')})
    return rows


BASE_SET_SHADOWLESS = 1663  # TCGplayer group: the 1st Edition and Shadowless prints of the English Base Set


def match_shadowless_products(products: list[dict]) -> dict[str, int]:
    return {f"pokemon:en:base1-{int(p['number'].split('/')[0])}": p['productId'] for p in products if re.fullmatch(r'\d+/102', p['number'] or '')}


def yugioh_cardmarket(printings: list[dict], tcgplayer: dict[str, int], sources: Path) -> dict[str, int]:
    values = {name: card_prices.read_json(sources / f'{name}.json')['values'] for name in ('tcgplayer-yugioh', 'cardmarket-yugioh')}
    return match_yugioh_cardmarket(printings, card_prices.get_json(CARDMARKET_PRODUCTS.format(3))['products'],
                                   {i: values['tcgplayer-yugioh'][str(p)][0] for i, p in tcgplayer.items() if str(p) in values['tcgplayer-yugioh']},
                                   {p: v[0] for p, v in values['cardmarket-yugioh'].items()})


def update_product_ids(identities: list[str], path: Path, cache: Path, workers: int, refresh: bool, printings: list[dict]) -> dict:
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
    products['tcgplayer-yugioh'] = known.get('tcgplayer-yugioh') or match_yugioh_products(printings, tcgplayer_products(2))
    products['tcgplayer-pokemon-shadowless'] = (known.get('tcgplayer-pokemon-shadowless')
                                                or match_shadowless_products(tcgplayer_products(3, [BASE_SET_SHADOWLESS])))
    products['cardmarket-yugioh'] = known.get('cardmarket-yugioh', {})  # matched in main(), once the prices are there
    result = {'schema_version': 1, 'updated': date.today().isoformat(), 'products': {n: dict(sorted(p.items())) for n, p in products.items()}}
    card_prices.write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gallery', type=Path, default=ROOT / 'models/browser-export/gpu-20261017/gallery.json')
    parser.add_argument('--yugioh', type=Path, default=ROOT / 'datasets/curated/recognition/enrolled/yugioh.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/prices')
    parser.add_argument('--cache', type=Path, default=ROOT / f'runs/prices/cache/tcgdex-{date.today().isoformat()}')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--refresh-ids', action='store_true', help='look up every product id again')
    args = parser.parse_args()
    identities = json.loads(args.gallery.read_text())['identities']
    printings = json.loads(args.yugioh.read_text())['printings']
    products = update_product_ids(identities, args.output / 'product-ids.json', args.cache, args.workers, args.refresh_ids,
                                  printings)['products']
    print(json.dumps({'gallery': len(identities), **{name: len(ids) for name, ids in products.items()}}), flush=True)
    for name in card_prices.FETCHERS:
        source = card_prices.fetch_source(name, args.output / 'sources')
        print(f"{name}: {len(source['values'])} values, {source['date']}", flush=True)
    if not products['cardmarket-yugioh']:
        products['cardmarket-yugioh'] = dict(sorted(yugioh_cardmarket(printings, products['tcgplayer-yugioh'], args.output / 'sources').items()))
        ids = json.loads((args.output / 'product-ids.json').read_text())
        card_prices.write_json(args.output / 'product-ids.json', {**ids, 'products': products})
        print(f"cardmarket-yugioh: {len(products['cardmarket-yugioh'])} products matched", flush=True)


if __name__ == '__main__':
    main()
