#!/usr/bin/env python3
"""Weekly card prices and price history for the scanner (Python standard library only).

Runs as the `prices` service of the scanner stack. The bundle builder and
scripts/release/update_prices.py import it, so bundled and served prices are composed alike.

Sources, one download run every seven days:
  * Cardmarket's public price guide files (EUR, one price per product for all languages)
  * TCGCSV's TCGplayer prices (USD), one file per set
  * YGOPRODeck set prices (USD) for Yu-Gi-Oh! printings TCGplayer does not price
  * the ECB USD/EUR reference rate via frankfurter.dev
A source that fails keeps its last good values and date until the next run.

`price-map.json` in the model bundle maps catalog identities to each source's product ids.

    card_prices.py serve                               # container loop (DATA_DIR, BUNDLE_DIR)
    card_prices.py once --data DIR --bundle DIR        # one run now
    card_prices.py health                              # container health check

DATA_DIR layout:
  public/latest.json          current prices, served as /prices/latest.json
  public/status.json          source dates, coverage and errors
  public/history/<n>.json     price series, sharded by identity
  sources/<source>.json       last good values per source
  archive/<source>/<date>.json.gz   one file per source and run; history is rebuilt from these
"""
from __future__ import annotations

import argparse
from array import array
from datetime import datetime, timedelta, timezone
import gzip
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

USER_AGENT = 'card-price-sync/1.0'
CARDMARKET = 'https://downloads.s3.cardmarket.com/productCatalog/priceGuide/price_guide_{}.json'
TCGCSV = 'https://tcgcsv.com'
YGOPRODECK = 'https://db.ygoprodeck.com/api/v7/cardinfo.php'
FX = 'https://api.frankfurter.dev/v1/latest?from=USD&to=EUR'

# TCGplayer finishes and editions in the order that decides which one represents a card. A 1st Edition
# comes last: it is assumed only where nothing else is priced.
TCGPLAYER_FINISHES = ('Normal', 'Holofoil', 'Foil', 'Unlimited', 'Unlimited Holofoil', 'Reverse Holofoil', 'Limited',
                      '1st Edition', '1st Edition Holofoil')
MARKETS = {
    'USD': 'TCGplayer (market price via TCGCSV; Yu-Gi-Oh! also YGOPRODeck set prices)',
    'EUR': 'Cardmarket (30-day average, one price for all languages)',
}
HISTORY_SHARDS = 512
MIN_COVERAGE = 0.7        # a source that suddenly lists far fewer prices is treated as broken
INTERVAL = timedelta(days=7)
POLL_SECONDS = 300


# --- helpers ---------------------------------------------------------------------------------

def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def get(url: str, retries: int = 4, timeout: int = 60) -> bytes:
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers={'User-Agent': USER_AGENT, 'Accept-Encoding': 'gzip'}), timeout=timeout) as r:
                body = r.read()
                return gzip.decompress(body) if r.headers.get('Content-Encoding') == 'gzip' else body
        except HTTPError as e:
            if e.code in (400, 401, 403, 404, 410) or attempt == retries - 1:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    raise AssertionError('unreachable')


def get_json(url: str):
    return json.loads(get(url))


def write_json(path: Path, value, compress: bool = False) -> None:
    """Atomic: readers see the old or the new file, never a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()
    tmp = path.with_name(path.name + '.part')
    tmp.write_bytes(gzip.compress(body, 6, mtime=0) if compress else body)
    tmp.replace(path)


def read_json(path: Path):
    try:
        body = path.read_bytes()
    except FileNotFoundError:
        return None
    return json.loads(gzip.decompress(body) if path.suffix == '.gz' else body)


def cents(value) -> int | None:
    """Positive amount in cents; zero and missing prices are unknown."""
    try:
        amount = round(float(value) * 100)
    except (TypeError, ValueError):
        return None
    return amount if amount > 0 else None


def printing_id(card_set: dict) -> str | None:
    """Catalog identity of a Yu-Gi-Oh! printing (set code and rarity)."""
    code = (card_set.get('set_code') or '').strip()
    rarity = (re.sub(r'[^A-Za-z0-9+]', '', card_set.get('set_rarity_code') or card_set.get('rarity_code') or '')
              or re.sub(r'[^A-Za-z0-9]', '', card_set.get('set_rarity') or card_set.get('rarity') or ''))
    if not code or not rarity or ':' in code:
        return None
    return f'yugioh:en:{code}:{rarity}'


# --- sources ---------------------------------------------------------------------------------
# A fetcher returns {'date', 'values': {product id: [cents, field] or [cents, field, 7-day average]}}, and
# optionally 'finishes': {product id: {finish: cents}} for products sold in several finishes or editions.

def pick_cardmarket(product: dict, foil: str | None) -> list | None:
    for field, week in (('avg30', 'avg7'), ('trend', 'avg7'), *(((f'avg30-{foil}', f'avg7-{foil}'), (f'trend-{foil}', f'avg7-{foil}')) if foil else ())):
        amount = cents(product.get(field))
        if amount is not None:
            avg7 = cents(product.get(week))
            return [amount, field] if avg7 is None else [amount, field, avg7]
    return None


def fetch_cardmarket(game: int, singles: int, foil: str | None) -> dict:
    """`foil`: suffix of the foil columns; None where Cardmarket does not say what they stand for (Yu-Gi-Oh!)."""
    guide = get_json(CARDMARKET.format(game))
    values, finishes = {}, {}
    for product in guide['priceGuides']:
        if product.get('idCategory') == singles and (picked := pick_cardmarket(product, foil)):
            key = str(product['idProduct'])
            values[key] = picked
            amount = foil and (cents(product.get(f'avg30-{foil}')) or cents(product.get(f'trend-{foil}')))
            if amount and not picked[1].endswith(f'-{foil}'):
                finishes[key] = {'foil': amount}
    return {'date': guide['createdAt'][:10], 'values': values, 'finishes': finishes}


def finish_rank(finish: str) -> int:
    return TCGPLAYER_FINISHES.index(finish) if finish in TCGPLAYER_FINISHES else len(TCGPLAYER_FINISHES)


def tcgplayer_finishes(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Every priced finish or edition per product, the one that represents the product first."""
    products: dict[str, dict[str, int]] = {}
    for row in rows:
        amount = cents(row.get('marketPrice'))
        if amount is not None:
            products.setdefault(str(row['productId']), {})[row.get('subTypeName') or 'Normal'] = amount
    return {key: dict(sorted(found.items(), key=lambda f: finish_rank(f[0]))) for key, found in products.items()}


def pick_tcgplayer(rows: list[dict]) -> dict[str, list]:
    """One price per product: the first finish in TCGPLAYER_FINISHES that has a market price."""
    return {key: [amount, finish] for key, found in tcgplayer_finishes(rows).items()
            for finish, amount in [next(iter(found.items()))]}


def fetch_tcgplayer(category: int) -> dict:
    updated = get(f'{TCGCSV}/last-updated.txt').decode().strip()
    rows = []
    for group in get_json(f'{TCGCSV}/tcgplayer/{category}/groups')['results']:
        time.sleep(0.1)  # requested by TCGCSV's usage guidelines
        rows += get_json(f"{TCGCSV}/tcgplayer/{category}/{group['groupId']}/prices")['results']
    return {'date': updated[:10], 'values': pick_tcgplayer(rows),
            'finishes': {key: found for key, found in tcgplayer_finishes(rows).items() if len(found) > 1}}


def fetch_ygoprodeck() -> dict:
    values = {}
    for card in get_json(YGOPRODECK)['data']:
        for card_set in card.get('card_sets') or []:
            identity, amount = printing_id(card_set), cents(card_set.get('set_price'))
            if identity and amount is not None:
                values.setdefault(identity, [amount, 'set_price'])
    return {'date': utcnow().date().isoformat(), 'values': values}


def fetch_fx() -> dict:
    fx = get_json(FX)
    return {'date': fx['date'], 'values': {'USD_EUR': fx['rates']['EUR']}}


# Source -> (market, basis prefix, fetcher). Order decides which source wins inside a market.
SOURCES = {
    'cardmarket-pokemon': ('EUR', 'cardmarket', lambda: fetch_cardmarket(6, 51, 'holo')),
    'cardmarket-onepiece': ('EUR', 'cardmarket', lambda: fetch_cardmarket(18, 1621, 'foil')),
    'cardmarket-yugioh': ('EUR', 'cardmarket', lambda: fetch_cardmarket(3, 5, None)),
    'tcgplayer-pokemon': ('USD', 'tcgplayer', lambda: fetch_tcgplayer(3)),
    'tcgplayer-onepiece': ('USD', 'tcgplayer', lambda: fetch_tcgplayer(68)),
    'tcgplayer-yugioh': ('USD', 'tcgplayer', lambda: fetch_tcgplayer(2)),
    'ygoprodeck': ('USD', 'ygoprodeck', fetch_ygoprodeck),
}
FETCHERS = {**{name: spec[2] for name, spec in SOURCES.items()}, 'fx': fetch_fx}


def fetch_source(name: str, sources_dir: Path, archive_dir: Path | None = None) -> dict:
    """Download one source and keep it, unless it lists far fewer prices than before."""
    fresh = FETCHERS[name]()
    previous = read_json(sources_dir / f'{name}.json')
    if not fresh['values']:
        raise ValueError('no prices in the download')
    if previous and len(fresh['values']) < MIN_COVERAGE * len(previous['values']):
        raise ValueError(f"only {len(fresh['values'])} prices, {len(previous['values'])} before")
    fresh['fetched_at'] = utcnow().isoformat(timespec='seconds')
    write_json(sources_dir / f'{name}.json', fresh)
    if archive_dir and name in SOURCES:
        archive_day(archive_dir, name, fresh['date'], {key: value[0] for key, value in fresh['values'].items()})
    return fresh


def archive_day(archive_dir: Path, source: str, day: str, values: dict[str, int]) -> None:
    write_json(archive_dir / source / f'{day}.json.gz', {'date': day, 'values': values}, compress=True)


# --- composition -----------------------------------------------------------------------------

def compose(price_map: dict, sources: dict[str, dict]) -> dict:
    """The snapshot the app reads: one block per market, keyed by catalog identity.

    A version priced in only one market gets an estimate in the other at the recorded exchange
    rate, marked `converted`. Identities without any price stay absent. `finish` and `finishes` name
    the finish or edition the amount stands for and the other ones, when a card is sold in several.
    """
    fx = sources.get('fx')
    if not fx:
        raise ValueError('no exchange rate yet')
    markets = {name: {'currency': name, 'source': text, 'as_of': {}, 'quotes': {}} for name, text in MARKETS.items()}
    for name, (market, provider, _fetch) in SOURCES.items():
        source = sources.get(name)
        if not source:
            continue
        block = markets[market]
        block['as_of'][provider] = min(source['date'], block['as_of'].get(provider, source['date']))
        for identity, product in price_map['products'].get(name, {}).items():
            value = source['values'].get(str(product))
            if value and identity not in block['quotes']:
                quote = {'amount': value[0] / 100, 'basis': f'{provider}:{value[1]}'}
                if len(value) > 2:
                    quote['avg7'] = value[2] / 100
                block['quotes'][identity] = quote
    rate = fx['values']['USD_EUR']
    usd, eur = markets['USD']['quotes'], markets['EUR']['quotes']
    own = {'USD': list(usd.items()), 'EUR': list(eur.items())}
    for origin, target, factor in (('USD', eur, rate), ('EUR', usd, 1 / rate)):
        for identity, quote in own[origin]:
            if identity not in target:
                target[identity] = {'amount': round(quote['amount'] * factor, 2), 'basis': quote['basis'],
                                    'converted': {'from': origin, 'rate': round(factor, 5), 'date': fx['date'],
                                                  'source': 'ECB reference rate via frankfurter.dev'}}
    add_ranges(markets, set(price_map.get('unsure', ())), rate)
    add_finishes(markets, price_map, sources, rate)
    dates = [sources[name]['date'] for name in SOURCES if sources.get(name)]
    return {
        'schema_version': 2, 'snapshot_date': max(dates) if dates else None,
        'fx': {'USD_EUR': rate, 'date': fx['date'], 'source': 'ECB reference rate via frankfurter.dev'},
        'condition': 'not modelled (market aggregate)',
        'markets': markets,
    }


# The markets contradict each other on one card when they differ this many times over and it is worth some euros.
CONTRADICTION, WORTH_A_RANGE = 10, 5
SAME_PRICE = 1.5


def add_ranges(markets: dict, unsure: set[str], rate: float) -> None:
    """Give a card both markets' prices, `amount` to `high`, where one of them may belong to another product.

    That is a card whose product link is `unsure`, or one the markets contradict each other on. A far lower
    American price does not question Cardmarket's: for rare cards it can stem from a single odd sale.
    An unsure card without a second price to compare is marked `unverified`. A German card follows the
    English one, whose product it uses.
    """
    usd, eur = markets['USD']['quotes'], markets['EUR']['quotes']
    for identity in usd.keys() & eur.keys():
        us, eu = usd[identity], eur[identity]
        if not identity.startswith(('pokemon:en:', 'onepiece:')):
            continue
        if 'converted' in us or 'converted' in eu:
            if identity in unsure and 'converted' in us:
                us['unverified'] = eu['unverified'] = True
            continue
        low, high = sorted((us['amount'] * rate, eu['amount']))
        contradicting = high >= WORTH_A_RANGE and high > low * CONTRADICTION
        if high <= low * SAME_PRICE or not (identity in unsure or contradicting):
            continue
        for quote, factor in ((us, 1 / rate), (eu, 1)):
            if quote is eu and identity not in unsure and eu['amount'] == high:
                continue
            quote['amount'], quote['high'] = round(low * factor, 2), round(high * factor, 2)
            quote.pop('avg7', None)
    for identity in [i for i in eur if i.startswith('pokemon:de:')]:
        english = identity.replace(':de:', ':en:', 1)
        for quotes, factor in ((eur, 1), (usd, 1 / rate)):
            for mark in ('high', 'unverified'):
                if mark in eur.get(english, {}) and 'converted' not in eur[identity]:
                    quotes[identity][mark] = round(eur[english][mark] * factor, 2) if mark == 'high' else True
            if 'high' in quotes[identity]:
                quotes[identity]['amount'] = round(eur[english]['amount'] * factor, 2)
                quotes[identity].pop('avg7', None)


def shadowless_finishes(price_map: dict, source: dict | None) -> dict[str, dict[str, int]]:
    """English Base Set identity -> prices of its 1st Edition and Shadowless prints, a product of their own."""
    result = {}
    for identity, product in price_map['products'].get('tcgplayer-pokemon-shadowless', {}).items():
        value = (source or {}).get('values', {}).get(str(product))
        found = (source or {}).get('finishes', {}).get(str(product)) or ({value[1]: value[0]} if value else {})
        result[identity] = {'1st Edition' if finish.startswith('1st') else 'Shadowless': amount for finish, amount in found.items()}
    return result


def add_finishes(markets: dict, price_map: dict, sources: dict[str, dict], rate: float) -> None:
    """The other finishes and editions of each priced card, from the ones TCGplayer lists.

    TCGplayer lists English cards only; a German Pokemon card takes the finishes and prices of the same
    English card. Cardmarket has one foil price per product and no editions, so everything
    else is converted.
    """
    usd, eur = markets['USD']['quotes'], markets['EUR']['quotes']
    shadowless = shadowless_finishes(price_map, sources.get('tcgplayer-pokemon'))
    for game in ('pokemon', 'onepiece', 'yugioh'):
        products = price_map['products'].get(f'tcgplayer-{game}', {})
        listed = (sources.get(f'tcgplayer-{game}') or {}).get('finishes', {})
        cardmarket = price_map['products'].get(f'cardmarket-{game}', {})
        foils = (sources.get(f'cardmarket-{game}') or {}).get('finishes', {})
        for identity in {*products, *cardmarket}:
            english = identity.replace('pokemon:de:', 'pokemon:en:', 1)
            found = listed.get(str(products.get(identity, products.get(english))))
            if shadowless.get(identity) and identity in usd:
                own = usd[identity]
                name = own['basis'].split(':')[1] if own['basis'].startswith('tcgplayer:') else 'Unlimited'
                found = {**(found or {name: 0}), **shadowless[identity]}
            if not found:
                continue
            base, *others = found
            foil = foils.get(str(cardmarket.get(identity)), {}).get('foil')
            if identity in usd:
                usd[identity]['finish'] = base
                usd[identity]['finishes'] = {f: {'amount': found[f] / 100} for f in others}
            if identity in eur:
                eur[identity]['finish'] = base
                eur[identity]['finishes'] = {
                    f: {'amount': foil / 100} if foil and f in ('Reverse Holofoil', 'Foil')
                    else {'amount': round(found[f] / 100 * rate, 2), 'converted': True} for f in others}


def load_sources(sources_dir: Path) -> dict[str, dict]:
    return {name: data for name in FETCHERS if (data := read_json(sources_dir / f'{name}.json'))}


# --- history ---------------------------------------------------------------------------------

def shard_of(identity: str, shards: int = HISTORY_SHARDS) -> int:
    """FNV-1a, also implemented in web/src/prices/history.ts."""
    h = 0x811C9DC5
    for byte in identity.encode():
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h % shards


def write_history(archive_dir: Path, price_map: dict, out: Path) -> dict | None:
    """Rebuild every shard from the archive. Returns what latest.json says about it."""
    shards: list[dict] = [{'dates': {}, 'cards': {}} for _ in range(HISTORY_SHARDS)]
    first = None
    for name in SOURCES:
        products = price_map['products'].get(name, {})
        days = sorted(p.name.removesuffix('.json.gz') for p in (archive_dir / name).glob('*.json.gz'))
        if not products or not days:
            continue
        series = {str(product): array('i', [0]) * len(days) for product in products.values()}
        for index, day in enumerate(days):
            for product, amount in read_json(archive_dir / name / f'{day}.json.gz')['values'].items():
                if product in series:
                    series[product][index] = amount
        first = min(first or days[0], days[0])
        for identity, product in products.items():
            amounts = series[str(product)]
            if any(amounts):
                shard = shards[shard_of(identity)]
                shard['dates'][name] = days
                shard['cards'].setdefault(identity, {})[name] = [amount or None for amount in amounts]
    if first is None:
        return None
    for index, shard in enumerate(shards):
        write_json(out / f'{index}.json', shard)
    return {'shards': HISTORY_SHARDS, 'since': first}


# --- runs ------------------------------------------------------------------------------------

def bundle_version(bundle: Path) -> str | None:
    manifest = read_json(bundle / 'manifest.json')
    return manifest['version'] if manifest and (bundle / 'price-map.json').exists() else None


def publish(data: Path, bundle: Path) -> dict:
    """Write latest.json and the history for the live bundle's catalog."""
    price_map = read_json(bundle / 'price-map.json')
    snapshot = compose(price_map, load_sources(data / 'sources'))
    history = write_history(data / 'archive', price_map, data / 'public/history')
    if history:
        snapshot['history'] = history
    write_json(data / 'public/latest.json', snapshot)
    return {
        'snapshot_date': snapshot['snapshot_date'],
        'priced': {name: sum('converted' not in q for q in market['quotes'].values()) for name, market in snapshot['markets'].items()},
    }


def last_run(data: Path, status: dict) -> datetime | None:
    """When the sources were last tried; without a status file, when one last succeeded."""
    ran = status.get('ran_at') or max((s['fetched_at'] for s in load_sources(data / 'sources').values()), default=None)
    return datetime.fromisoformat(ran) if ran else None


def step(data: Path, bundle: Path, now: datetime, force: bool = False) -> dict:
    """Fetch all sources once a week; publish after that or when the live bundle changed."""
    status = read_json(data / 'public/status.json') or {}
    result = {**status, 'errors': dict(status.get('errors', {}))}
    errors = result['errors']
    last = last_run(data, status)
    due = force or last is None or now - last >= INTERVAL
    if due:
        errors.clear()
        for name in FETCHERS:
            try:
                fresh = fetch_source(name, data / 'sources', data / 'archive')
                print(f"{name}: {len(fresh['values'])} values, {fresh['date']}", flush=True)
            except Exception as exc:  # any source problem keeps the last good values
                errors[name] = f'{type(exc).__name__}: {exc}'[:300]
                print(f'{name}: failed, keeping the last values ({errors[name]})', flush=True)
        result['ran_at'] = now.isoformat(timespec='seconds')
        result['dates'] = {name: s['date'] for name, s in load_sources(data / 'sources').items()}
    else:
        result['ran_at'] = last.isoformat(timespec='seconds')
    version = bundle_version(bundle)
    if version is None:
        errors['publish'] = 'the live bundle has no price-map.json'
    elif due or version != status.get('bundle') or 'publish' in errors:
        try:
            result.update(publish(data, bundle), bundle=version, published_at=now.isoformat(timespec='seconds'))
            errors.pop('publish', None)
            print(f"published {result['snapshot_date']} for bundle {version}: {result['priced']}", flush=True)
        except Exception as exc:
            errors['publish'] = f'{type(exc).__name__}: {exc}'[:300]
            print(f"publish failed ({errors['publish']})", flush=True)
    if result != status:
        write_json(data / 'public/status.json', result)
    return result


def serve(data: Path, bundle: Path) -> None:
    print(f'price service: every {INTERVAL.days} days, data in {data}', flush=True)
    while True:
        step(data, bundle, utcnow())
        time.sleep(POLL_SECONDS)


def healthy(data: Path) -> bool:
    """False once a weekly run is overdue or left nothing to publish."""
    status = read_json(data / 'public/status.json') or {}
    published = status.get('published_at')
    return bool(published) and utcnow() - datetime.fromisoformat(published) < INTERVAL + timedelta(days=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('serve', 'once', 'health'))
    parser.add_argument('--data', type=Path, default=Path(os.environ.get('DATA_DIR', '/data')))
    parser.add_argument('--bundle', type=Path, default=Path(os.environ.get('BUNDLE_DIR', '/srv/current/bundle')))
    args = parser.parse_args()
    if args.command == 'health':
        return 0 if healthy(args.data) else 1
    if args.command == 'once':
        status = step(args.data, args.bundle, utcnow(), force=True)
        print(json.dumps(status, indent=1))
        return 1 if status['errors'] else 0
    serve(args.data, args.bundle)
    return 0


if __name__ == '__main__':
    sys.exit(main())
