#!/usr/bin/env python3
"""Daily card prices and price history for the scanner (Python standard library only).

Runs as the `prices` service of the scanner stack. The bundle builder and
scripts/release/update_prices.py import it, so bundled and served prices are composed alike.

Sources, one download run per day:
  * Cardmarket's public price guide files (EUR, one price per product for all languages)
  * TCGCSV's daily TCGplayer prices (USD), one file per set
  * YGOPRODeck set prices (USD) for Yu-Gi-Oh! printings
  * the ECB USD/EUR reference rate via frankfurter.dev
A source that fails keeps its last good values and date, and is retried hourly.

`price-map.json` in the model bundle maps catalog identities to each source's product ids.

    card_prices.py serve                               # container loop (DATA_DIR, BUNDLE_DIR, RUN_AT)
    card_prices.py once --data DIR --bundle DIR        # one run, for local checks
    card_prices.py health                              # container health check

DATA_DIR layout:
  public/latest.json          current prices, served as /prices/latest.json
  public/status.json          source dates, coverage and errors
  public/history/<n>.json     price series, sharded by identity
  sources/<source>.json       last good values per source
  archive/<source>/<date>.json.gz   one file per source and day; history is rebuilt from these
"""
from __future__ import annotations

import argparse
from array import array
from datetime import date, datetime, timedelta, timezone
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

# TCGplayer finishes in the order that decides which one represents a card.
TCGPLAYER_FINISHES = ('Normal', 'Holofoil', 'Foil', 'Reverse Holofoil', '1st Edition Holofoil', '1st Edition',
                      'Unlimited Holofoil', 'Unlimited')
MARKETS = {
    'USD': 'TCGplayer (market price via TCGCSV; Yu-Gi-Oh!: YGOPRODeck set prices)',
    'EUR': 'Cardmarket (30-day average, one price for all languages)',
}
HISTORY_SHARDS = 512
DAILY_HISTORY_DAYS = 90   # older history keeps one point per week
MIN_COVERAGE = 0.7        # a source that suddenly lists far fewer prices is treated as broken
RETRY_SECONDS = 3600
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
# A fetcher returns {'date', 'values': {product id: [cents, field] or [cents, field, 7-day average]}}.

def pick_cardmarket(product: dict, foil: str) -> list | None:
    for field, week in (('avg30', 'avg7'), ('trend', 'avg7'), (f'avg30-{foil}', f'avg7-{foil}'), (f'trend-{foil}', f'avg7-{foil}')):
        amount = cents(product.get(field))
        if amount is not None:
            avg7 = cents(product.get(week))
            return [amount, field] if avg7 is None else [amount, field, avg7]
    return None


def fetch_cardmarket(game: int, singles: int, foil: str) -> dict:
    guide = get_json(CARDMARKET.format(game))
    values = {}
    for product in guide['priceGuides']:
        if product.get('idCategory') == singles and (picked := pick_cardmarket(product, foil)):
            values[str(product['idProduct'])] = picked
    return {'date': guide['createdAt'][:10], 'values': values}


def pick_tcgplayer(rows: list[dict]) -> dict[str, list]:
    """One price per product: the first finish in TCGPLAYER_FINISHES that has a market price."""
    best: dict[str, tuple[int, list]] = {}
    for row in rows:
        amount = cents(row.get('marketPrice'))
        if amount is None:
            continue
        finish = row.get('subTypeName') or 'Normal'
        rank = TCGPLAYER_FINISHES.index(finish) if finish in TCGPLAYER_FINISHES else len(TCGPLAYER_FINISHES)
        key = str(row['productId'])
        if key not in best or rank < best[key][0]:
            best[key] = (rank, [amount, finish])
    return {key: value for key, (_rank, value) in best.items()}


def fetch_tcgplayer(category: int) -> dict:
    updated = get(f'{TCGCSV}/last-updated.txt').decode().strip()
    rows = []
    for group in get_json(f'{TCGCSV}/tcgplayer/{category}/groups')['results']:
        time.sleep(0.1)  # requested by TCGCSV's usage guidelines
        rows += get_json(f"{TCGCSV}/tcgplayer/{category}/{group['groupId']}/prices")['results']
    return {'date': updated[:10], 'values': pick_tcgplayer(rows)}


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
    'tcgplayer-pokemon': ('USD', 'tcgplayer', lambda: fetch_tcgplayer(3)),
    'tcgplayer-onepiece': ('USD', 'tcgplayer', lambda: fetch_tcgplayer(68)),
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
    rate, marked `converted`. Identities without any price stay absent.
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
    dates = [sources[name]['date'] for name in SOURCES if sources.get(name)]
    return {
        'schema_version': 2, 'snapshot_date': max(dates) if dates else None,
        'fx': {'USD_EUR': rate, 'date': fx['date'], 'source': 'ECB reference rate via frankfurter.dev'},
        'condition': 'not modelled (market aggregate)',
        'markets': markets,
    }


def load_sources(sources_dir: Path) -> dict[str, dict]:
    return {name: data for name in FETCHERS if (data := read_json(sources_dir / f'{name}.json'))}


# --- history ---------------------------------------------------------------------------------

def shard_of(identity: str, shards: int = HISTORY_SHARDS) -> int:
    """FNV-1a, also implemented in web/src/prices/history.ts."""
    h = 0x811C9DC5
    for byte in identity.encode():
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h % shards


def thin(days: list[str]) -> list[str]:
    """Every day of the recent window, before that the last day of each week."""
    if not days:
        return []
    recent = (date.fromisoformat(days[-1]) - timedelta(days=DAILY_HISTORY_DAYS)).isoformat()
    weekly = {date.fromisoformat(day).isocalendar()[:2]: day for day in days if day < recent}
    return sorted(weekly.values()) + [day for day in days if day >= recent]


def write_history(archive_dir: Path, price_map: dict, out: Path) -> dict | None:
    """Rebuild every shard from the daily archive. Returns what latest.json says about it."""
    shards: list[dict] = [{'dates': {}, 'cards': {}} for _ in range(HISTORY_SHARDS)]
    first = None
    for name in SOURCES:
        products = price_map['products'].get(name, {})
        days = thin(sorted(p.name.removesuffix('.json.gz') for p in (archive_dir / name).glob('*.json.gz')))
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


def step(data: Path, bundle: Path, slot: datetime, now: datetime) -> dict:
    """Fetch the sources that are due, then publish when prices or the live bundle changed."""
    status = read_json(data / 'public/status.json') or {}
    errors, tried = dict(status.get('errors', {})), dict(status.get('tried_at', {}))
    changed = False
    for name in FETCHERS:
        source = read_json(data / 'sources' / f'{name}.json')
        if source and datetime.fromisoformat(source['fetched_at']) >= slot:
            continue
        if name in errors and (now - datetime.fromisoformat(tried[name])).total_seconds() < RETRY_SECONDS:
            continue
        tried[name] = now.isoformat(timespec='seconds')
        try:
            fresh = fetch_source(name, data / 'sources', data / 'archive')
            errors.pop(name, None)
            changed = True
            print(f"{name}: {len(fresh['values'])} values, {fresh['date']}", flush=True)
        except Exception as exc:  # any source problem keeps the last good values
            errors[name] = f'{type(exc).__name__}: {exc}'[:300]
            print(f'{name}: failed, keeping the last values ({errors[name]})', flush=True)
    version = bundle_version(bundle)
    result = {**status, 'errors': errors, 'tried_at': tried}
    if version is None:
        result['errors']['publish'] = 'the live bundle has no price-map.json'
    elif changed or version != status.get('bundle') or 'publish' in errors:
        try:
            result.update(publish(data, bundle), bundle=version, published_at=now.isoformat(timespec='seconds'))
            errors.pop('publish', None)
            print(f"published {result['snapshot_date']} for bundle {version}: {result['priced']}", flush=True)
        except Exception as exc:
            errors['publish'] = f'{type(exc).__name__}: {exc}'[:300]
            print(f"publish failed ({errors['publish']})", flush=True)
    result['dates'] = {name: s['date'] for name, s in load_sources(data / 'sources').items()} if changed else status.get('dates', {})
    if result != status:
        write_json(data / 'public/status.json', result)
    return result


def last_slot(now: datetime, run_at: str) -> datetime:
    hour, minute = map(int, run_at.split(':'))
    slot = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return slot if slot <= now else slot - timedelta(days=1)


def serve(data: Path, bundle: Path, run_at: str) -> None:
    print(f'price service: daily after {run_at} UTC, data in {data}', flush=True)
    while True:
        now = utcnow()
        step(data, bundle, last_slot(now, run_at), now)
        time.sleep(POLL_SECONDS)


def healthy(data: Path, hours: int = 50) -> bool:
    status = read_json(data / 'public/status.json') or {}
    published = status.get('published_at')
    return bool(published) and utcnow() - datetime.fromisoformat(published) < timedelta(hours=hours)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('serve', 'once', 'health'))
    parser.add_argument('--data', type=Path, default=Path(os.environ.get('DATA_DIR', '/data')))
    parser.add_argument('--bundle', type=Path, default=Path(os.environ.get('BUNDLE_DIR', '/srv/current/bundle')))
    parser.add_argument('--run-at', default=os.environ.get('RUN_AT', '05:00'), help='daily run, UTC HH:MM')
    args = parser.parse_args()
    if args.command == 'health':
        return 0 if healthy(args.data) else 1
    if args.command == 'once':
        now = utcnow()
        status = step(args.data, args.bundle, last_slot(now, args.run_at), now)
        print(json.dumps(status, indent=1))
        return 1 if status['errors'] else 0
    serve(args.data, args.bundle, args.run_at)
    return 0


if __name__ == '__main__':
    sys.exit(main())
