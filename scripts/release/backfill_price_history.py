#!/usr/bin/env python3
"""Seed the price archive with past TCGplayer prices, one day per week (one-off).

TCGCSV keeps daily archives of all TCGplayer prices since 2024-02-08; Cardmarket publishes only
current values. Each archive (2-4 MB) is downloaded once and reduced to the products of one price
per card, in the format the weekly job writes (deploy/scanner/price-service/card_prices.py). Existing
days are skipped, so an interrupted run resumes. Extraction needs a `tar` with 7z/PPMd support
(bsdtar, the macOS default).

    .env/bin/python scripts/release/backfill_price_history.py     # -> datasets/prices/archive
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'deploy/scanner/price-service'))
import card_prices  # noqa: E402

FIRST = date(2024, 2, 8)
CATEGORIES = {'tcgplayer-pokemon': 3, 'tcgplayer-onepiece': 68, 'tcgplayer-yugioh': 2}


def backfill_day(day: date, archive: Path) -> dict[str, int]:
    url = f'{card_prices.TCGCSV}/archive/tcgplayer/prices-{day.isoformat()}.ppmd.7z'
    with tempfile.TemporaryDirectory() as tmp:
        packed = Path(tmp) / 'prices.7z'
        packed.write_bytes(card_prices.get(url, timeout=120))
        subprocess.run(['tar', '-xf', packed, '-C', tmp], check=True, capture_output=True)
        counts = {}
        for source, category in CATEGORIES.items():
            rows = []
            for file in sorted((Path(tmp) / day.isoformat() / str(category)).glob('*/prices')):
                rows += json.loads(file.read_text())['results']
            values = {product: value[0] for product, value in card_prices.pick_tcgplayer(rows).items()}
            counts[source] = len(values)
            if values:
                card_prices.archive_day(archive, source, day.isoformat(), values)
        return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', type=Path, default=ROOT / 'datasets/prices/archive')
    parser.add_argument('--from', dest='start', type=date.fromisoformat, default=FIRST)
    parser.add_argument('--to', type=date.fromisoformat, default=date.today() - timedelta(days=1))
    args = parser.parse_args()
    day = args.start
    while day <= args.to:
        if not (args.archive / 'tcgplayer-pokemon' / f'{day.isoformat()}.json.gz').exists():
            try:
                print(day, backfill_day(day, args.archive), flush=True)
            except HTTPError as e:
                if e.code != 404:
                    raise
                print(day, 'not in the archive', flush=True)
            time.sleep(1)
        day += timedelta(days=7)


if __name__ == '__main__':
    main()
