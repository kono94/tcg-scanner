from datetime import datetime, timedelta, timezone

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deploy/scanner/price-service'))
import card_prices as cp  # noqa: E402

SHARDS = [496, 428]
NOW = datetime(2026, 12, 23, 6, 0, tzinfo=timezone.utc)
PRICE_MAP = {'schema_version': 1, 'products': {
    'cardmarket-pokemon': {'pokemon:en:a-1': 11, 'pokemon:de:a-1': 11, 'pokemon:en:a-2': 12},
    'tcgplayer-pokemon': {'pokemon:en:a-1': 21, 'pokemon:en:a-3': 23},
    'ygoprodeck': {'yugioh:en:LOB-001:UR': 'yugioh:en:LOB-001:UR'},
}}


def source(values, day='2026-12-23'):
    return {'date': day, 'values': values}


def fetchers(**overrides):
    good = {
        'cardmarket-pokemon': lambda: source({'11': [150, 'avg30', 180]}),
        'cardmarket-onepiece': lambda: source({'99': [100, 'avg30']}),
        'tcgplayer-pokemon': lambda: source({'21': [200, 'Normal'], '23': [1000, 'Holofoil']}, '2026-12-22'),
        'tcgplayer-onepiece': lambda: source({'98': [100, 'Normal']}, '2026-12-22'),
        'ygoprodeck': lambda: source({'yugioh:en:LOB-001:UR': [5000, 'set_price']}),
        'fx': lambda: source({'USD_EUR': 0.5}),
    }
    return mock.patch.dict(cp.FETCHERS, {**good, **overrides})


class PickingTest(unittest.TestCase):
    def test_cardmarket_prefers_the_30_day_average_and_falls_back_to_foil(self):
        self.assertEqual(cp.pick_cardmarket({'avg1': 9, 'avg7': 2, 'avg30': 1.5, 'trend': 3}, 'holo'), [150, 'avg30', 200])
        self.assertEqual(cp.pick_cardmarket({'avg30': None, 'trend': 3}, 'holo'), [300, 'trend'])
        self.assertEqual(cp.pick_cardmarket({'avg30': 0, 'trend': None, 'avg30-foil': 4, 'avg7-foil': 5}, 'foil'), [400, 'avg30-foil', 500])
        self.assertIsNone(cp.pick_cardmarket({'avg30': 0, 'low': 2}, 'holo'))

    def test_tcgplayer_uses_one_finish_per_product_and_skips_missing_prices(self):
        rows = [{'productId': 1, 'subTypeName': 'Reverse Holofoil', 'marketPrice': 3}, {'productId': 1, 'subTypeName': 'Normal', 'marketPrice': 1},
                {'productId': 2, 'subTypeName': 'Normal', 'marketPrice': None}, {'productId': 2, 'subTypeName': 'Foil', 'marketPrice': 7},
                {'productId': 3, 'subTypeName': 'Normal', 'marketPrice': 0}]
        self.assertEqual(cp.pick_tcgplayer(rows), {'1': [100, 'Normal'], '2': [700, 'Foil']})

    def test_yugioh_printing_identity(self):
        self.assertEqual(cp.printing_id({'set_code': 'LOB-001', 'set_rarity_code': '(UR)'}), 'yugioh:en:LOB-001:UR')
        self.assertEqual(cp.printing_id({'set_code': 'LOB-001', 'rarity': 'Ultra Rare'}), 'yugioh:en:LOB-001:UltraRare')
        self.assertIsNone(cp.printing_id({'set_code': '', 'set_rarity_code': '(UR)'}))


class ComposeTest(unittest.TestCase):
    def test_markets_conversions_and_unknown_prices(self):
        with fetchers():
            snapshot = cp.compose(PRICE_MAP, {name: fetch() for name, fetch in cp.FETCHERS.items()})
        eur, usd = snapshot['markets']['EUR']['quotes'], snapshot['markets']['USD']['quotes']
        self.assertEqual(eur['pokemon:en:a-1'], {'amount': 1.5, 'basis': 'cardmarket:avg30', 'avg7': 1.8})
        self.assertEqual(eur['pokemon:de:a-1'], eur['pokemon:en:a-1'])
        self.assertEqual(usd['pokemon:en:a-1'], {'amount': 2.0, 'basis': 'tcgplayer:Normal'})
        self.assertEqual((eur['pokemon:en:a-3']['amount'], eur['pokemon:en:a-3']['converted']['from']), (5.0, 'USD'))
        self.assertEqual((usd['pokemon:de:a-1']['amount'], usd['pokemon:de:a-1']['converted']['from']), (3.0, 'EUR'))
        self.assertEqual(eur['yugioh:en:LOB-001:UR']['amount'], 25.0)
        self.assertNotIn('pokemon:en:a-2', eur)  # mapped, but without a price today
        self.assertNotIn('pokemon:en:a-2', usd)
        self.assertEqual(snapshot['snapshot_date'], '2026-12-23')
        self.assertEqual(snapshot['markets']['USD']['as_of'], {'tcgplayer': '2026-12-22', 'ygoprodeck': '2026-12-23'})


class HistoryTest(unittest.TestCase):
    def test_shard_matches_the_app(self):
        # web/tests/prices.test.ts pins the same values.
        self.assertEqual([cp.shard_of(i, 512) for i in ('pokemon:en:swsh3-136', 'onepiece:en:OP01-120_p1')], SHARDS)

    def test_history_is_rebuilt_from_the_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, out = Path(tmp) / 'archive', Path(tmp) / 'history'
            cp.archive_day(archive, 'cardmarket-pokemon', '2026-12-22', {'11': 100, '777': 5})
            cp.archive_day(archive, 'cardmarket-pokemon', '2026-12-23', {'12': 300})
            info = cp.write_history(archive, PRICE_MAP, out)
            self.assertEqual(info, {'shards': 512, 'since': '2026-12-22'})
            shard = cp.read_json(out / f"{cp.shard_of('pokemon:de:a-1')}.json")
            self.assertEqual(shard['dates']['cardmarket-pokemon'], ['2026-12-22', '2026-12-23'])
            self.assertEqual(shard['cards']['pokemon:de:a-1'], {'cardmarket-pokemon': [100, None]})
            self.assertEqual(len(list(out.glob('*.json'))), 512)


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data, self.bundle = Path(self.tmp.name) / 'data', Path(self.tmp.name) / 'bundle'
        self.release('v1')
        patcher = mock.patch.object(cp, 'utcnow', lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.now = NOW

    def release(self, version, price_map=PRICE_MAP):
        cp.write_json(self.bundle / 'manifest.json', {'version': version})
        cp.write_json(self.bundle / 'price-map.json', price_map)

    def step(self, **kwargs):
        with mock.patch('builtins.print'):
            return cp.step(self.data, self.bundle, self.now, **kwargs)

    def latest(self):
        return cp.read_json(self.data / 'public/latest.json')

    def test_fetches_once_per_week_and_archives(self):
        calls = []
        with fetchers(fx=lambda: calls.append(1) or source({'USD_EUR': 0.5})):
            status = self.step()
            self.now += timedelta(days=6, hours=23)
            self.assertEqual(self.step(), status)
            self.assertEqual(len(calls), 1)
            self.now += timedelta(hours=1)
            self.step()
            self.assertEqual(len(calls), 2)
            self.step(force=True)
        self.assertEqual(len(calls), 3)
        self.assertEqual(status['errors'], {})
        self.assertEqual(status['priced'], {'USD': 3, 'EUR': 2})
        self.assertEqual(self.latest()['history'], {'shards': 512, 'since': '2026-12-22'})
        self.assertTrue((self.data / 'archive/cardmarket-pokemon/2026-12-23.json.gz').exists())

    def test_a_failed_source_keeps_its_last_values_until_the_next_run(self):
        with fetchers():
            self.step()
        self.now += timedelta(days=7)
        broken = mock.Mock(side_effect=OSError('down'))
        with fetchers(**{'cardmarket-pokemon': broken}):
            status = self.step()
            self.now += timedelta(days=1)
            self.step()
        self.assertEqual(broken.call_count, 1)
        self.assertIn('OSError', status['errors']['cardmarket-pokemon'])
        self.assertEqual(self.latest()['markets']['EUR']['quotes']['pokemon:en:a-1']['amount'], 1.5)
        self.now += timedelta(days=6)
        with fetchers():
            self.assertEqual(self.step()['errors'], {})

    def test_a_deleted_status_file_republishes_without_downloading(self):
        with fetchers():
            self.step()
        (self.data / 'public/status.json').unlink()
        (self.data / 'public/latest.json').unlink()
        self.now += timedelta(days=1)
        with mock.patch.dict(cp.FETCHERS, {name: mock.Mock(side_effect=AssertionError) for name in cp.FETCHERS}):
            self.assertEqual(self.step()['errors'], {})
        self.assertIsNotNone(self.latest())

    def test_health_fails_when_a_run_is_overdue(self):
        self.assertFalse(cp.healthy(self.data))
        with fetchers():
            self.step()
        self.now += timedelta(days=7)
        self.assertTrue(cp.healthy(self.data))
        self.now += timedelta(days=2)
        self.assertFalse(cp.healthy(self.data))

    def test_a_shrunken_download_is_rejected(self):
        many = {str(i): [100, 'avg30'] for i in range(10)}
        with fetchers(**{'cardmarket-pokemon': lambda: source(many)}):
            self.step()
        self.now += timedelta(days=7)
        with fetchers():
            self.assertIn('only 1 prices', self.step()['errors']['cardmarket-pokemon'])
        self.assertEqual(len(cp.read_json(self.data / 'sources/cardmarket-pokemon.json')['values']), 10)

    def test_a_new_release_is_published_without_downloading_again(self):
        with fetchers():
            self.step()
        products = {**PRICE_MAP['products'], 'cardmarket-onepiece': {'onepiece:en:OP01-001': 99}}
        self.release('v2', {'schema_version': 1, 'products': products})
        self.now += timedelta(minutes=5)
        with mock.patch.dict(cp.FETCHERS, {name: mock.Mock(side_effect=AssertionError) for name in cp.FETCHERS}):
            self.assertEqual(self.step()['errors'], {})
        self.assertEqual(self.latest()['markets']['EUR']['quotes']['onepiece:en:OP01-001']['amount'], 1.0)

    def test_a_bundle_without_a_map_still_archives_prices(self):
        (self.bundle / 'price-map.json').unlink()
        with fetchers():
            self.assertIn('publish', self.step()['errors'])
        self.assertTrue((self.data / 'archive/cardmarket-pokemon/2026-12-23.json.gz').exists())
        self.assertIsNone(self.latest())
        self.release('v2')
        self.now += timedelta(minutes=5)
        with fetchers():
            self.assertEqual(self.step()['errors'], {})
        self.assertIsNotNone(self.latest())


if __name__ == '__main__':
    unittest.main()
