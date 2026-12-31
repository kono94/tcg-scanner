from datetime import datetime, timedelta, timezone

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deploy/scanner/price-service'))
import card_prices as cp  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/release'))
from update_prices import match_yugioh_cardmarket, match_yugioh_products  # noqa: E402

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
        'cardmarket-yugioh': lambda: source({'96': [100, 'avg30']}),
        'tcgplayer-pokemon': lambda: source({'21': [200, 'Normal'], '23': [1000, 'Holofoil']}, '2026-12-22'),
        'tcgplayer-onepiece': lambda: source({'98': [100, 'Normal']}, '2026-12-22'),
        'tcgplayer-yugioh': lambda: source({'97': [100, 'Unlimited']}, '2026-12-22'),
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

    def test_a_first_edition_represents_a_card_only_when_nothing_else_is_priced(self):
        rows = [{'productId': 1, 'subTypeName': '1st Edition', 'marketPrice': 80}, {'productId': 1, 'subTypeName': 'Unlimited', 'marketPrice': 5},
                {'productId': 2, 'subTypeName': '1st Edition', 'marketPrice': 9}, {'productId': 2, 'subTypeName': 'Unlimited', 'marketPrice': None}]
        self.assertEqual(cp.pick_tcgplayer(rows), {'1': [500, 'Unlimited'], '2': [900, '1st Edition']})
        self.assertEqual(cp.tcgplayer_finishes(rows), {'1': {'Unlimited': 500, '1st Edition': 8000}, '2': {'1st Edition': 900}})

    def test_yugioh_printing_identity(self):
        self.assertEqual(cp.printing_id({'set_code': 'LOB-001', 'set_rarity_code': '(UR)'}), 'yugioh:en:LOB-001:UR')
        self.assertEqual(cp.printing_id({'set_code': 'LOB-001', 'rarity': 'Ultra Rare'}), 'yugioh:en:LOB-001:UltraRare')
        self.assertIsNone(cp.printing_id({'set_code': '', 'set_rarity_code': '(UR)'}))


class YugiohCardmarketTest(unittest.TestCase):
    @staticmethod
    def printing(code, rarity, name):
        return {'id': f'yugioh:en:{code}:{rarity}', 'set_code': code, 'rarity': rarity, 'name': name}

    def match(self, printings, products, us=None, eu=None):
        rows = [{'idProduct': i, 'name': n, 'idExpansion': e} for i, n, e in products]
        return match_yugioh_cardmarket(printings, rows, us or {}, eu or {})

    def test_the_set_with_the_same_versions_wins_over_a_later_print(self):
        cards = [self.printing('EOJ-EN001', 'C', 'Alpha'), self.printing('EOJ-EN002', 'R', 'Beta'), self.printing('EOJ-EN002', 'UtR', 'Beta')]
        products = [(1, 'Alpha', 10), (2, 'Beta', 10), (3, 'Beta', 10), (4, 'Alpha', 20), (5, 'Beta', 20)]
        us, eu = {'yugioh:en:EOJ-EN002:R': 60, 'yugioh:en:EOJ-EN002:UtR': 1100}, {'2': 530, '3': 22}
        self.assertEqual(self.match(cards, products, us, eu), {'yugioh:en:EOJ-EN001:C': 1, 'yugioh:en:EOJ-EN002:R': 3, 'yugioh:en:EOJ-EN002:UtR': 2})
        # Without prices the rarities cannot be told apart.
        self.assertEqual(self.match(cards, products), {'yugioh:en:EOJ-EN001:C': 1})

    def test_equal_sets_use_the_original(self):
        self.assertEqual(self.match([self.printing('AB-EN001', 'C', 'Alpha')], [(7, 'Alpha', 30), (5, 'Alpha', 12)]), {'yugioh:en:AB-EN001:C': 5})

    def test_regional_codes_and_contradicting_prices_stay_open(self):
        regional = [self.printing('MRD-001', 'C', 'Alpha'), self.printing('MRD-E001', 'C', 'Alpha')]
        self.assertEqual(self.match(regional, [(1, 'Alpha', 1), (2, 'Alpha', 1)], {r['id']: 100 for r in regional}, {'1': 90, '2': 95}), {})
        card = [self.printing('EM1-EN001', 'UR', 'Alpha')]
        self.assertEqual(self.match(card, [(1, 'Alpha', 1)], {card[0]['id']: 4888}, {'1': 53}), {})
        self.assertEqual(self.match(card, [(1, 'Alpha', 1)], {card[0]['id']: 200}, {'1': 15}), {card[0]['id']: 1})

    def test_undocumented_foil_columns_are_not_used(self):
        self.assertIsNone(cp.pick_cardmarket({'avg30': None, 'trend': None, 'avg30-foil': 3}, None))
        self.assertEqual(cp.pick_cardmarket({'avg30': 1, 'avg30-foil': 3}, None), [100, 'avg30'])


class YugiohProductTest(unittest.TestCase):
    def match(self, printings, products):
        return match_yugioh_products([{'id': i, 'set_code': c, 'name': n, 'rarity': r} for i, c, n, r in printings],
                                     [{'productId': i, 'number': c, 'name': n, 'rarity': r} for i, c, n, r in products])

    def test_set_code_and_rarity_pick_the_product(self):
        self.assertEqual(self.match([('a', 'RA01-EN001', 'X', 'Super Rare'), ('b', 'RA01-EN001', 'X', "Collector's Rare")],
                                    [(1, 'RA01-EN001', 'X', 'Super Rare'), (2, 'RA01-EN001', "X (PCR)", "Prismatic Collector's Rare")]), {'a': 1, 'b': 2})

    def test_a_different_rarity_name_is_accepted_only_for_a_single_printing(self):
        self.assertEqual(self.match([('a', 'S-1', 'X', 'New')], [(1, 'S-1', 'X', 'Rare')]), {'a': 1})
        self.assertEqual(self.match([('a', 'S-1', 'X', 'New')], [(1, 'S-1', 'X', 'Rare'), (2, 'S-1', 'X', 'Ultra Rare')]), {})

    def test_alternate_products_need_the_plain_name(self):
        products = [(1, 'S-1', 'X', 'Rare'), (2, 'S-1', 'X (Prize Card)', 'Rare')]
        self.assertEqual(self.match([('a', 'S-1', 'X', 'Rare')], products), {'a': 1})
        self.assertEqual(self.match([('a', 'S-1', 'Y', 'Rare')], products), {})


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


    def test_every_finish_is_kept_and_estimates_are_marked(self):
        price_map = {'products': {'cardmarket-pokemon': {'pokemon:en:a-1': 11, 'pokemon:de:a-1': 11},
                                  'tcgplayer-pokemon': {'pokemon:en:a-1': 21}, 'tcgplayer-yugioh': {'yugioh:en:LOB-001:UR': 31},
                                  'ygoprodeck': {'yugioh:en:LOB-001:UR': 'yugioh:en:LOB-001:UR'}}}
        sources = {
            'fx': source({'USD_EUR': 0.5}),
            'cardmarket-pokemon': {**source({'11': [150, 'avg30']}), 'finishes': {'11': {'foil': 400}}},
            'tcgplayer-pokemon': {**source({'21': [200, 'Unlimited']}), 'finishes': {'21': {'Unlimited': 200, 'Reverse Holofoil': 700, '1st Edition': 9000}}},
            'tcgplayer-yugioh': {**source({'31': [6000, 'Unlimited']}), 'finishes': {'31': {'Unlimited': 6000, '1st Edition': 60000}}},
            'ygoprodeck': source({'yugioh:en:LOB-001:UR': [5000, 'set_price']}),
        }
        snapshot = cp.compose(price_map, sources)
        usd, eur = snapshot['markets']['USD']['quotes'], snapshot['markets']['EUR']['quotes']
        self.assertEqual(usd['pokemon:en:a-1'], {'amount': 2.0, 'basis': 'tcgplayer:Unlimited', 'finish': 'Unlimited',
                                                 'finishes': {'Reverse Holofoil': {'amount': 7.0}, '1st Edition': {'amount': 90.0}}})
        expected = {'Reverse Holofoil': {'amount': 4.0}, '1st Edition': {'amount': 45.0, 'converted': True}}
        self.assertEqual((eur['pokemon:en:a-1']['amount'], eur['pokemon:en:a-1']['finishes']), (1.5, expected))
        # Same card in German: the editions exist, priced from the English card.
        self.assertEqual(eur['pokemon:de:a-1']['finishes'], expected)
        self.assertEqual(usd['pokemon:de:a-1']['finishes']['1st Edition'], {'amount': 90.0})
        self.assertEqual((usd['yugioh:en:LOB-001:UR']['amount'], usd['yugioh:en:LOB-001:UR']['basis']), (60.0, 'tcgplayer:Unlimited'))
        self.assertEqual(eur['yugioh:en:LOB-001:UR']['finishes'], {'1st Edition': {'amount': 300.0, 'converted': True}})

    def test_shadowless_and_first_edition_base_set_are_versions_of_the_english_card(self):
        price_map = {'products': {'tcgplayer-pokemon': {'pokemon:en:base1-4': 1, 'pokemon:en:base1-10': 2}, 'cardmarket-pokemon': {'pokemon:de:base1-4': 9},
                                  'tcgplayer-pokemon-shadowless': {'pokemon:en:base1-4': 7, 'pokemon:en:base1-10': 8}}}
        found = {'date': '2026-12-29', 'values': {'1': [100000, 'Holofoil'], '2': [3000, 'Holofoil'], '7': [160000, 'Unlimited Holofoil'], '8': [43000, 'Unlimited Holofoil']},
                 'finishes': {'7': {'Unlimited Holofoil': 160000, '1st Edition Holofoil': 900000}}}
        fx = {'date': '2026-12-29', 'values': {'USD_EUR': 0.9}}
        usd = cp.compose(price_map, {'tcgplayer-pokemon': found, 'fx': fx, 'cardmarket-pokemon': {'date': '2026-12-29', 'values': {'9': [30000, 'avg30']}}})['markets']['USD']['quotes']
        self.assertEqual((usd['pokemon:en:base1-4']['finish'], usd['pokemon:en:base1-4']['finishes']),
                         ('Holofoil', {'Shadowless': {'amount': 1600.0}, '1st Edition': {'amount': 9000.0}}))
        self.assertEqual(usd['pokemon:en:base1-10']['finishes'], {'Shadowless': {'amount': 430.0}})
        self.assertNotIn('finishes', usd['pokemon:de:base1-4'])

    def test_yugioh_takes_cardmarket_first_and_us_prices_for_editions_and_gaps(self):
        ids = ['yugioh:en:A-EN001:C', 'yugioh:en:A-EN002:C']
        price_map = {'products': {'cardmarket-yugioh': {ids[0]: 1}, 'tcgplayer-yugioh': {ids[0]: 5, ids[1]: 6}}}
        us = {'date': '2026-12-29', 'values': {'5': [100, 'Unlimited'], '6': [200, 'Unlimited']}, 'finishes': {'5': {'Unlimited': 100, '1st Edition': 1000}}}
        eur = cp.compose(price_map, {'cardmarket-yugioh': {'date': '2026-12-31', 'values': {'1': [70, 'avg30']}}, 'tcgplayer-yugioh': us,
                                     'fx': {'date': '2026-12-29', 'values': {'USD_EUR': 0.9}}})['markets']['EUR']['quotes']
        self.assertEqual((eur[ids[0]]['amount'], 'converted' in eur[ids[0]]), (0.7, False))
        self.assertEqual(eur[ids[0]]['finishes'], {'1st Edition': {'amount': 9.0, 'converted': True}})
        self.assertEqual((eur[ids[1]]['amount'], eur[ids[1]]['converted']['from']), (1.8, 'USD'))

    def test_sources_saved_without_finishes_still_compose(self):
        with fetchers():
            snapshot = cp.compose(PRICE_MAP, {name: fetch() for name, fetch in cp.FETCHERS.items()})
        self.assertNotIn('finishes', snapshot['markets']['USD']['quotes']['pokemon:en:a-1'])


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
