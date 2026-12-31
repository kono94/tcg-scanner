"""Shop products of cards: the checks behind scripts/release/update_prices.py."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'deploy/scanner/price-service')]
import card_prices as cp  # noqa: E402
from scripts.release.onepiece_products import match_onepiece_cardmarket  # noqa: E402
from scripts.release.pokemon_products import match_pokemon_cardmarket, product_name, settle_with_reports  # noqa: E402


def product(number, name, expansion=1):
    return {'idProduct': number, 'name': name, 'idExpansion': expansion}


class PokemonProducts(unittest.TestCase):
    names = {'s-1': 'Abra', 's-2': 'Terapagos', 's-3': 'Mew', 's-4': 'Onix'}
    products = [product(101, 'Abra [Hit]'), product(102, 'Terapagos [Charge | Tackle]'), product(103, 'Mew [Psy]'),
                product(104, 'Onix [Rock]'), product(900, 'Terapagos [Charge | Tackle]')]

    def match(self, listed, us=None, eu=None, products=None, moves=None, names=None):
        return match_pokemon_cardmarket(names or self.names, products or self.products, listed, moves or {}, us or {}, eu or {})

    def test_a_later_special_print_is_replaced_by_the_product_between_the_neighbours(self):
        matched, how = self.match({'s-1': 101, 's-2': 900, 's-3': 103, 's-4': 104})
        self.assertEqual((matched['s-2'], how['s-2'], how['s-1']), (102, 'corrected', 'confirmed'))

    def test_a_missing_product_is_added(self):
        matched, how = self.match({'s-1': 101, 's-3': 103, 's-4': 104})
        self.assertEqual((matched['s-2'], how['s-2']), (102, 'added'))

    def test_a_correction_that_makes_the_markets_contradict_each_other_stays_open(self):
        _, how = self.match({'s-1': 101, 's-2': 900, 's-3': 103, 's-4': 104}, us={'s-2': 5000}, eu={900: 5000, 102: 7})
        self.assertEqual(how['s-2'], 'unsure')

    def test_attacks_tell_cards_of_one_name_apart(self):
        names = {'s-1': 'Arcanine', 's-2': 'Arcanine'}
        products = [product(1, 'Arcanine [Blaze]'), product(2, 'Arcanine [Crunch]')]
        matched, _ = self.match({'s-1': 1, 's-2': 1}, products=products, names=names, moves={'s-1': ['Blaze'], 's-2': ['Crunch']})
        self.assertEqual(matched, {'s-1': 1, 's-2': 2})

    def test_no_product_is_used_twice(self):
        names = {'s-1': 'Ponyta', 's-2': 'Ponyta'}
        matched, how = self.match({'s-1': 1, 's-2': 1}, products=[product(1, 'Ponyta [Run]')], names=names)
        self.assertEqual((matched, how), ({}, {'s-1': 'unsure', 's-2': 'unsure'}))

    def test_names_as_cardmarket_writes_them(self):
        self.assertEqual(product_name('Dragonair Lv.32 (Delta Species) [Slam | Rage]'), 'dragonair')


class SecondOpinion(unittest.TestCase):
    def settle(self, matched, how, listed, us=None, eu=None):
        settle_with_reports(matched, how, listed, {'right': {'p-1': 10}, 'wrong': ['p-2']}, set(range(100)), us or {}, eu or {})
        return matched, how

    def test_a_reported_product_settles_an_open_card(self):
        self.assertEqual(self.settle({'p-1': 5}, {'p-1': 'unsure'}, {'p-1': 5}), ({'p-1': 10}, {'p-1': 'reported'}))

    def test_a_listed_product_without_a_report_holds_unless_the_markets_contradict(self):
        self.assertEqual(self.settle({'p-3': 7}, {'p-3': 'unsure'}, {'p-3': 7})[1], {'p-3': 'confirmed'})
        self.assertEqual(self.settle({'p-3': 7}, {'p-3': 'unsure'}, {'p-3': 7}, {'p-3': 5000}, {7: 10})[1], {'p-3': 'unsure'})

    def test_a_reported_mistake_without_a_right_product_stays_open(self):
        self.assertEqual(self.settle({'p-2': 7}, {'p-2': 'unsure'}, {'p-2': 7})[1], {'p-2': 'unsure'})

    def test_what_a_person_looked_up_wins(self):
        self.assertEqual(self.settle({'p-1': 5}, {'p-1': 'looked up'}, {'p-1': 5}), ({'p-1': 5}, {'p-1': 'looked up'}))


class OnePieceProducts(unittest.TestCase):
    def test_tournament_cards_leave_the_winner_product_to_the_winner_card(self):
        codes = ['EB02-019', 'OP05-037', 'OP09-108']
        products = [product(10 + i, f'X ({c})', 6677) for i, c in enumerate(codes)] + [product(20 + i, f'X ({c})', 6684) for i, c in enumerate(codes)]
        releases = {**{c + '_p1': 'Tournament Pack' for c in codes}, **{c + '_p2': 'Winner Pack' for c in codes}}
        us = {**{c + '_p1': 25 for c in codes}, **{c + '_p2': 1500 for c in codes}}
        eu = {**{10 + i: 21 for i in range(3)}, **{20 + i: 2500 for i in range(3)}}
        matched, how = match_onepiece_cardmarket(releases, products, {c + '_p1': 20 + i for i, c in enumerate(codes)}, us, eu)
        self.assertEqual([matched['EB02-019_p1'], matched['EB02-019_p2']], [10, 20])
        self.assertEqual([how['EB02-019_p1'], how['EB02-019_p2']], ['corrected', 'added'])


class Ranges(unittest.TestCase):
    def compose(self, eu, us, unsure):
        price_map = {'products': {'cardmarket-pokemon': {'pokemon:en:a-1': 1, 'pokemon:de:a-1': 1}, 'tcgplayer-pokemon': {'pokemon:en:a-1': 2} if us else {}},
                     'unsure': ['pokemon:en:a-1', 'pokemon:de:a-1'] if unsure else []}
        sources = {name: {'date': '2026-12-31', 'values': v} for name, v in (
            ('fx', {'USD_EUR': 0.5}), ('cardmarket-pokemon', {'1': [eu, 'avg30', eu]}), ('tcgplayer-pokemon', {'2': [us, 'Normal']}))}
        markets = cp.compose(price_map, sources)['markets']
        return markets['EUR']['quotes'], markets['USD']['quotes']

    def test_an_unsure_product_gets_the_range_of_both_markets_in_every_language(self):
        eur, usd = self.compose(11300, 80, True)
        for identity in ('pokemon:en:a-1', 'pokemon:de:a-1'):
            self.assertEqual((eur[identity]['amount'], eur[identity]['high']), (0.4, 113.0))
            self.assertEqual((usd[identity]['amount'], usd[identity]['high']), (0.8, 226.0))

    def test_a_confirmed_product_is_not_questioned_by_a_far_lower_american_price(self):
        eur, usd = self.compose(14687, 53, False)
        self.assertEqual((eur['pokemon:en:a-1']['amount'], 'high' in eur['pokemon:en:a-1']), (146.87, False))
        self.assertIn('high', usd['pokemon:en:a-1'])

    def test_a_far_higher_american_price_opens_the_range(self):
        eur, _ = self.compose(1773, 52294, False)
        self.assertEqual((eur['pokemon:en:a-1']['amount'], eur['pokemon:en:a-1']['high']), (17.73, 261.47))

    def test_without_a_second_price_it_is_unverified(self):
        eur, _ = self.compose(500, None, True)
        self.assertTrue(eur['pokemon:en:a-1']['unverified'] and eur['pokemon:de:a-1']['unverified'])


if __name__ == '__main__':
    unittest.main()
