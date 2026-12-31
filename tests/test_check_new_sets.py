import unittest

from scripts.catalog.check_new_sets import missing_one_piece, missing_pokemon


class CheckNewSetsTest(unittest.TestCase):
    def test_one_piece_series_are_compared_by_their_codes(self):
        labels = ['BOOSTER PACK\n -A- [OP-01]', 'BOOSTER PACK -B- [OP-18]', 'BOOSTER -C- [OP14-EB04]', 'STARTER DECK [ST-1]', 'Promotion card']
        self.assertEqual(missing_one_piece(labels, {'OP01', 'OP14', 'ST01'}), ['BOOSTER PACK -B- [OP-18]', 'BOOSTER -C- [OP14-EB04]'])

    def test_pocket_and_enrolled_pokemon_sets_are_left_out(self):
        self.assertEqual(missing_pokemon([{'id': s} for s in ('base1', 'me06', 'A1')], {'A1'}, {'base1'}), ['me06'])


if __name__ == '__main__':
    unittest.main()
