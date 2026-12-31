import unittest

from scripts.catalog.sync_onepiece_gallery import BASE, parse_cards


def page(*card_ids):
    return ''.join(f'<dl class="modalCol" id="{i}"><div class="cardName">Card {i}</div>'
                   f'<img class="lazy" data-src="../images/cardlist/card/{i}.png?261225"></dl>' for i in card_ids)


class OnePieceCardListTests(unittest.TestCase):
    def parse(self, *card_ids):
        return parse_cards(page(*card_ids), {'series_value': '569302', 'series_label': 'TEST [PRB-02]'}, f'{BASE}/cardlist/')

    def test_every_official_id_prefix_is_a_card(self):
        ids = ['OP18-001', 'ST37-001_p1', 'EB05-001', 'PRB02-018_p2', 'PEB01-001', 'P-162']
        records = self.parse(*ids)
        self.assertEqual([r['card_id'] for r in records], ids)
        self.assertEqual([r['set_id'] for r in records], ['OP18', 'ST37', 'EB05', 'PRB02', 'PEB01', 'P'])
        self.assertEqual(records[3]['catalog_identity'], 'onepiece:en:PRB02-018_p2')
        self.assertEqual(records[3]['source_image_url'], f'{BASE}/images/cardlist/card/PRB02-018_p2.png?261225')

    def test_reprints_and_unknown_ids_are_left_out(self):
        self.assertEqual(self.parse('OP01-006_r1', 'P-085_r2', 'XYZ01-001', 'OP18-001/../x'), [])


if __name__ == '__main__':
    unittest.main()
