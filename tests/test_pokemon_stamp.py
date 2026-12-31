import json
import unittest
from pathlib import Path

import numpy as np

from training.recognition import stamp

TEMPLATE = Path(__file__).resolve().parents[1] / 'models/printing-reader/pokemon-stamp.json'


@unittest.skipUnless(TEMPLATE.exists(), 'stamp template is not checked out')
class PokemonStampTest(unittest.TestCase):
    def setUp(self):
        import base64
        data = json.loads(TEMPLATE.read_text())
        self.cards = data['cards']
        self.template = np.frombuffer(base64.b64decode(data['template']), np.uint8).reshape(data['height'], data['width'])
        self.forms = stamp.templates(self.template.astype(np.float32))

    def card(self, place=None, light=120, shift=(0, 0), border=20):
        image = np.full((stamp.CARD[1], stamp.CARD[0], 3), (235, 200, 60), np.uint8)
        image[border:-border, border:-border] = light
        if place:
            x, y = stamp.PLACES[place][0] + shift[0], stamp.PLACES[place][1] + shift[1]
            image[y:y + stamp.SIZE[1], x:x + stamp.SIZE[0]] = (self.template * (light / 255))[..., None].astype(np.uint8)
        return image

    def test_finds_the_stamp_in_every_place_and_beside_it(self):
        for place in stamp.PLACES:
            for shift in ((0, 0), (12, -9)):
                self.assertEqual(stamp.read_stamp(self.card(place, shift=shift), place, self.forms), '1st Edition')

    def test_an_empty_place_counts_only_when_a_stamp_would_show(self):
        self.assertEqual(stamp.read_stamp(self.card(), 'left', self.forms), 'Unlimited')
        self.assertIsNone(stamp.read_stamp(self.card(light=250), 'left', self.forms))
        glare = self.card()
        glare[440:490, 20:60] = 255
        self.assertIsNone(stamp.read_stamp(glare, 'left', self.forms))

    def test_a_cut_off_or_wrongly_framed_card_stays_open(self):
        for place in stamp.PLACES:
            self.assertEqual(stamp.read_stamp(self.card(), place, self.forms), 'Unlimited')
            self.assertIsNone(stamp.read_stamp(self.card(border=60), place, self.forms))
            self.assertIsNone(stamp.read_stamp(np.full_like(self.card(), 120), place, self.forms))

    def test_only_sets_with_a_first_edition_are_read(self):
        self.assertEqual({c.rsplit('-', 1)[0] for c in self.cards}, set(stamp.SETS))
        self.assertEqual(self.cards['neo1-9'], 'left')


if __name__ == '__main__':
    unittest.main()
