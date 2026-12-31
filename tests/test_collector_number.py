import json
import unittest
from pathlib import Path

import numpy as np

from training.recognition import collector_number

ROOT = Path(__file__).resolve().parents[1]
FOLDER, GALLERY = ROOT / 'models/printing-reader', ROOT / 'datasets/curated/recognition/gallery/pokemon/en'
CHARS = ['', *'0123456789/ ab']


def strip(text):
    """Log probabilities of a strip that clearly shows `text`."""
    rows = np.full((2 * len(text) + 1, len(CHARS)), np.log(1e-4))
    rows[::2, 0] = np.log(.9)
    for i, c in enumerate(text):
        rows[2 * i + 1, CHARS.index(c)] = np.log(.9)
    return rows


class CollectorNumberTest(unittest.TestCase):
    def test_numbers_are_formatted_as_printed(self):
        totals = {'base1': 102, 'swsh6': 198, 'sv04.5': 91, 'sm1': 149, 'swshp': 307, 'ecard2': 147}
        cards = {'base1-4': '4/102', 'swsh6-22': '022/198', 'sv04.5-007': '007/091', 'sm1-65': '65/149', 'swshp-SWSH01': None, 'swshp-12': None, 'ecard2-H1': None, 'xy1-1': None}
        self.assertEqual({c: collector_number.printed_number(c, totals) for c in cards}, cards)
        self.assertEqual([collector_number.on_the_left(c) for c in ('sm1-65', 'sv04.5-007', 'me02-1', 'xy12-1', 'base1-4')], [True, True, True, False, False])

    def test_a_number_counts_inside_text_but_not_inside_a_longer_number(self):
        def gap(shown, number):
            return collector_number.gap(strip(shown), [CHARS.index(c) for c in number], [CHARS.index(d) for d in '0123456789'])
        self.assertAlmostEqual(gap('ab 4/102 b', '4/102'), 0, 4)
        self.assertAlmostEqual(gap('11/110', '11/110'), 0, 4)
        for shown in ('14/102', '4/1020', 'ab'):
            self.assertGreater(gap(shown, '4/102'), 5, shown)

    @unittest.skipUnless((FOLDER / 'reader.onnx').exists() and (GALLERY / 'base4-4').exists(), 'reader or references are not checked out')
    def test_reads_references_of_one_picture(self):
        import cv2
        import onnxruntime as ort
        reader = collector_number.NumberReader(ort.InferenceSession(str(FOLDER / 'reader.onnx'), providers=['CPUExecutionProvider']), json.loads((FOLDER / 'reader.json').read_text())['characters'])
        numbers = {'4/102': False, '4/130': False, '3/110': False}
        for card, printed in (('base1-4', '4/102'), ('base4-4', '4/130'), ('lc-3', '3/110'), ('sm1-65', None)):
            image = next(p for p in (GALLERY / card).iterdir() if p.suffix != '.json')
            self.assertEqual(reader.read(cv2.resize(cv2.imread(str(image)), collector_number.CARD, interpolation=cv2.INTER_CUBIC), numbers)['number'], printed, card)


if __name__ == '__main__':
    unittest.main()
