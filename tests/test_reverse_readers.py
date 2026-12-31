import json
import unittest
from pathlib import Path

import numpy as np

from training.recognition import foil_pattern, set_logo

FOLDER = Path(__file__).resolve().parents[1] / 'models/printing-reader'


class ReverseHoloReadersTest(unittest.TestCase):
    def test_only_cards_with_the_logo_in_the_region_are_read(self):
        self.assertTrue(set_logo.carries('ex7-69', 'Rattata'))
        self.assertTrue(set_logo.carries('ex16-75', 'Energy Switch'))
        for card, name in (('ex6-69', 'Rattata'), ('dp1-5', 'Lucario'), ('ex7-95', 'R Energy'), ('ex11-104', 'Holon Energy FF')):
            self.assertFalse(set_logo.carries(card, name), name)

    def test_an_unclear_answer_stays_open(self):
        self.assertEqual([set_logo.decide(p) for p in (1, .9, .5, .05, .03, 0)], [True, True, None, None, False, False])

    def test_region_and_input_keep_the_card_scale(self):
        card = np.zeros((440, 315, 3), np.uint8)
        card[160:235, 113:] = 200
        part = set_logo.region(card)
        self.assertEqual(part.shape, (150, 405, 3))
        self.assertGreater(part.mean(), 190)
        self.assertEqual(set_logo.model_input(part).shape, (60, 162, 3))

    @unittest.skipUnless((FOLDER / 'set-logo.json').exists() and (FOLDER / 'foil-pattern.json').exists(), 'readers are not checked out')
    def test_the_exported_readers_run_and_match_their_record(self):
        import hashlib
        import onnxruntime as ort
        for name, output, (width, height) in (('set-logo', 'logo', set_logo.INPUT), ('foil-pattern', 'pattern', foil_pattern.INPUT)):
            info, path = json.loads((FOLDER / f'{name}.json').read_text()), FOLDER / f'{name}.fp16.onnx'
            self.assertEqual(info['sha256'][path.name], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual((info['found'], info['absent']), (set_logo.FOUND, set_logo.ABSENT))
            x = np.full((2, height, width, 3), 120, np.float32)
            self.assertEqual(ort.InferenceSession(str(path), providers=['CPUExecutionProvider']).run([output], {'image': x})[0].shape, (2,))


if __name__ == '__main__':
    unittest.main()
