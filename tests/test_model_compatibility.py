"""The installed Python stack must reproduce the deployed models' preprocessing and layer names."""
import json
from pathlib import Path
import unittest

import numpy as np

from training.recognition.backbone import encoder_state
from training.recognition.canonical import canonicalize_card, prepare_encoder_input

FIXTURES = Path(__file__).resolve().parents[1] / 'models/browser-export/gpu-20261017/fixtures'


class GoldenPreprocessingTest(unittest.TestCase):
    """Bit-exact, like the TypeScript tests on the same files: an OpenCV upgrade can break this silently."""

    @unittest.skipUnless((FIXTURES / 'encoder.json').exists(), 'fixtures missing: dvc pull models/browser-export/gpu-20261017')
    def test_canonical_card_and_encoder_input(self):
        for fixture in json.loads((FIXTURES / 'encoder.json').read_text())['fixtures']:
            with self.subTest(fixture['name']):
                w, h = fixture['source_size']
                source = np.fromfile(FIXTURES / fixture['source_rgb'], np.uint8).reshape(h, w, 3)
                canonical = canonicalize_card(source, width=224, height=312)
                np.testing.assert_array_equal(canonical.ravel(), np.fromfile(FIXTURES / fixture['canonical_rgb'], np.uint8))
                np.testing.assert_array_equal(prepare_encoder_input(canonical).ravel(), np.fromfile(FIXTURES / fixture['input'], '<f4'))


class EncoderStateTest(unittest.TestCase):
    def test_renames_transformers_4_attention_layers_only(self):
        block = 'backbone.encoder.layer.3.'
        old = {block + 'attention.attention.query.weight': 1, block + 'attention.attention.key.bias': 2,
               block + 'attention.attention.value.weight': 3, block + 'attention.output.dense.bias': 4,
               block + 'mlp.fc1.weight': 5, 'projection.weight': 6}
        new = {block + 'attention.q_proj.weight': 1, block + 'attention.k_proj.bias': 2, block + 'attention.v_proj.weight': 3,
               block + 'attention.o_proj.bias': 4, block + 'mlp.fc1.weight': 5, 'projection.weight': 6}
        self.assertEqual(encoder_state(old), new)
        self.assertEqual(encoder_state(new), new)


if __name__ == '__main__':
    unittest.main()
