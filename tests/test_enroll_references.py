import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.catalog.enroll_references import CURATED, EXPORT, RUN, embed, enroll, key
from training.recognition.backbone import sha256_file
from training.recognition.canonical import preprocessing_contract_hash


def encode(pixels):
    """Stand-in encoder: mean colour per image quarter."""
    return np.concatenate([q.mean(axis=(1, 2)) for half in np.split(pixels, 2, axis=1) for q in np.split(half, 2, axis=2)]) + 0.01


class EnrollReferencesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.op = self.root / 'datasets/sources/catalog/onepiece-en-bandai'
        self.poke = self.root / 'datasets/sources/catalog/pokemon-en-tcgdex'
        old = [self.card(self.op, 'OP01-001', 'red'), self.card(self.op, 'OP01-002', 'green')]
        self.sync(old, [])
        curated, run, export = (self.root / p for p in (CURATED, RUN, EXPORT))
        for folder in (curated / 'recognition', run, export):
            folder.mkdir(parents=True)
        references, paths = [], []
        for r in old:
            image = f"recognition/gallery/onepiece/en/{r['card_id']}/reference-{r['image_sha256'][:12]}.png"
            (curated / image).parent.mkdir(parents=True)
            (curated / image).write_bytes((self.op / r['image_path']).read_bytes())
            paths.append(curated / image)
            references.append({'identity': {'card_id': r['card_id'], 'game': 'onepiece', 'language': 'en'}, 'image': image, 'sha256': r['image_sha256']})
        vectors = embed(paths, encode)
        np.save(run / 'gallery_embeddings.npy', vectors)
        vectors.astype('<f2').tofile(export / 'gallery.f16')
        (export / 'encoder.onnx').write_bytes(b'encoder')
        contract = preprocessing_contract_hash()
        self.write(run / 'gallery_index.json', {'encoder_contract': {'preprocessing_sha256': contract}, 'references': references,
                                                'vectors_sha256': sha256_file(run / 'gallery_embeddings.npy')})
        self.write(export / 'gallery.json', {'identities': [key(r['identity']) for r in references], 'dimension': vectors.shape[1], 'rows': 2,
                                             'vectors_sha256': sha256_file(export / 'gallery.f16'), 'encoder_sha256': sha256_file(export / 'encoder.onnx'),
                                             'preprocessing_sha256': contract})
        self.write(export / 'export_report.json', {'gallery': {'path': 'gallery.f16', 'rows': 2}, 'encoder': {'sha256': 'kept'}})
        (export / 'fixtures').mkdir()
        self.write(export / 'fixtures/encoder.json', {'fixtures': [{'embedding_torch_cpu': v.tolist(), 'topk_torch_cpu': [
            {'identity': key(r['identity']), 'index': i, 'score': 1.0}]} for i, (r, v) in enumerate(zip(references, vectors))]})
        self.write(curated / 'recognition/manifest.json', {'gallery': references, 'gallery_reference_count': 2, 'splits': {'val': ['kept']}})
        self.write(curated / 'recognition/exact_reference_aliases.json', {'shared_bytes_across_identities': []})
        self.write(curated / 'curation_manifest.json', {'recognition_gallery_references': 2})
        self.curated, self.run_dir, self.export, self.old, self.vectors = curated, run, export, old, vectors

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    @staticmethod
    def read(path):
        return json.loads(path.read_text())

    def card(self, folder, card_id, colour, **extra):
        path = folder / 'cards' / f'{card_id}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new('RGB', (63, 88), colour)
        image.paste('white', (0, 0, 20, 20))
        image.save(path)
        return {'card_id': card_id, 'name': f'Card {card_id}', 'status': 'downloaded', 'image_path': f'cards/{card_id}.png',
                'image_sha256': sha256_file(path), **extra}

    def sync(self, onepiece, pokemon):
        self.op.mkdir(parents=True, exist_ok=True)
        self.poke.mkdir(parents=True, exist_ok=True)
        self.write(self.op / 'manifest.json', {'cards': onepiece})
        self.write(self.poke / 'catalog.json', pokemon)

    def add_new(self):
        pokemon = self.card(self.poke, 'me06-001', 'blue', domain='pokemon_physical_tcg', language='en', catalog_id='me06-001')
        pocket = {**pokemon, 'catalog_id': 'A1-001', 'domain': 'pokemon_tcg_pocket_digital'}
        # OP18-001_p1 has the bytes of the enrolled OP01-001.
        self.sync([*self.old, self.card(self.op, 'OP18-001', 'yellow'), self.card(self.op, 'OP18-001_p1', 'red'),
                   {'card_id': 'OP18-002', 'status': 'unavailable'}], [pokemon, pocket])

    def enroll(self, encoder=encode, **options):
        return enroll(self.root, RUN, EXPORT, encoder, **options)

    def test_new_references_are_appended_everywhere(self):
        self.add_new()
        summary = self.enroll()
        self.assertEqual(summary['per_set'], {'onepiece:OP18': 2, 'pokemon:me06': 1})
        new = ['pokemon:en:me06-001', 'onepiece:en:OP18-001', 'onepiece:en:OP18-001_p1']
        index, gallery, manifest = self.read(self.run_dir / 'gallery_index.json'), self.read(self.export / 'gallery.json'), self.read(self.curated / 'recognition/manifest.json')
        self.assertEqual(gallery['identities'], ['onepiece:en:OP01-001', 'onepiece:en:OP01-002', *new])
        self.assertEqual([key(r['identity']) for r in index['references']], gallery['identities'])
        self.assertEqual(manifest['gallery'], index['references'])
        self.assertEqual((manifest['gallery_reference_count'], manifest['splits']), (5, {'val': ['kept']}))
        stored = np.load(self.run_dir / 'gallery_embeddings.npy')
        np.testing.assert_array_equal(stored[:2], self.vectors)
        half = np.fromfile(self.export / 'gallery.f16', dtype='<f2').reshape(5, -1)
        np.testing.assert_array_equal(half, stored.astype('<f2'))
        self.assertEqual(index['vectors_sha256'], sha256_file(self.run_dir / 'gallery_embeddings.npy'))
        report = self.read(self.export / 'export_report.json')
        self.assertEqual((report['gallery']['sha256'], report['gallery']['rows'], report['encoder']), (gallery['vectors_sha256'], 5, {'sha256': 'kept'}))
        sidecar = self.read(self.curated / (index['references'][3]['image'] + '.json'))
        self.assertEqual((sidecar['source_record']['name'], sidecar['identity']['card_id']), ('Card OP18-001', 'OP18-001'))
        [group] = self.read(self.curated / 'recognition/exact_reference_aliases.json')['shared_bytes_across_identities']
        self.assertEqual([i['card_id'] for i in group['identities']], ['OP01-001', 'OP18-001_p1'])
        self.assertTrue(all(r['self_first'] for r in summary['nearest']))
        self.assertEqual(summary['nearest'][2]['nearest_other'], 'onepiece:en:OP01-001')

        self.assertEqual(self.enroll()['new_references'], 0)

    def test_parity_fixtures_follow_the_longer_gallery(self):
        self.add_new()
        path = self.export / 'fixtures/encoder.json'
        data = self.read(path)
        [yellow] = embed([self.op / 'cards/OP18-001.png'], encode)
        data['fixtures'][1]['embedding_torch_cpu'] = yellow.tolist()
        self.write(path, data)
        self.assertEqual(self.enroll()['fixtures_changed'], 1)
        kept, changed = self.read(path)['fixtures']
        self.assertEqual(kept, data['fixtures'][0])
        self.assertEqual((changed['topk_torch_cpu'][0]['identity'], changed['topk_torch_cpu'][0]['index']), ('onepiece:en:OP18-001', 3))

    def test_another_encoder_writes_nothing(self):
        self.add_new()
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with self.assertRaisesRegex(ValueError, 'not reproduced'):
            self.enroll(lambda pixels: encode(pixels)[::-1])
        self.assertEqual(self.enroll(dry_run=True)['new_references'], 3)
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}, before)

    def test_differing_reference_lists_are_refused(self):
        manifest = self.curated / 'recognition/manifest.json'
        self.write(manifest, {**self.read(manifest), 'gallery': []})
        with self.assertRaisesRegex(ValueError, 'different references'):
            self.enroll()


if __name__ == '__main__':
    unittest.main()
