#!/usr/bin/env python3
"""Enroll newly synced One Piece and Pokémon references without retraining the encoder.

Takes every English card of the TCGdex and Bandai syncs that has an acquired image and no gallery row yet and
- links its image into `datasets/curated` with the usual sidecar and manifest entry,
- embeds it with the deployed fp32 encoder of the browser export (known-gallery-bounds adapter: full image
  bounds, shared canonicalizer, no detector),
- appends its row to the encoder's gallery index and vectors and to the browser export's gallery.

Existing rows keep their order and vectors. Before anything is written, a sample of them is embedded again and
must match the stored vectors, so the new rows come from the same encoder and preprocessing. A second run finds
nothing to do. Reviewed queries and training are not touched. Afterwards: `scripts/release/update_prices.py`,
then the bundle build.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.curation.build_reference_manifest import synced_references  # noqa: E402
from training.recognition.backbone import sha256_file  # noqa: E402
from training.recognition.canonical import canonicalize_card, prepare_encoder_input, preprocessing_contract_hash  # noqa: E402

RUN = Path('models/card-encoder/dinov2-arcface-gpu-20261017')
EXPORT = Path('models/browser-export/gpu-20261017')
CURATED = Path('datasets/curated')
MIN_STORED_COSINE = 0.9999


def key(identity: dict) -> str:
    return ':'.join(identity[k] for k in ('game', 'language', 'card_id'))


def replace_file(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def replace_json(path: Path, value, **options) -> None:
    replace_file(path, (json.dumps(value, indent=2, allow_nan=False, **options) + '\n').encode())


def onnx_embedder(encoder: Path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(encoder), options, providers=['CPUExecutionProvider'])
    name = session.get_inputs()[0].name
    return lambda pixels: session.run(None, {name: pixels[None]})[0][0]


def embed(paths: list[Path], encode) -> np.ndarray:
    rows = []
    for path in paths:
        with Image.open(path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'), dtype=np.uint8)
        vector = np.asarray(encode(prepare_encoder_input(canonicalize_card(rgb))), dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if vector.ndim != 1 or not np.isfinite(vector).all() or norm < 1e-6:
            raise ValueError(f'invalid embedding for {path}')
        rows.append(vector / norm)
    return np.stack(rows).astype(np.float32)


def shared_bytes(aliases: dict, old: list[dict], new: list[dict]) -> dict:
    """The alias file with the groups of identities whose reference bytes a new reference shares."""
    by_sha: dict[str, list[dict]] = {}
    for row in old + new:
        group = by_sha.setdefault(row['sha256'], [])
        if row['identity'] not in group:
            group.append(row['identity'])
    changed = {row['sha256'] for row in new if len(by_sha[row['sha256']]) > 1}
    groups = [g for g in aliases['shared_bytes_across_identities'] if g['sha256'] not in changed]
    return {**aliases, 'shared_bytes_across_identities': groups + [{'sha256': s, 'identities': by_sha[s]} for s in sorted(changed)]}


def nearest(vectors: np.ndarray, first_new: int, references: list[dict]) -> list[dict]:
    """For each new row: whether its own row is the best hit, and the closest row of another card."""
    keys = np.array([key(r['identity']) for r in references])
    result = []
    for i in range(first_new, len(vectors)):
        scores = vectors @ vectors[i]
        others = np.where(keys == keys[i], -np.inf, scores)
        j = int(others.argmax())
        result.append({'identity': str(keys[i]), 'self_first': bool(scores[i] >= others[j]), 'nearest_other': str(keys[j]),
                       'similarity': round(float(others[j]), 4), 'nearest_other_is_new': j >= first_new})
    return result


def refresh_fixtures(path: Path, vectors: np.ndarray, identities: list[str]) -> int:
    """Expected top hits of the web parity fixtures over the longer gallery; returns how many queries changed."""
    data, changed = json.loads(path.read_text()), 0
    for fixture in data['fixtures']:
        scores = vectors @ np.asarray(fixture['embedding_torch_cpu'], np.float32)
        top = [int(i) for i in np.argsort(-scores)[:len(fixture['topk_torch_cpu'])]]
        if top != [hit['index'] for hit in fixture['topk_torch_cpu']]:
            fixture['topk_torch_cpu'] = [{'identity': identities[i], 'index': i, 'score': float(scores[i])} for i in top]
            changed += 1
    if changed:
        replace_json(path, data)
    return changed


def enroll(root: Path, run: Path, export: Path, encode=None, sample: int = 64, dry_run: bool = False) -> dict:
    run, export, curated = root / run, root / export, root / CURATED
    index, gallery, report = (json.loads(p.read_text()) for p in (run / 'gallery_index.json', export / 'gallery.json', export / 'export_report.json'))
    manifest = json.loads((curated / 'recognition/manifest.json').read_text())
    references = index['references']
    if [key(r['identity']) for r in references] != gallery['identities'] or manifest['gallery'] != references:
        raise ValueError('curated manifest, gallery index and browser export list different references')
    for path, sha in ((run / 'gallery_embeddings.npy', index['vectors_sha256']), (export / 'gallery.f16', gallery['vectors_sha256']),
                      (export / 'encoder.onnx', gallery['encoder_sha256'])):
        if sha256_file(path) != sha:
            raise ValueError(f'{path} differs from its recorded hash')
    if not preprocessing_contract_hash() == gallery['preprocessing_sha256'] == index['encoder_contract']['preprocessing_sha256']:
        raise ValueError('preprocessing contract changed since the gallery was built')

    rows, _missing = synced_references(root, frozenset(gallery['identities']))
    per_set = Counter(f"{r['game']}:{r['card_id'].rsplit('-', 1)[0]}" for r in rows)
    summary = {'new_references': len(rows), 'per_set': dict(sorted(per_set.items()))}
    if dry_run or not rows:
        return summary

    encode = encode or onnx_embedder(export / 'encoder.onnx')
    stored = np.load(run / 'gallery_embeddings.npy')
    checked = np.random.default_rng(0).choice(len(references), size=min(sample, len(references)), replace=False)
    for i in checked:
        if sha256_file(curated / references[i]['image']) != references[i]['sha256']:
            raise ValueError(f"{references[i]['image']} differs from its recorded hash")
    cosines = (embed([curated / references[i]['image'] for i in checked], encode) * stored[checked]).sum(axis=1)
    if cosines.min() < MIN_STORED_COSINE:
        raise ValueError(f'stored vectors are not reproduced (min cosine {cosines.min():.6f}); nothing written')
    summary['stored_vectors'] = {'checked': len(checked), 'min_cosine': float(cosines.min())}

    added = []
    for r in rows:
        suffix = Path(r['path']).suffix.lower()
        added.append({'identity': {k: r[k] for k in ('card_id', 'game', 'language')},
                      'image': f"recognition/gallery/{r['game']}/{r['language']}/{r['card_id']}/reference-{r['sha256'][:12]}{suffix}",
                      'sha256': r['sha256']})
    vectors = np.concatenate([stored, embed([root / r['path'] for r in rows], encode)])
    half = np.fromfile(export / 'gallery.f16', dtype='<f2').reshape(-1, gallery['dimension'])
    half = np.concatenate([half, vectors[len(stored):].astype('<f2')])
    summary['nearest'] = nearest(vectors, len(stored), references + added)

    for r, entry in zip(rows, added):
        image = curated / entry['image']
        image.parent.mkdir(parents=True, exist_ok=True)
        if not image.exists():
            os.link(root / r['path'], image)
        if sha256_file(image) != r['sha256']:
            raise ValueError(f'{image} holds other bytes')
        replace_json(image.with_name(image.name + '.json'), {
            'artifact_type': 'recognition_gallery_reference', 'source_path': r['path'], 'source_sha256': r['sha256'],
            'identity': entry['identity'], 'source_record': r}, sort_keys=True)
    aliases_path = curated / 'recognition/exact_reference_aliases.json'
    aliases = json.loads(aliases_path.read_text())
    replace_json(aliases_path, shared_bytes(aliases, references, added))
    references = references + added
    replace_json(curated / 'recognition/manifest.json', {**manifest, 'gallery': references, 'gallery_reference_count': len(references)}, sort_keys=True)
    root_manifest = json.loads((curated / 'curation_manifest.json').read_text())
    replace_json(curated / 'curation_manifest.json', {**root_manifest, 'recognition_gallery_references': len(references)})

    addition = {'date': date.today().isoformat(), 'rows': len(added), 'encoder_onnx_sha256': gallery['encoder_sha256'],
                'stored_vectors_checked': len(checked), 'stored_vectors_min_cosine': float(cosines.min())}
    with open(run / 'gallery_embeddings.npy.tmp', 'wb') as f:
        np.save(f, vectors)
    (run / 'gallery_embeddings.npy.tmp').replace(run / 'gallery_embeddings.npy')
    replace_json(run / 'gallery_index.json', {**index, 'vectors_sha256': sha256_file(run / 'gallery_embeddings.npy'), 'references': references,
                                              'added_after_training': [*index.get('added_after_training', []), addition]})
    replace_file(export / 'gallery.f16', half.tobytes())
    vectors_sha = sha256_file(export / 'gallery.f16')
    replace_json(export / 'gallery.json', {**gallery, 'rows': len(references), 'vectors_sha256': vectors_sha,
                                           'identities': [key(r['identity']) for r in references]})
    replace_json(export / 'export_report.json', {**report, 'gallery': {**report['gallery'], 'rows': len(references), 'sha256': vectors_sha,
                                                                      'bytes': (export / 'gallery.f16').stat().st_size}})
    fixtures = export / 'fixtures/encoder.json'
    if fixtures.exists():
        summary['fixtures_changed'] = refresh_fixtures(fixtures, vectors, [key(r['identity']) for r in references])
    summary['gallery_references'] = len(references)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, default=RUN, help='encoder run whose gallery index and vectors are extended')
    ap.add_argument('--export', type=Path, default=EXPORT, help='browser export of that run')
    ap.add_argument('--sample', type=int, default=64, help='stored rows embedded again as a check')
    ap.add_argument('--dry-run', action='store_true', help='list the new references per set, write nothing')
    ap.add_argument('--report', type=Path, help='write the full summary (nearest other card of each new one) here')
    args = ap.parse_args()
    summary = enroll(ROOT, args.run, args.export, sample=args.sample, dry_run=args.dry_run)
    if args.report:
        args.report.write_text(json.dumps(summary, indent=1) + '\n')
    near = summary.pop('nearest', [])
    if near:
        summary['self_first'] = sum(r['self_first'] for r in near)
        summary['nearest_other_0.95_or_more'] = sum(r['similarity'] >= 0.95 for r in near)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
