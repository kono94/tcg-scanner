#!/usr/bin/env python3
"""Printing reader on the labelled phone captures: correct / wrong / open per attribute, and the missing-printing trap.

`trap` removes the true printing from the candidates; every acceptance is then an error.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.recognition.canonical import prepare_encoder_input  # noqa: E402
from training.recognition import printing  # noqa: E402

EDITION = {'first': '1st Edition', 'limited': 'Limited', 'none printed': 'Unlimited'}


def session(path: Path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def read_cards(job) -> list[dict]:
    import cv2
    args, cards = job
    bundle = json.loads((args.bundle / 'catalog.json').read_text())
    known = {c['id']: c for c in bundle['cards'] if c['game'] == 'yugioh'}
    codes: dict[str, list[str]] = {}
    for c in known.values():
        if 'kind' not in c:
            codes.setdefault(c['family'], []).append(c['cardId'])
    gallery = np.fromfile(args.bundle / 'gallery.f16', dtype='<f2').reshape(len(bundle['gallery_identities']), -1)
    rows = [i for i, x in enumerate(bundle['gallery_identities']) if x in known]
    gallery, ids = gallery[rows].astype(np.float32), [bundle['gallery_identities'][i] for i in rows]
    encoder = session(args.bundle / 'encoder.fp16.onnx')
    reader = printing.PrintingReader(session(args.reader), json.loads((args.reader.parent / 'reader.json').read_text())['characters'], session(args.detector) if args.detector.exists() else None)
    out = []
    for label in cards:
        image, quad = cv2.imread(str(args.captures / label['capture'])), np.float32(label['quad'])

        def warp(w, h, flags):
            corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            return cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, corners), (w, h), flags=flags)
        view = cv2.cvtColor(warp(224, 312, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        v = encoder.run(None, {encoder.get_inputs()[0].name: prepare_encoder_input(view)[None]})[0][0]
        scores = gallery @ (v / np.linalg.norm(v))
        near = [known[ids[i]]['family'] for i in np.argsort(-scores)[:20] if scores[i] >= scores.max() - 0.15]
        listed = [c for f in list(dict.fromkeys(near))[:3] for c in codes.get(f, [])]
        x, y, w, h = printing.ZONE
        zone = warp(*printing.CARD, cv2.INTER_CUBIC)[y:y + h, x:x + w]
        zone = cv2.imdecode(cv2.imencode('.jpg', zone, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
        truth = label['set_code'] and printing.printing_key(label['set_code'])
        memo: dict = {}
        started = time.perf_counter()
        read = reader.read(zone, listed, memo)
        out.append({'label': label, 'read': read, 'truth': truth, 'seconds': time.perf_counter() - started, 'strips': len(memo),
                    'trap': reader.read(zone, [c for c in listed if printing.printing_key(c) != truth], memo) if truth else None})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=ROOT / 'datasets/review/phone-printings/2026-12-25.json')
    parser.add_argument('--captures', type=Path, default=ROOT / 'datasets/sources/phone/captures/2026-12-25')
    parser.add_argument('--bundle', type=Path, default=ROOT / 'web/public/bundle')
    parser.add_argument('--reader', type=Path, default=ROOT / 'models/printing-reader/reader.fp16.onnx')
    parser.add_argument('--detector', type=Path, default=ROOT / 'models/printing-reader/text-detector.fp16.onnx', help='text detector; without it only the gaps are read')
    parser.add_argument('--split', default='development', help='development, or test (use once per finished change)')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cards = [c for c in json.loads(args.labels.read_text())['cards'] if c.get('split') == args.split]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(read_cards, [(args, cards[i::args.workers]) for i in range(args.workers)]) for r in part]
    report = {'split': args.split, 'cards': len(rows)}
    for name, truth, read in (('printing', lambda r: r['truth'], lambda r: r['read']['key']),
                              ('language', lambda r: r['label']['language'], lambda r: r['read']['language']),
                              ('edition', lambda r: EDITION.get(r['label']['edition']), lambda r: r['read']['edition'])):
        labelled = [r for r in rows if truth(r)]
        report[name] = {'labelled': len(labelled), 'correct': sum(read(r) == truth(r) for r in labelled),
                        'wrong': sum(read(r) not in (None, truth(r)) for r in labelled), 'open': sum(read(r) is None for r in labelled)}
    traps = [r for r in rows if r['trap']]
    report['trap'] = {'cards': len(traps), 'accepted': sum(r['trap']['key'] is not None for r in traps)}
    report['strips_per_card'] = round(sum(r['strips'] for r in rows) / len(rows), 1)
    report['median_seconds'] = round(sorted(r['seconds'] for r in rows)[len(rows) // 2], 2)
    print(json.dumps(report, indent=1))
    for r in rows:
        wrong = [n for n, t, v in (('printing', r['truth'], r['read']['key']), ('language', r['label']['language'], r['read']['language']),
                                   ('edition', EDITION.get(r['label']['edition']), r['read']['edition'])) if v and t and v != t]
        if wrong or r['read']['key'] is None or (r['trap'] and r['trap']['key']):
            print(r['label']['set_code'] or r['label'].get('partly_legible'), wrong, {k: round(v, 1) if isinstance(v, float) else v for k, v in r['read'].items()},
                  'TRAP ' + r['trap']['best'] if r['trap'] and r['trap']['key'] else '')


if __name__ == '__main__':
    main()
