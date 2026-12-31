#!/usr/bin/env python3
"""Reverse-holo readers for the browser: ONNX, half precision.

Takes the weights of training runs that used every source (training/recognition/train_set_logo.py,
train_foil_pattern.py) and writes <reader>.pt, <reader>.fp16.onnx and <reader>.json. An export that
answers differently from PyTorch on the labelled cards is refused.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.recognition import foil_pattern, set_logo  # noqa: E402

READERS = {
    'set-logo': {'output': 'logo', 'contract': 'pokemon-set-logo-v1', 'sets': set_logo.SETS, 'size': set_logo.INPUT,
                 'input': lambda card: set_logo.model_input(set_logo.region(card)), 'cards': lambda c: 'logo' in c},
    'foil-pattern': {'output': 'pattern', 'contract': 'pokemon-foil-pattern-v1', 'sets': foil_pattern.SETS, 'size': foil_pattern.INPUT,
                     'input': foil_pattern.model_input, 'cards': lambda c: c['card'].rsplit('-', 1)[0] in foil_pattern.SIMILAR},
}


def build(name: str, run: Path, data: Path, output: Path) -> dict:
    import onnx
    import onnxruntime as ort
    import torch
    from onnxruntime.transformers.float16 import convert_float_to_float16
    reader = READERS[name]
    report = json.loads((run / 'report.json').read_text())
    if report.get('hold') or report.get('only'):
        raise ValueError(f'{run} left sources out to test on them; export the run trained on all')
    net = set_logo.network()
    net.load_state_dict(torch.load(run / f'{name}.pt', map_location='cpu', weights_only=True))
    model = torch.nn.Sequential(net, torch.nn.Sigmoid()).eval()
    path, (w, h) = output / f'{name}.fp16.onnx', reader['size']
    torch.onnx.export(model, (torch.zeros(1, h, w, 3),), str(path), input_names=['image'], output_names=[reader['output']],
                      dynamic_axes={'image': {0: 'n'}, reader['output']: {0: 'n'}}, opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(path), keep_io_types=True), path)
    rows = [c for c in json.loads((data / 'labels.json').read_text())['cards'] if reader['cards'](c)]
    session, difference = ort.InferenceSession(str(path), providers=['CPUExecutionProvider']), 0.0
    for i in range(0, len(rows), 64):
        x = np.stack([reader['input'](cv2.cvtColor(cv2.imread(str(data / 'cards' / c['file'])), cv2.COLOR_BGR2RGB)) for c in rows[i:i + 64]])
        with torch.inference_mode():
            difference = max(difference, float(np.abs(session.run(None, {'image': x})[0] - model(torch.from_numpy(x)).numpy()).max()))
    if difference > 0.02:
        raise ValueError(f'the export differs from PyTorch by {difference:.3f}')
    shutil.copy2(run / f'{name}.pt', output / f'{name}.pt')
    (output / f'{name}.json').write_text(json.dumps({
        'schema_version': 1, 'contract': reader['contract'], 'sets': reader['sets'], 'found': set_logo.FOUND, 'absent': set_logo.ABSENT,
        'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, output / f'{name}.pt')}}, indent=1) + '\n')
    return {'cards compared': len(rows), 'largest difference': round(difference, 4), 'bytes': path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in READERS:
        parser.add_argument(f'--{name}', type=Path, metavar='RUN')
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/curated/finish')
    parser.add_argument('--output', type=Path, default=ROOT / 'models/printing-reader')
    args = parser.parse_args()
    for name in READERS:
        run = getattr(args, name.replace('-', '_'))
        if run:
            print(name, json.dumps(build(name, run, args.data, args.output)))


if __name__ == '__main__':
    main()
