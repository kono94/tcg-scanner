#!/usr/bin/env python3
"""Printing reader for the browser: PP-OCRv6 small text recognition (PaddleOCR, Apache-2.0), Latin characters only.

Most of the source model is the output layer for 18,710 mainly Chinese characters. Keeping only the
Latin ones halves it without touching the network that reads the image. Writes reader.onnx, reader.fp16.onnx
and reader.json (characters by output index; index 0 is the CTC blank). The text detector that finds the lines to
read (PP-OCRv6 tiny, detector-source.onnx) is only converted to half precision: text-detector.fp16.onnx.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEEP = [chr(c) for c in range(0x21, 0x7F)] + [chr(c) for c in range(0xA1, 0x180)]


def main():
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from onnxruntime.transformers.float16 import convert_float_to_float16
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT / 'models/printing-reader', help='holds source.onnx, receives the output')
    args = parser.parse_args()
    source = args.folder / 'source.onnx'
    model = onnx.load(source)
    listed = {p.key: p.value for p in model.metadata_props}['character'].splitlines()
    chars = ['', *listed, ' ']  # PaddleOCR order: blank, dictionary, space
    keep = [0] + [i for i, c in enumerate(chars) if c in KEEP] + [len(chars) - 1]
    head = next(n for n in model.graph.node if n.op_type == 'Softmax' and n.output[0] == model.graph.output[0].name)
    pruned = 0
    for tensor in model.graph.initializer:
        if len(chars) in tensor.dims:
            array = numpy_helper.to_array(tensor)
            tensor.CopyFrom(numpy_helper.from_array(np.take(array, keep, axis=list(array.shape).index(len(chars))), tensor.name))
            pruned += 1
    if pruned != 2 or not head:
        raise ValueError(f'expected the weight and bias of one output layer, found {pruned}')
    model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value = len(keep)
    del model.graph.value_info[:]
    del model.metadata_props[:]
    onnx.checker.check_model(model)
    onnx.save(model, args.folder / 'reader.onnx')
    onnx.save(convert_float_to_float16(model, keep_io_types=True), args.folder / 'reader.fp16.onnx')
    onnx.save(convert_float_to_float16(onnx.load(args.folder / 'detector-source.onnx'), keep_io_types=True), args.folder / 'text-detector.fp16.onnx')
    readers = ('source.onnx', 'reader.onnx', 'reader.fp16.onnx', 'detector-source.onnx', 'text-detector.fp16.onnx')
    sha = {name: hashlib.sha256((args.folder / name).read_bytes()).hexdigest() for name in readers}
    (args.folder / 'reader.json').write_text(json.dumps({
        'schema_version': 1, 'source': 'PP-OCRv6_rec_small (PaddleOCR, Apache-2.0; ONNX from rapidocr 3.10.1)',
        'detector_source': 'PP-OCRv6_det_tiny (PaddleOCR, Apache-2.0; ONNX from RapidAI/RapidOCR on ModelScope)', 'sha256': sha,
        'height': 48, 'characters': [chars[i] for i in keep]}, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({'classes': len(keep), **{p.name: p.stat().st_size for p in args.folder.glob('*.onnx')}}))


if __name__ == '__main__':
    main()
