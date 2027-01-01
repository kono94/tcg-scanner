"""Find the line that carries set code and edition on a Yu-Gi-Oh! card, so that few strips have to be read.

Shared with web/src/recognition/print-line.ts. Two finders on the same zone of the warped card (printing.ZONE):
- `text_boxes`: a text detector (PP-OCRv6 tiny) marks all text in one pass; the code is a short text on the right;
- `gaps`: the line stands in the gap between the picture frame and the text box: two long edges 20 to 48 px apart
  with nothing between them in the middle of the card. It needs no print that can be seen.
Positions are on the card (900 x 1257). A line is (height at x = REFERENCE_X, slope).
"""
from __future__ import annotations

import numpy as np

REFERENCE_X = 700
DETECTOR_INPUT = (640, 256)
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])  # on BGR, as PP-OCR trains it
TEXT, MIN_PIXELS = 0.15, 20
SLOPES = [i * 0.02 for i in range(-10, 11)]
PARTS, GAPS, GAP_DISTANCE = 8, 6, 7
MIDDLE = (400, 620)  # empty on every card: between edition and code


def text_boxes(session, zone_bgr: np.ndarray, origin: tuple[int, int]) -> list[tuple[float, float, float, float]]:
    """(left, right, height in the middle, slope) of every text."""
    import cv2
    w, h = DETECTOR_INPUT
    x = (cv2.resize(zone_bgr, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 - MEAN) / STD
    text = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0] > TEXT
    count, labels = cv2.connectedComponents(text.astype(np.uint8))
    sx, sy, boxes = zone_bgr.shape[1] / w, zone_bgr.shape[0] / h, []
    for label in range(1, count):
        ys, xs = np.nonzero(labels == label)
        if len(xs) < MIN_PIXELS:
            continue
        xs, ys = xs * sx, ys * sy
        spread = xs.var()
        slope = float(((xs - xs.mean()) * (ys - ys.mean())).mean() / spread) if spread > 100 else 0.0
        left, right = xs.min(), xs.max()
        boxes.append((float(left + origin[0]), float(right + origin[0]), float(ys.mean() + slope * ((left + right) / 2 - xs.mean()) + origin[1]), slope))
    return boxes


def gaps(zone_bgr: np.ndarray, origin: tuple[int, int]) -> list[tuple[float, float]]:
    """The most likely lines, best first. Works on half the resolution."""
    h, w = zone_bgr.shape[0] // 2, zone_bgr.shape[1] // 2
    half = zone_bgr[:2 * h, :2 * w].reshape(h, 2, w, 2, 3).astype(np.float32).mean((1, 3))
    wide = np.pad(half, ((0, 0), (2, 2), (0, 0)), 'edge')
    smooth = sum(wide[:, i:i + w] for i in range(5)) / 5
    step = np.zeros_like(smooth)
    step[1:-1] = np.clip(smooth[2:] - smooth[:-2], -40, 40)
    grey = half.mean(2)
    busy = np.zeros_like(grey)
    busy[:, 1:-1] += np.abs(grey[:, 2:] - grey[:, :-2])
    busy[1:-1] += np.abs(grey[2:] - grey[:-2])
    reference, rows = (REFERENCE_X - origin[0]) / 2, np.arange(h)[:, None]
    part = (w - 40) // PARTS
    across = np.arange(20, 20 + part * PARTS)
    middle = np.arange((MIDDLE[0] - origin[0]) // 2, (MIDDLE[1] - origin[0]) // 2)
    scores = np.zeros((len(SLOPES), h))
    for i, slope in enumerate(SLOPES):
        at = rows + np.floor(slope * (across - reference) + 0.5).astype(int)
        values = step[np.clip(at, 0, h - 1), across] * ((at >= 0) & (at < h))[..., None]
        parts = values.reshape(h, PARTS, part, 3).mean(2)
        mean = parts.mean(1)
        along = (parts * (mean / (np.linalg.norm(mean, axis=1, keepdims=True) + 1e-6))[:, None]).sum(2)
        edge = np.clip(np.sort(along, 1)[:, 1:5].mean(1), 0, 40)  # the weaker half of the parts counts: an edge runs across the card
        at = np.clip(rows + np.floor(slope * (middle - reference) + 0.5).astype(int), 0, h - 1)
        noise = np.sort(busy[at, middle], 1)[:, len(middle) // 4:len(middle) - len(middle) // 10].mean(1)
        for y in range(h):
            above, below = edge[max(0, y - 11):max(0, y - 4)], edge[y + 5:y + 14]
            if len(above) and len(below):
                scores[i, y] = np.sqrt(above.max() * below.max()) / (0.5 * noise[max(0, y - 3):y + 4].mean() + 3)
    found: list[tuple[int, int]] = []
    for flat in np.argsort(-scores, axis=None, kind='stable'):
        i, y = divmod(int(flat), h)
        if all(abs(y - other) >= GAP_DISTANCE for _, other in found):
            found.append((i, y))
            if len(found) == GAPS:
                break
    return [(float(2 * y + origin[1]), SLOPES[i]) for i, y in found]
