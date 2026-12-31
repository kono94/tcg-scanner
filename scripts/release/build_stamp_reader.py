#!/usr/bin/env python3
"""1st Edition stamp of Pokémon cards for the browser: the stamp's image and where each card carries it.

The catalog references of the ten sets with a 1st Edition show the stamp themselves. Their median is
the template; a card is listed only when the reader finds the stamp on its own reference, all others
(for example dark cards with hardly any contrast) are never read. Writes pokemon-stamp.json and, for
comparing the browser with Python, pokemon-stamp-parity.json.
"""
import argparse
import base64
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.recognition import stamp  # noqa: E402

# A clean stamp to align the first median with: its corner on this reference warped to stamp.CARD.
SEED = ('base3-3', 25, 458)


def reference(folder):
    image = cv2.cvtColor(cv2.imread(str(sorted(p for p in folder.iterdir() if p.suffix in ('.jpg', '.png', '.webp'))[0])), cv2.COLOR_BGR2RGB)
    return cv2.resize(image, stamp.CARD, interpolation=cv2.INTER_AREA if image.shape[1] > stamp.CARD[0] else cv2.INTER_CUBIC)


def locate(image, template):
    """Score, place and offset of the stamp in whichever place fits best."""
    found = []
    for place in stamp.PLACES:
        _, score, _, at = cv2.minMaxLoc(cv2.matchTemplate(stamp.gray(stamp.searched(stamp.window(image, place), place)), template, cv2.TM_CCOEFF_NORMED))
        found.append((score, place, at))
    return max(found)


def patch(image, place, at):
    p = stamp.gray(stamp.searched(stamp.window(image, place), place))[at[1]:at[1] + stamp.SIZE[1], at[0]:at[0] + stamp.SIZE[0]]
    return (p - p.mean()) / max(p.std(), 1e-3)


def build_template(images):
    name, x, y = SEED
    left = stamp.PLACES['left']
    template = patch(images[name], 'left', (x - left[0] + stamp.REACH, y - left[1] + stamp.REACH))
    for _ in range(3):
        places = [(image, *locate(image, template)) for image in images.values()]
        template = np.median([patch(image, place, at) for image, score, place, at in places if score > 0.75], axis=0).astype(np.float32)
    low, high = template.min(), template.max()
    return np.round((template - low) / (high - low) * 255).astype(np.uint8)


def parity(images, cards, forms, count=12):
    """Windows of stamped, blurred and covered stamps with the Python result."""
    rng, rows = np.random.default_rng(1), []
    names = [n for place in stamp.PLACES for n in sorted(c for c, p in cards.items() if p == place)[:count // 3]]
    for i, name in enumerate(names):
        image, place = images[name], cards[name]
        if i % 3 == 1:
            image = cv2.GaussianBlur(image, (0, 0), 3)
        if i % 3 == 2:  # the stamp covered with what is right beside it
            (x, y), (w, h), aside = stamp.PLACES[place], stamp.SIZE, 60 if place != 'top' else -60
            image = image.copy()
            image[y - 6:y + h + 6, x - 4:x + w + 6] = image[y - 6:y + h + 6, x - 4 + aside:x + w + 6 + aside]
        image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
        rows.append({'card': name, 'place': place, 'window': base64.b64encode(stamp.window(image, place).tobytes()).decode(),
                     'score': round(stamp.stamp_score(image, place, forms), 5), 'edition': stamp.read_stamp(image, place, forms)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, default=ROOT / 'datasets/curated/recognition/gallery/pokemon/en')
    parser.add_argument('--output', type=Path, default=ROOT / 'models/printing-reader')
    args = parser.parse_args()
    images = {d.name: reference(d) for s in stamp.SETS for d in sorted(args.gallery.glob(f'{s}-*'))}
    template = build_template(images)
    forms = stamp.templates(template.astype(np.float32))
    cards, unread = {}, []
    for name, image in images.items():
        score, place = max((stamp.stamp_score(image, p, forms), p) for p in stamp.PLACES)
        if score >= stamp.FOUND:
            cards[name] = place
        else:
            unread.append(f'{name} {score:.2f}')
    (args.output / 'pokemon-stamp.json').write_text(json.dumps({
        'schema_version': 1, 'contract': 'pokemon-stamp-v1', 'width': stamp.SIZE[0], 'height': stamp.SIZE[1],
        'template': base64.b64encode(template.tobytes()).decode(), 'cards': cards}, indent=1) + '\n')
    (args.output / 'pokemon-stamp-parity.json').write_text(json.dumps(parity(images, cards, forms)) + '\n')
    print(json.dumps({'references': len(images), 'cards': collections.Counter(cards.values()), 'never_read': unread}, indent=1))


if __name__ == '__main__':
    main()
