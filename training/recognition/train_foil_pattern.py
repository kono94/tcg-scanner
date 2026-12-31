#!/usr/bin/env python3
"""Train the foil-pattern reader (training/recognition/foil_pattern.py) and measure it on channels it never saw.

Positives: labelled Legendary Collection reverse holos (datasets/curated/finish). Negatives: labelled
other cards of the old sets and their catalog references. --only trains on the given sources and
reports on all others; without it the network for the app is trained on everything.
"""
import argparse
import collections
import json
import multiprocessing
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.recognition import foil_pattern, set_logo  # noqa: E402

PATHS = {}
SHARE = (('pattern', .45), ('other', .75), ('reference', 1))
# Videos that show Legendary Collection reverse holos; many are matched to the same picture in another set.
SHOWS_PATTERN = {'tL0cVyZfRd0', 'GUdq-X7CrnA', 'PGoQqy7LUXE', 'iedVscFIWYw'}


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def warp(a, rng):
    (h, w), (tw, th) = a.shape[:2], foil_pattern.INPUT
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    moved = corners + np.float32(rng.uniform(-.02, .02, 2) * w) + np.float32(rng.uniform(-.018, .018, (4, 2)) * w)
    if rng.random() < .4:  # the detector may take the inner edge of a foil border for the card's edge
        x, y = rng.uniform(-.02, .075, 2) * (w, h * .7)
        moved += np.float32([[x, y], [-x, y], [-x, -y], [x, -y]])
    return cv2.warpPerspective(a, cv2.getPerspectiveTransform(moved, np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])), (tw, th),
                               flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def light(a, rng):
    a, (w, h) = a.astype(np.float32), foil_pattern.INPUT
    if rng.random() < .6:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(.3, 1.6))
    if rng.random() < .25:
        k = int(rng.integers(2, 6))
        a = cv2.blur(a, (k, 1) if rng.random() < .5 else (1, k))
    a = ((a - a.mean()) * rng.uniform(.45, 1.2) + a.mean() * rng.uniform(.5, 1.35)) * rng.uniform(.8, 1.2, 3)
    y, x = np.mgrid[:h, :w]
    for _ in range(int(rng.integers(0, 3))):  # glare of pockets and toploaders, on every finish
        a = a + rng.uniform(30, 190) * np.exp(-(((x - rng.uniform(0, w)) / rng.uniform(10, 80)) ** 2 + ((y - rng.uniform(0, h)) / rng.uniform(6, 60)) ** 2))[..., None]
    if rng.random() < .15:  # veil of plastic over the whole card
        a = a * .6 + 255 * .4 * rng.uniform(.6, 1)
    return np.clip(a + rng.normal(0, rng.uniform(1, 6), a.shape), 0, 255)


def batch(seed, size=48):
    rng, images, labels = np.random.default_rng(seed), [], []
    for _ in range(size):
        u = rng.random()
        kind = next(k for k, upto in SHARE if u < upto)
        images.append(light(warp(read(PATHS[kind][rng.integers(len(PATHS[kind]))]), rng), rng))
        labels.append(kind == 'pattern')
    return np.stack(images).astype(np.float32), np.float32(labels)


def main():
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/curated/finish')
    parser.add_argument('--references', type=Path, default=ROOT / 'datasets/reference-thumbnails/recognition/gallery/pokemon/en')
    parser.add_argument('--output', type=Path, required=True, help='run folder below runs/')
    parser.add_argument('--only', default='', help='comma separated sources to train on; all others are the test')
    parser.add_argument('--steps', type=int, default=1300)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    cv2.setNumThreads(1)  # the workers are the parallel part
    only = set(filter(None, args.only.split(',')))
    old = lambda card: card.rsplit('-', 1)[0] in foil_pattern.SIMILAR  # noqa: E731
    rows = []
    for c in json.loads((args.data / 'labels.json').read_text())['cards']:
        if not c.get('finish') or not (old(c['card']) or c['source'] in SHOWS_PATTERN):
            continue
        if c['finish'] == 'R' and c['source'] not in SHOWS_PATTERN:
            continue  # a reverse holo of another set, matched to an old card by mistake
        rows.append({**c, 'pattern': c['finish'] == 'R'})
    train, held = [c for c in rows if not only or c['source'] in only], [c for c in rows if only and c['source'] not in only]
    PATHS.update(pattern=[args.data / 'cards' / c['file'] for c in train if c['pattern']], other=[args.data / 'cards' / c['file'] for c in train if not c['pattern']],
                 reference=[p for folder in sorted(args.references.iterdir()) if old(folder.name) for p in sorted(folder.iterdir())[:1]])
    print({k: len(v) for k, v in PATHS.items()}, 'held', len(held), flush=True)
    torch.manual_seed(0)
    net = set_logo.network().to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02)
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        ready = collections.deque(pool.apply_async(batch, (seed,)) for seed in range(3 * args.workers))  # bounded: batches are large
        for step in range(args.steps):
            x, y = ready.popleft().get()
            ready.append(pool.apply_async(batch, (step + 3 * args.workers,)))
            for group in optimizer.param_groups:
                group['lr'] = 2e-3 * max(.02, 1 - step / args.steps)
            loss = binary_cross_entropy_with_logits(net(torch.from_numpy(x).to(args.device)), torch.from_numpy(y).to(args.device) * .96 + .02)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    net.eval().cpu()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), args.output / 'foil-pattern.pt')
    report = {'steps': args.steps, 'only': args.only, 'loss': round(loss.item(), 4), 'sources': {}}
    if held:
        p = []
        with torch.inference_mode():
            for i in range(0, len(held), 64):
                p += torch.sigmoid(net(torch.from_numpy(np.stack([foil_pattern.model_input(read(args.data / 'cards' / c['file'])) for c in held[i:i + 64]])))).tolist()
        for source in sorted({c['source'] for c in held}):
            own = [(c['pattern'], foil_pattern.decide(v)) for c, v in zip(held, p) if c['source'] == source]
            report['sources'][source] = {'where': next(c['where'] for c in held if c['source'] == source),
                                         'reverse holos': sum(r for r, _ in own), 'found': sum(r and d is True for r, d in own), 'missed': sum(r and d is False for r, d in own),
                                         'others': sum(not r for r, _ in own), 'ruled out': sum(not r and d is False for r, d in own), 'false': sum(not r and d is True for r, d in own)}
        report['cards'] = {c['file']: round(v, 4) for c, v in zip(held, p)}
    (args.output / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print('\n'.join(f'{k}: {v}' for k, v in report['sources'].items()))


if __name__ == '__main__':
    main()
