#!/usr/bin/env python3
"""Train the set-logo reader (training/recognition/set_logo.py) and measure it on channels it never saw.

Positives: labelled reverse holos (datasets/curated/finish) and their logos pasted onto the corner of
other EX-era references. Negatives: labelled cards without a logo and plain references, some with a
foreign picture patch in the logo's place. All get perspective, blur, light and glare changes.
--hold leaves whole sources out and reports on them; without it the network for the app is trained.
"""
import argparse
import collections
import json
import multiprocessing
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.recognition import set_logo  # noqa: E402

PLAIN_SETS = {*(f'ex{i}' for i in range(1, 17)), 'dp1', 'dp3', 'pl1'}
DATA = {}


def load(data: Path, gallery: Path, hold: set[str]):
    rows = [c for c in json.loads((data / 'labels.json').read_text())['cards'] if 'logo' in c]
    part = {c['file']: set_logo.region(cv2.cvtColor(cv2.imread(str(data / 'cards' / c['file'])), cv2.COLOR_BGR2RGB)) for c in rows}
    train, held = [c for c in rows if c['source'] not in hold], [c for c in rows if c['source'] in hold]
    logos = collections.defaultdict(list)
    x0, y0 = set_logo.REGION[:2]
    for c in train:
        if c.get('logo_box'):
            x, y, w, h = c['logo_box']
            logos[c['set']].append((part[c['file']][y - y0:y - y0 + h, x - x0:x - x0 + w], x - x0, y - y0))

    def reference(folder):
        image = cv2.imread(str(sorted(p for p in folder.iterdir() if p.suffix in ('.webp', '.png', '.jpg'))[0]))
        part = set_logo.region(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return folder.name.rsplit('-', 1)[0] in set_logo.SETS, cv2.imencode('.jpg', part, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]  # 2,000 of them: kept small

    with ThreadPoolExecutor(4) as pool:
        plain = list(pool.map(reference, [f for f in sorted(gallery.iterdir()) if f.name.rsplit('-', 1)[0] in PLAIN_SETS]))
    return {'logo': [part[c['file']] for c in train if c['logo']], 'none': [part[c['file']] for c in train if not c['logo']],
            'cutouts': [logos[s] for s in sorted(logos)], 'plain': [p for _, p in plain], 'late': [p for late, p in plain if late],
            'held': [(c, part[c['file']]) for c in held]}


def warp(a, rng):
    """The region as an imprecisely found card edge shows it, already in model size."""
    h, w = a.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    moved = corners + np.float32(rng.uniform(-16, 16, 2)) + np.float32(rng.uniform(-11, 11, (4, 2)))
    (tw, th) = set_logo.INPUT
    return cv2.warpPerspective(a, cv2.getPerspectiveTransform(moved, np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])), (tw, th),
                               flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def light(a, rng):
    a = a.astype(np.float32)
    if rng.random() < .6:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(.3, 2))
    if rng.random() < .3:
        k = int(rng.integers(3, 8))
        a = cv2.blur(a, (k, 1) if rng.random() < .5 else (1, k))
    a = ((a - a.mean()) * rng.uniform(.5, 1.2) + a.mean() * rng.uniform(.6, 1.35)) * rng.uniform(.85, 1.15, 3)
    if rng.random() < .4:  # glare of the foil or of a sleeve
        (w, h), (y, x) = set_logo.INPUT, np.mgrid[:set_logo.INPUT[1], :set_logo.INPUT[0]]
        a = a + rng.uniform(30, 170) * np.exp(-(((x - rng.uniform(0, w)) / rng.uniform(15, 70)) ** 2 + ((y - rng.uniform(0, h)) / rng.uniform(8, 40)) ** 2))[..., None]
    return np.clip(a + rng.normal(0, rng.uniform(1, 5), a.shape), 0, 255)


def paste(background, logo, rng):
    cut, x, y = logo
    h, w = cut.shape[:2]
    cut, out = cut.astype(np.float32), background.astype(np.float32)
    x, y = int(np.clip(x + rng.integers(-8, 9), 0, out.shape[1] - w)), int(np.clip(y + rng.integers(-8, 9), 0, out.shape[0] - h))
    if rng.random() < .3:
        cut = cut.mean() * 2 - cut  # foil turns light and dark around
    if rng.random() < .5:
        cut = cut * rng.uniform(.6, 1.3) + rng.uniform(-20, 40)
    mask = np.zeros((h, w), np.float32)
    mask[3:-3, 3:-3] = 1
    mask = cv2.GaussianBlur(mask, (0, 0), 2.5)[..., None] * rng.uniform(.65, 1)
    out[y:y + h, x:x + w] = out[y:y + h, x:x + w] * (1 - mask) + cut * mask
    return np.clip(out, 0, 255)


def sample(rng):
    pick = lambda items: items[rng.integers(len(items))]  # noqa: E731
    reference = lambda kind: cv2.imdecode(pick(DATA[kind]), cv2.IMREAD_COLOR)  # noqa: E731
    u = rng.random()
    if u < .33:
        return paste(reference('late'), pick(pick(DATA['cutouts'])), rng), 1
    if u < .5:
        return pick(DATA['logo']), 1
    if u < .68:
        return pick(DATA['none']), 0
    a = reference('plain')
    if rng.random() < .35:
        b, h, w = reference('plain'), int(rng.integers(40, 76)), int(rng.integers(110, 280))
        y, x = int(rng.integers(0, a.shape[0] - h)), int(rng.integers(0, a.shape[1] - w))
        a = a.copy()
        a[y:y + h, x:x + w] = b[y:y + h, x:x + w]
    return a, 0


def batch(seed, size=96):
    rng = np.random.default_rng(seed)
    rows = [sample(rng) for _ in range(size)]
    return np.stack([light(warp(a, rng), rng) for a, _ in rows]).astype(np.float32), np.float32([y for _, y in rows])


def main():
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/curated/finish')
    parser.add_argument('--gallery', type=Path, default=ROOT / 'datasets/curated/recognition/gallery/pokemon/en')
    parser.add_argument('--output', type=Path, required=True, help='run folder below runs/')
    parser.add_argument('--hold', default='', help='comma separated sources to test on instead of training')
    parser.add_argument('--steps', type=int, default=2500)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    cv2.setNumThreads(1)  # the workers are the parallel part
    DATA.update(load(args.data, args.gallery, set(filter(None, args.hold.split(',')))))
    print({k: len(v) for k, v in DATA.items()}, flush=True)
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
    torch.save(net.state_dict(), args.output / 'set-logo.pt')
    report = {'steps': args.steps, 'hold': args.hold, 'loss': round(loss.item(), 4), 'sources': {}}
    if DATA['held']:
        with torch.inference_mode():
            p = torch.sigmoid(net(torch.from_numpy(np.stack([set_logo.model_input(a) for _, a in DATA['held']])))).tolist()
        rows = [(c, v, set_logo.decide(v)) for (c, _), v in zip(DATA['held'], p)]
        for source in sorted({c['source'] for c, _, _ in rows}):
            logo, none = ([r for r in rows if r[0]['source'] == source and r[0]['logo'] == wanted] for wanted in (True, False))
            report['sources'][source] = {'logos': len(logo), 'found': sum(d is True for *_, d in logo), 'missed': sum(d is False for *_, d in logo),
                                         'plain': len(none), 'ruled out': sum(d is False for *_, d in none), 'false logos': sum(d is True for *_, d in none)}
        report['cards'] = {c['file']: round(v, 4) for c, v, _ in rows}
    (args.output / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'cards'}, indent=1))


if __name__ == '__main__':
    main()
