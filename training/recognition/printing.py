"""Read which printing a Yu-Gi-Oh! card is: score the known printings of the matched artwork on the image.

Contract `yugioh-printing-v1`, shared with web/src/recognition/printing.ts:
- the card is warped to 900 x 1257 (bicubic); only its zone x 30-860, y 836-1046 is kept, as JPEG quality 95;
- code lines are 40 px strips at x 520-860, edition lines at x 30-370, 18 rows in steps of 10;
- each strip is resized to 48 px height and read by the CTC model of scripts/release/build_printing_reader.py;
- every printed form of every candidate code gets its CTC log likelihood; the best strip counts.

A code is accepted only when it beats the next printing by MIN_MARGIN and is nearly as likely as the best
free reading of the same strip (MAX_GAP): otherwise the card may be a printing the catalog does not list.
Thresholds were set on the development split of datasets/review/phone-printings/2026-12-25.json.
"""
from __future__ import annotations

import re

import numpy as np

CARD = (900, 1257)
ZONE = (30, 836, 830, 210)  # x, y, width, height on the warped card
ROWS, ROW_STEP, ROW_HEIGHT = 18, 10, 40
CODE_X = (520, 860)
EDITION_X = (30, 370)
MIN_MARGIN = 2.0
MAX_GAP = 5.0
CODE = re.compile(r'([A-Z0-9]+)-([A-Z]{1,2})?((?:SE|S|T)?\d+)$')
REGIONS_NEW = ('EN', 'DE', 'FR', 'IT', 'ES', 'SP', 'PT')
# Sets with a bare or one-letter English code; some of them were printed with two letters elsewhere (AST-DE107).
REGIONS_OLD = ('', 'E', 'G', 'F', 'I', 'S', 'P', 'K', 'N', *REGIONS_NEW)
REGION_LANGUAGE = {'': 'en', 'EN': 'en', 'E': 'en', 'K': 'en', 'N': 'en', 'DE': 'de', 'G': 'de', 'FR': 'fr', 'F': 'fr',
                   'IT': 'it', 'I': 'it', 'ES': 'es', 'SP': 'es', 'S': 'es', 'PT': 'pt', 'P': 'pt'}
# "1 Edition": the raised "st" is often lost.
EDITIONS = {'1st Edition': ('1. Auflage', '1st Edition', '1 Edition'), 'Limited': ('LIMITIERTE AUFLAGE', 'LIMITED EDITION')}
EDITION_GAP = {'1st Edition': 5.0, 'Limited': 24.0}
# Unlimited cards print nothing: only a line on which every edition text is this unlikely counts.
UNLIMITED_GAP = {'1st Edition': 16.0, 'Limited': 40.0}
# ... and only when the code lies this many rows inside the searched area: next to it the edition may be cut off.
EDGE_ROWS = 2
# The edition is printed at the height of the code; a tilted outline moves it by a few rows.
EDITION_ROWS = 3


def split_code(code: str) -> tuple[str, str, str] | None:
    m = CODE.match(code)
    return (m[1], m[2] or '', m[3]) if m else None


def printing_key(code: str) -> str:
    """Set and number, the part of a code every language shares."""
    p = split_code(code)
    return f"{p[0]}-{p[2].lstrip('0')}" if p else code


def printed_forms(code: str) -> dict[str, str]:
    """Every form an English catalog code is printed in -> its region letters."""
    p = split_code(code)
    if not p:
        return {}
    return {f'{p[0]}-{region}{p[2]}': region for region in (REGIONS_OLD if len(p[1]) < 2 else REGIONS_NEW)}


def ctc_scores(log_probs: np.ndarray, sequences: list[list[int]]) -> np.ndarray:
    """log P(sequence | strip) for every label sequence; `log_probs` is (time, classes)."""
    n, longest = len(sequences), max(map(len, sequences))
    labels = np.zeros((n, 2 * longest + 1), int)
    for i, s in enumerate(sequences):
        labels[i, 1:2 * len(s):2] = s
    ends = np.array([2 * len(s) for s in sequences])
    blocked = np.zeros(labels.shape, bool)
    blocked[:, 2:] = labels[:, 2:] == labels[:, :-2]
    none = np.full((n, 2), -1e9)
    a = np.full(labels.shape, -1e9)
    a[:, 0], a[:, 1] = log_probs[0, 0], log_probs[0, labels[:, 1]]
    for t in range(1, len(log_probs)):
        skip = np.concatenate([none, a[:, :-2]], 1)
        skip[blocked] = -1e9
        a = np.logaddexp(np.logaddexp(a, np.concatenate([none[:, :1], a[:, :-1]], 1)), skip) + log_probs[t][labels]
    rows = np.arange(n)
    return np.logaddexp(a[rows, ends], a[rows, ends - 1])


class PrintingReader:
    def __init__(self, session, characters: list[str]):
        self.session, self.input = session, session.get_inputs()[0].name
        self.index = {c: i for i, c in enumerate(characters)}

    def strips(self, zone_bgr: np.ndarray, columns: tuple[int, int], rows: list[int]) -> np.ndarray:
        """Log probabilities (strip, time, character) of the given rows of the printing zone."""
        import cv2
        width = round((columns[1] - columns[0]) * 48 / ROW_HEIGHT)
        x0, x1 = columns[0] - ZONE[0], columns[1] - ZONE[0]
        x = [cv2.resize(zone_bgr[r * ROW_STEP:r * ROW_STEP + ROW_HEIGHT, x0:x1], (width, 48), interpolation=cv2.INTER_LINEAR) for r in rows]
        x = (np.stack(x).astype(np.float32) / 255 - 0.5) / 0.5
        return np.log(np.maximum(self.session.run(None, {self.input: x.transpose(0, 3, 1, 2)})[0], 1e-7)).astype(np.float64)

    def score(self, log_probs: np.ndarray, texts: list[str]) -> np.ndarray:
        """(strip, text) log likelihoods."""
        sequences = [[self.index[c] for c in t] for t in texts]
        return np.stack([ctc_scores(strip, sequences) for strip in log_probs])

    def read(self, zone_bgr: np.ndarray, codes: list[str], memo: dict | None = None) -> dict:
        """`codes`: catalog codes of the matched artwork (and of close runner-ups)."""
        memo = {} if memo is None else memo

        def strips(columns, rows):
            missing = [r for r in rows if (columns, r) not in memo]
            if missing:
                memo.update({(columns, r): s for r, s in zip(missing, self.strips(zone_bgr, columns, missing))})
            return np.stack([memo[columns, r] for r in rows])
        every, half = list(range(ROWS)), list(range(0, ROWS, 2))
        # Every second row first; the ones between only while the code is open.
        code = self.read_code(strips(CODE_X, half), half, codes)
        if codes and not code['code']:
            code = self.read_code(strips(CODE_X, every), every, codes)
        row = code.pop('row')
        rows = [r for r in every if abs(r - row) <= EDITION_ROWS] if code['code'] else half
        edition = self.read_edition(strips(EDITION_X, rows))
        if edition['edition'] == 'Unlimited':
            # Nothing found: it counts only on a readable card, away from the zone's edge, after a look at every row.
            inside = code['code'] is not None and EDGE_ROWS <= row < ROWS - EDGE_ROWS
            edition = self.read_edition(strips(EDITION_X, every)) if inside else {**edition, 'edition': None}
            if edition['edition'] != 'Unlimited':  # the edition stands beside the code; elsewhere it may be effect text
                edition['edition'] = None
        return {**code, **edition}

    def read_code(self, strips: np.ndarray, rows: list[int], codes: list[str]) -> dict:
        result = {'code': None, 'key': None, 'language': None, 'margin': None, 'gap': None, 'row': 0}
        forms = {form: (printing_key(code), region) for code in codes for form, region in printed_forms(code).items()}
        if not forms:
            return result
        names = list(forms)
        scores = self.score(strips, names)
        strip, best = np.unravel_index(scores.argmax(), scores.shape)
        top, (key, region) = scores[strip, best], forms[names[best]]
        peak = scores.max(0)
        margin = top - max((s for s, n in zip(peak, names) if forms[n][0] != key), default=-1e9)
        gap = strips[strip].max(1).sum() - top
        result.update(margin=float(margin), gap=float(gap), row=rows[strip], best=names[best])
        if margin >= MIN_MARGIN and gap <= MAX_GAP:
            language = REGION_LANGUAGE[region]
            other = max((s for s, n in zip(peak, names) if forms[n][0] == key and REGION_LANGUAGE[forms[n][1]] != language), default=-1e9)
            result.update(code=names[best], key=key, language=language if top - other >= MIN_MARGIN else None)
        return result

    def read_edition(self, strips: np.ndarray) -> dict:
        texts = [(e, t) for e, ts in EDITIONS.items() for t in ts]
        scores = self.score(strips, [t for _, t in texts])
        gaps = {}
        for edition in EDITIONS:
            own = scores[:, [i for i, (e, _) in enumerate(texts) if e == edition]].max(1)
            strip = int(own.argmax())
            gaps[edition] = float(strips[strip].max(1).sum() - own[strip])
        best = min(gaps, key=lambda e: gaps[e] - EDITION_GAP[e])
        # Unlimited cards print nothing: only a zone on which every edition text is unlikely counts.
        unlimited = all(gaps[e] >= UNLIMITED_GAP[e] for e in gaps)
        return {'edition': best if gaps[best] <= EDITION_GAP[best] else 'Unlimited' if unlimited else None, 'edition_gap': gaps[best]}
