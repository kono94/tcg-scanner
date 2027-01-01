"""Read which printing a Yu-Gi-Oh! card is: score the known printings of the matched artwork on the image.

Contract `yugioh-printing-v2`, shared with web/src/recognition/printing.ts:
- the card is warped to 900 x 1257 (bicubic); only its zone x 30-900, y 690-1046 is kept, as JPEG quality 95;
- code lines are 40 px strips at x 520-860, edition lines at x 30-370, 18 rows in steps of 10 from y 836;
- without a code there, a readable code counts wherever it stands (wrong corners, tilted card): strips at x 560-900
  over the whole zone, slanted both ways, more of them showing it than another complete code; the edition then
  on a line of plausible slant beside it, never Unlimited;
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
ZONE = (30, 690, 870, 356)  # x, y, width, height on the warped card
ROWS, ROWS_TOP, ROW_STEP, ROW_HEIGHT = 18, 836, 10, 40
CODE_X = (520, 860)
EDITION_X = (30, 370)
WIDE_X, WIDE_STEP, SLOPES, NEAR_SLOPES = (560, 900), 20, (-0.07, 0.07), (-0.14, -0.07, 0, 0.07, 0.14)
MAX_SLOPE = 0.17  # a line this steep at most connects the code and its edition
MIN_MARGIN = 2.0
MAX_GAP = 5.0
CODE = re.compile(r'([A-Z0-9]+)-([A-Z]{1,2})?((?:SE|S|T)?\d+)$')
COMPLETE = re.compile(r'[A-Z0-9]{3,4}-[A-Z]{0,2}\d{3}$')  # a free reading that looks like a whole set code
ALIKE = str.maketrans('IOSBZ', '10582')  # letters read as the digits they look like: IOC-090 and 10C-090 are the same code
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


def beside(code: tuple) -> list[tuple]:
    """Where the edition can stand on a tilted card: every height whose line to the code is plausible, slanted like it."""
    run = code[0][0] - EDITION_X[0]
    tops = range(ZONE[1], ZONE[1] + ZONE[3] - ROW_HEIGHT + 1, ROW_STEP)
    return [(EDITION_X, top, (code[1] - top) / run) for top in tops if abs(code[1] - top) <= MAX_SLOPE * run]


class PrintingReader:
    def __init__(self, session, characters: list[str]):
        self.session, self.input = session, session.get_inputs()[0].name
        self.index, self.characters = {c: i for i, c in enumerate(characters)}, characters

    def strips(self, zone_bgr: np.ndarray, places: list[tuple]) -> np.ndarray:
        """Log probabilities (strip, time, character) of places (columns, top on the card, slope)."""
        import cv2

        def strip(columns, top, slope):
            length, x0, y0 = columns[1] - columns[0], columns[0] - ZONE[0], top - ZONE[1]
            width = round(length * 48 / ROW_HEIGHT)
            if not slope:
                return cv2.resize(zone_bgr[y0:y0 + ROW_HEIGHT, x0:x0 + length], (width, 48), interpolation=cv2.INTER_LINEAR)
            u = np.clip((np.arange(width) + 0.5) * length / width - 0.5, 0, length - 1)
            v = np.clip((np.arange(48) + 0.5) * ROW_HEIGHT / 48 - 0.5, 0, ROW_HEIGHT - 1)[:, None] + slope * (u - (length - 1) / 2)
            return cv2.remap(zone_bgr, np.broadcast_to(u + x0, v.shape).astype(np.float32), (v + y0).astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        x = [strip(*p) for p in places]
        x = (np.stack(x).astype(np.float32) / 255 - 0.5) / 0.5
        return np.log(np.maximum(self.session.run(None, {self.input: x.transpose(0, 3, 1, 2)})[0], 1e-7)).astype(np.float64)

    def free_text(self, strip: np.ndarray) -> str:
        best = strip.argmax(1)
        return ''.join(self.characters[c] for c, before in zip(best, [0, *best[:-1]]) if c and c != before)

    def score(self, log_probs: np.ndarray, texts: list[str]) -> np.ndarray:
        """(strip, text) log likelihoods."""
        sequences = [[self.index[c] for c in t] for t in texts]
        return np.stack([ctc_scores(strip, sequences) for strip in log_probs])

    def read(self, zone_bgr: np.ndarray, codes: list[str], memo: dict | None = None) -> dict:
        """`codes`: catalog codes of the matched artwork (and of close runner-ups)."""
        memo = {} if memo is None else memo

        def strips(places):
            missing = [p for p in places if p not in memo]
            if missing:
                memo.update(zip(missing, self.strips(zone_bgr, missing)))
            return np.stack([memo[p] for p in places])

        def usual(columns, rows):
            return strips([(columns, ROWS_TOP + r * ROW_STEP, 0) for r in rows])
        every, half = list(range(ROWS)), list(range(0, ROWS, 2))
        # Every second row first; the ones between only while the code is open.
        code = self.read_code(usual(CODE_X, half), half, codes)
        if codes and not code['code']:
            code = self.read_code(usual(CODE_X, every), every, codes)
        if any(map(printed_forms, codes)) and not code['code']:
            # First above the usual place, where a tilted card has it, then everywhere, then closely around the best spot.
            wide = [(WIDE_X, top, slope) for top in range(ZONE[1], ZONE[1] + ZONE[3] - ROW_HEIGHT - 11, WIDE_STEP) for slope in SLOPES]
            for stage in range(3):
                places = [p for p in wide if p[1] < ROWS_TOP] if stage == 0 else wide
                if stage == 2:
                    top = found['row'][1]
                    near = [(WIDE_X, y, slope) for y in (top - ROW_STEP, top, top + ROW_STEP) if y >= ZONE[1] for slope in NEAR_SLOPES]
                    places = wide + [p for p in near if p not in wide]
                found = self.read_code(strips(places), places, codes, anywhere=True)
                if found['code']:
                    edition = self.read_edition(strips(beside(found.pop('row'))))
                    return {**found, **edition, 'edition': None if edition['edition'] == 'Unlimited' else edition['edition'], 'wide': True}
        row = code.pop('row')
        rows = [r for r in every if abs(r - row) <= EDITION_ROWS] if code['code'] else half
        edition = self.read_edition(usual(EDITION_X, rows))
        if edition['edition'] == 'Unlimited':
            # Nothing found: it counts only on a readable card, away from the zone's edge, after a look at every row.
            inside = code['code'] is not None and EDGE_ROWS <= row < ROWS - EDGE_ROWS
            edition = self.read_edition(usual(EDITION_X, every)) if inside else {**edition, 'edition': None}
            if edition['edition'] != 'Unlimited':  # the edition stands beside the code; elsewhere it may be effect text
                edition['edition'] = None
        return {**code, **edition}

    def read_code(self, strips: np.ndarray, rows: list, codes: list[str], anywhere: bool = False) -> dict:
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
        # A strip that cuts a code in half can fit another one. Where the place is not known, the strips that show
        # it must outnumber those that show a complete other code.
        own = [i for i, n in enumerate(names) if forms[n][0] == key]
        same, spelled = scores[:, own].max(1), {names[i].translate(ALIKE) for i in own}
        shown = strips.max(2).sum(1) - same <= MAX_GAP
        clear = not anywhere or shown.sum() > sum(
            bool(COMPLETE.match(t)) and t.translate(ALIKE) not in spelled for t in map(self.free_text, strips[~shown]))
        if margin >= MIN_MARGIN and gap <= MAX_GAP and clear:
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
