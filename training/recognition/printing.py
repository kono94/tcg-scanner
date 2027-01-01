"""Read which printing a Yu-Gi-Oh! card is: score the known printings of the matched artwork on the image.

Contract `yugioh-printing-v3`, shared with web/src/recognition/printing.ts:
- the card is warped to 900 x 1257 (bicubic); only its zone x 30-900, y 690-1046 is kept, as JPEG quality 95;
- print_line.py finds where code and edition can stand: short texts of the text detector, then the gaps between
  picture frame and text box; only there strips of 340 x 40 px are read, slanted like the line, until a code is found;
- the edition is read at the left end of the line of the code;
- each strip is resized to 48 px height and read by the CTC model of scripts/release/build_printing_reader.py;
- every printed form of every candidate code gets its CTC log likelihood; the best strip counts.

A code is accepted only when it beats the next printing by MIN_MARGIN and is nearly as likely as the best
free reading of the same strip (MAX_GAP): otherwise the card may be a printing the catalog does not list.
Thresholds were set on the development split of datasets/review/phone-printings/2026-12-25.json.
"""
from __future__ import annotations

import re

import numpy as np

from training.recognition.print_line import REFERENCE_X, gaps, text_boxes

CARD = (900, 1257)
ZONE = (30, 690, 870, 356)  # x, y, width, height on the warped card
STRIP_WIDTH, ROW_HEIGHT = 340, 40
EDITION_X = 30
CODE_WIDTH, CODE_FROM = (70, 270), 520  # a detected text this wide whose middle lies right of CODE_FROM can be the code
# Gaps to read and how: (which, left edge of the strip, offsets), tried in this order while the code is open.
GAP_STAGES = ((slice(0, 3), 540, (0,)), (slice(0, 3), 560, (-5, 5)), (slice(3, 6), 540, (0,)))
# A code that is nearly accepted is read again closely around its strip: shifts of left edge, height and slope.
NEARLY, CLOSER = 10.0, ((-20, 0, 0), (-40, 0, 0), (0, -3, 0), (0, 3, 0), (-20, 0, -0.03), (-20, 0, 0.03))
PRINT_OFFSET = -3  # the print stands a little above the middle of the gap
SAME_LINE = 10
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
# ... and only on a card whose line is where a card with right corners has it; elsewhere the edition may be cut off.
USUAL_LINE, USUAL_SLOPE = (876, 1006), 0.08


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


def strip_on(line: tuple[float, float], left: int, offset: float = 0) -> tuple[int, int, float]:
    """The strip (left, top in its middle, slope) whose middle runs along a line."""
    return left, int(np.floor(line[0] + offset - ROW_HEIGHT / 2 + line[1] * (left + STRIP_WIDTH / 2 - REFERENCE_X) + 0.5)), line[1]


class PrintingReader:
    def __init__(self, session, characters: list[str], detector=None):
        self.detector = detector
        self.session, self.input = session, session.get_inputs()[0].name
        self.index, self.characters = {c: i for i, c in enumerate(characters)}, characters

    def strips(self, zone_bgr: np.ndarray, places: list[tuple]) -> np.ndarray:
        """Log probabilities (strip, time, character) of places (left, top in the middle, slope)."""
        import cv2
        width = round(STRIP_WIDTH * 48 / ROW_HEIGHT)
        u = np.clip((np.arange(width) + 0.5) * STRIP_WIDTH / width - 0.5, 0, STRIP_WIDTH - 1)
        level = np.clip((np.arange(48) + 0.5) * ROW_HEIGHT / 48 - 0.5, 0, ROW_HEIGHT - 1)[:, None]

        def strip(left, top, slope):
            v = level + slope * (u - (STRIP_WIDTH - 1) / 2) + top - ZONE[1]
            return cv2.remap(zone_bgr, np.broadcast_to(u + left - ZONE[0], v.shape).astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        x = (np.stack([strip(*p) for p in places]).astype(np.float32) / 255 - 0.5) / 0.5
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
            missing = [p for p in dict.fromkeys(places) if p not in memo]
            if missing:
                memo.update(zip(missing, self.strips(zone_bgr, missing)))
            return np.stack([memo[p] for p in places])
        texts = text_boxes(self.detector, zone_bgr, ZONE[:2]) if self.detector else []
        lines = gaps(zone_bgr, ZONE[:2])
        code, line = {'code': None, 'key': None, 'language': None}, None
        if any(map(printed_forms, codes)):
            tried: dict[tuple, tuple[float, float]] = {}  # strip -> its line
            for left, right, height, slope in texts:
                middle = (left + right) / 2
                if CODE_WIDTH[0] <= right - left <= CODE_WIDTH[1] and middle > CODE_FROM and abs(slope) < 0.25:
                    own = (height + slope * (REFERENCE_X - middle), slope)
                    # The gap around a text knows its slope better than the short text itself.
                    near = next((g for g in lines if abs(g[0] + PRINT_OFFSET - own[0]) <= SAME_LINE), None)
                    tried[strip_on(own, int(np.floor(min(560, max(480, middle - STRIP_WIDTH / 2)))))] = (near[0] + PRINT_OFFSET, near[1]) if near else own
            stages = [{}, *({strip_on(g, left, PRINT_OFFSET + d): (g[0] + PRINT_OFFSET, g[1]) for g in lines[which] for d in offsets}
                            for which, left, offsets in GAP_STAGES)]
            for stage in stages:
                tried = {**stage, **tried}
                if tried:
                    code = self.read_code(strips(list(tried)), list(tried), codes)
                if not code['code'] and code.get('gap') is not None and code['gap'] <= NEARLY and code['margin'] >= MIN_MARGIN:
                    left, top, slope = code['row']
                    tried.update({(left + x, top + y, slope + turn): tried[code['row']] for x, y, turn in CLOSER})
                    code = self.read_code(strips(list(tried)), list(tried), codes)
                if code['code']:
                    line = tried[code['row']]
                    break
        if not line:
            edition = self.read_edition(strips([strip_on(g, EDITION_X, PRINT_OFFSET) for g in lines[:3]]))
            return {**code, **edition, 'edition': None if edition['edition'] == 'Unlimited' else edition['edition']}
        edition = self.read_edition(strips([strip_on(line, EDITION_X)]))
        if edition['edition'] in (None, 'Unlimited'):
            edition = self.read_edition(strips([strip_on(line, EDITION_X, d) for d in (0, -8, 8)]))
        if edition['edition'] == 'Unlimited':
            # Nothing found: it counts only where an edition would have been seen, and no text was.
            usual = USUAL_LINE[0] <= line[0] <= USUAL_LINE[1] and abs(line[1]) <= USUAL_SLOPE
            text = any(left < EDITION_X + STRIP_WIDTH and abs(height - line[0] - line[1] * ((left + right) / 2 - REFERENCE_X)) <= SAME_LINE
                       for left, right, height, _ in texts)
            if not usual or text:
                edition['edition'] = None
        return {**code, **edition}

    def read_code(self, strips: np.ndarray, places: list, codes: list[str]) -> dict:
        result = {'code': None, 'key': None, 'language': None, 'margin': None, 'gap': None, 'row': None}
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
        result.update(margin=float(margin), gap=float(gap), row=places[strip], best=names[best])
        # A strip that cuts a code in half can fit another one: the strips that show it must outnumber those that show
        # a complete other code.
        own = [i for i, n in enumerate(names) if forms[n][0] == key]
        same, spelled = scores[:, own].max(1), {names[i].translate(ALIKE) for i in own}
        shown = strips.max(2).sum(1) - same <= MAX_GAP
        clear = shown.sum() > sum(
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
