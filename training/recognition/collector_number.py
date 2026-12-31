"""Read the collector number of a Pokemon card whose picture exists in several sets (contract pokemon-number-v1).

Base Set, Base Set 2, Legendary Collection and XY Evolutions share pictures; "4/102" or "4/130" tells them apart.
Only the numbers of the cards with that picture are looked for, with the text model of printing.py:
- the card is warped to CARD; strips of STRIP pixels are read at ROWS, on the left or the right as the set prints it;
- a strip's gap is how much less likely its best reading is when it has to contain the number somewhere, not
  next to another digit. The number with the smallest gap counts if it is at most MAX_GAP and the next number is
  MIN_MARGIN behind; otherwise the set stays open. Every second row is read first, the others while no number is clear.
web/src/recognition/collector-number.ts reads with the same strips and limits.
"""
from __future__ import annotations

import re

import numpy as np

CARD = (900, 1257)
STRIP = (340, 36)
INPUT = (453, 48)
ROWS = range(1140, 1221, 10)
LEFT, RIGHT = 20, 540
# The closest number may differ from what the strip seems to show (121 read as 122), as long as the others fit clearly
# worse. A larger gap reads more cards, but also names a number when the true version is missing from the group.
MAX_GAP = 6.0
MIN_MARGIN = 3.0
# Since Sword & Shield both parts have three digits; since Sun & Moon the number stands on the left.
PADDED = re.compile(r'(swsh|sv|me)\d')
ON_THE_LEFT = re.compile(r'(sm|swsh|sv|me)\d')


def printed_number(card_id: str, totals: dict[str, int]) -> str | None:
    """As printed, e.g. 4/102 or 022/131; None for promos and special numberings, which are not read."""
    group, _, number = card_id.rpartition('-')
    if not number.isdigit() or group not in totals or group.endswith('p'):
        return None
    width = 3 if PADDED.match(group) else 1
    return f'{int(number):0{width}}/{totals[group]:0{width}}'


def on_the_left(card_id: str) -> bool:
    return bool(ON_THE_LEFT.match(card_id))


def gap(log_probs: np.ndarray, labels: list[int], digits: list[int]) -> float:
    """Viterbi over (free text, labels, free text); `log_probs` is (time, classes), class 0 the CTC blank.

    The text before must not end with a digit and the text after not start with one, blanks between or not.
    """
    cost = log_probs - log_probs.max(1, keepdims=True)
    blank, digit, other = cost[:, 0], cost[:, digits].max(1), np.delete(cost, [0, *digits], 1).max(1)
    sequence = [x for label in labels for x in (0, label)][1:]
    n = len(sequence)
    states, ends_free, ends_digit, closed, after = np.full(n, -np.inf), 0.0, -np.inf, -np.inf, -np.inf
    for t in range(len(cost)):
        moved = np.full(n, -np.inf)
        moved[0] = max(states[0], ends_free) + cost[t, sequence[0]]
        for s in range(1, n):
            best = max(states[s], states[s - 1])
            if s > 1 and s % 2 == 0 and sequence[s] != sequence[s - 2]:
                best = max(best, states[s - 2])
            moved[s] = best + cost[t, sequence[s]]
        after = max(after, max(closed, states[-1]) + other[t])
        closed = max(closed, states[-1]) + blank[t]
        ends_free, ends_digit = (max(ends_free + max(blank[t], other[t]), ends_digit + other[t]),
                                 max(ends_free + digit[t], ends_digit + max(blank[t], digit[t])))
        states = moved
    return float(-max(after, closed, states[-1]))


class NumberReader:
    def __init__(self, session, characters: list[str]):
        self.session, self.input = session, session.get_inputs()[0].name
        self.index = {c: i for i, c in enumerate(characters)}
        self.digits = [self.index[c] for c in '0123456789']

    def strips(self, card_bgr: np.ndarray, x: int, rows) -> np.ndarray:
        import cv2
        part = [cv2.resize(card_bgr[y:y + STRIP[1], x:x + STRIP[0]], INPUT, interpolation=cv2.INTER_LINEAR) for y in rows]
        batch = np.stack(part).astype(np.float32).transpose(0, 3, 1, 2) / 127.5 - 1
        return np.log(np.maximum(self.session.run(None, {self.input: batch})[0], 1e-7)).astype(np.float64)

    def read(self, card_bgr: np.ndarray, numbers: dict[str, bool]) -> dict:
        """`numbers`: printed number -> whether it stands on the left."""
        gaps = dict.fromkeys(numbers, np.inf)
        for rows in (ROWS[::2], ROWS[1::2]):
            strips = {left: self.strips(card_bgr, LEFT if left else RIGHT, rows) for left in set(numbers.values())}
            for n, left in numbers.items():
                gaps[n] = min(gaps[n], *(gap(s, [self.index[c] for c in n], self.digits) for s in strips[left]))
            best, *others = sorted(gaps, key=gaps.get)
            margin = gaps[others[0]] - gaps[best] if others else np.inf
            if gaps[best] <= MAX_GAP and margin >= MIN_MARGIN:
                return {'number': best, 'gap': gaps[best], 'margin': margin}
        return {'number': None, 'gap': gaps[best], 'margin': margin}
