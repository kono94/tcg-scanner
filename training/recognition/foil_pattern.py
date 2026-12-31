"""Foil pattern of Legendary Collection reverse holos (contract pokemon-foil-pattern-v1).

The reverse holos of this set are covered by a firework pattern, the border included. No other set
that shares its pictures (Base Set to Team Rocket) has it, so finding the pattern settles the set and
the finish at once. A small network looks at the whole straightened card.

FOUND and ABSENT work as in set_logo.py. The reader is only asked about cards whose picture exists in
Legendary Collection; modern cards with a silver border can look like the pattern to it.
web/src/recognition/foil-pattern.ts reads with the same input and limits.
"""
import cv2
import numpy as np

from training.recognition.set_logo import decide  # noqa: F401  (same limits)

SETS = ('lc',)
# Sets with the same yellow-bordered design: what a card that is not such a reverse holo looks like.
SIMILAR = ('base1', 'base2', 'base3', 'base4', 'base5', 'lc', 'gym1', 'gym2', 'neo1', 'neo2', 'neo3', 'neo4')
INPUT = (160, 224)


def model_input(card: np.ndarray) -> np.ndarray:
    """RGB 0..255, height x width x 3, from a straightened card image."""
    return cv2.resize(card, INPUT, interpolation=cv2.INTER_AREA).astype(np.float32)
