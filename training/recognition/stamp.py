"""1st Edition stamp of Pokémon cards (contract pokemon-stamp-v1; the browser twin is web/src/recognition/stamp.ts).

Only the sets from Base Set to Neo Destiny carry the stamp, always in the same three places: left below
the artwork on Pokémon, bottom left on Trainers, top right on Energy. The stamp is compared with the median of the
references' stamps by normalised correlation. Found means 1st Edition; a readable empty place rules it
out; a place with glare, or a result in between, leaves the edition open.
"""

import cv2
import numpy as np

SETS = ('base1', 'base2', 'base3', 'base5', 'gym1', 'gym2', 'neo1', 'neo2', 'neo3', 'neo4')
CARD = (630, 880)
SIZE = (52, 49)
# Upper left corner of the stamp on the card, and how far it is searched around it.
PLACES = {'left': (29, 458), 'bottom': (108, 775), 'top': (521, 47)}
REACH = 22
SCALES = (0.94, 1.0, 1.06)
BLURS = (0.0, 1.6)
FOUND, ABSENT = 0.82, 0.6
# An empty place counts only where a stamp would show: evenly lit, not bright, hardly a blown-out pixel.
# On simulated glare one hidden stamp in several hundred passes; on clean cards four of five places do.
MAX_SPREAD, MAX_LIGHT, MAX_GLARE = 0.35, 220, 0.02


def gray(image):
    """Luma of an RGB image, as float."""
    return image.astype(np.float32) @ np.float32([0.299, 0.587, 0.114])


def templates(template):
    out = []
    for scale in SCALES:
        size = round(SIZE[0] * scale), round(SIZE[1] * scale)
        t = cv2.resize(template, size, interpolation=cv2.INTER_LINEAR)
        out += [cv2.GaussianBlur(t, (0, 0), blur) if blur else t for blur in BLURS]
    return out


def window(image, place):
    """The searched part of an RGB card of CARD size."""
    x, y = PLACES[place]
    return image[y - REACH:y + SIZE[1] + REACH, x - REACH:x + SIZE[0] + REACH]


def stamp_score(image, place, forms):
    part = gray(window(image, place))
    return max(float(cv2.minMaxLoc(cv2.matchTemplate(part, t, cv2.TM_CCOEFF_NORMED))[1]) for t in forms)


def readable(image, place):
    """Whether a stamp would be visible in its place."""
    part = window(image, place)
    light = cv2.GaussianBlur(gray(part), (0, 0), 2)[REACH:-REACH, REACH:-REACH]
    low, middle, high = np.percentile(light, [5, 50, 95])
    return bool((high - low) / max(middle, 30) <= MAX_SPREAD and light.max() <= MAX_LIGHT and (part.min(axis=2) > 240).mean() <= MAX_GLARE)


def read_stamp(image, place, forms):
    """'1st Edition', 'Unlimited' or None (open)."""
    score = stamp_score(image, place, forms)
    if score >= FOUND:
        return '1st Edition'
    return 'Unlimited' if score <= ABSENT and readable(image, place) else None
