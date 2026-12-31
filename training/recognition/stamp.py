"""1st Edition stamp of Pokémon cards (contract pokemon-stamp-v1; the browser twin is web/src/recognition/stamp.ts).

Only the sets from Base Set to Neo Destiny carry the stamp, always in the same three places: left below
the artwork on Pokémon, bottom left on Trainers, top right on Energy. The stamp is compared with the median of the
references' stamps by normalised correlation. Found means 1st Edition; a readable empty place on a card
whose border shows that it is framed correctly rules it out; anything else leaves the edition open.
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
# The yellow border ends 15 to 25 pixels from the card's edge on every reference. Elsewhere the card is cut
# off or framed wrongly, and the stamp may lie outside the searched part.
BORDER_FROM, BORDER_TO, BORDER_MAX, BORDER_CHANGE = 5, 15, 32, 28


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


def region(place):
    """The looked-at part of a card of CARD size, from the nearest edge to beyond the stamp: x, y, width, height."""
    x, y = PLACES[place]
    left, top = 0 if place == 'left' else x - REACH, 0 if place == 'top' else y - REACH
    right, bottom = x + SIZE[0] + REACH, CARD[1] if place == 'bottom' else y + SIZE[1] + REACH
    return left, top, right - left, bottom - top


def window(image, place):
    x, y, width, height = region(place)
    return image[y:y + height, x:x + width]


def searched(part, place):
    """The part of a window in which the stamp is searched, without the way to the card's edge."""
    left, top = PLACES[place][0] - REACH - region(place)[0], PLACES[place][1] - REACH - region(place)[1]
    return part[top:top + SIZE[1] + 2 * REACH, left:left + SIZE[0] + 2 * REACH]


def stamp_score(image, place, forms):
    part = gray(searched(window(image, place), place))
    return max(float(cv2.minMaxLoc(cv2.matchTemplate(part, t, cv2.TM_CCOEFF_NORMED))[1]) for t in forms)


def framed(image, place):
    """Whether the yellow border beside the stamp has its usual width."""
    part = window(image, place).astype(np.float32)
    lines = {'left': part, 'bottom': part[::-1].transpose(1, 0, 2), 'top': part.transpose(1, 0, 2)}[place]
    depth = lines[REACH:-REACH].mean(axis=0)
    red, green, blue = border = depth[BORDER_FROM:BORDER_TO].mean(axis=0)
    if red < green or red - blue < 45 or green - blue < 25:
        return False
    return bool((np.abs(depth[BORDER_TO:BORDER_MAX + 1] - border).max(axis=1) > BORDER_CHANGE).any())


def readable(image, place):
    """Whether a stamp would be visible in its place."""
    part = searched(window(image, place), place)
    light = cv2.GaussianBlur(gray(part), (0, 0), 2)[REACH:-REACH, REACH:-REACH]
    low, middle, high = np.percentile(light, [5, 50, 95])
    return bool((high - low) / max(middle, 30) <= MAX_SPREAD and light.max() <= MAX_LIGHT and (part.min(axis=2) > 240).mean() <= MAX_GLARE)


def read_stamp(image, place, forms):
    """'1st Edition', 'Unlimited' or None (open)."""
    score = stamp_score(image, place, forms)
    if score >= FOUND:
        return '1st Edition'
    return 'Unlimited' if score <= ABSENT and readable(image, place) and framed(image, place) else None
