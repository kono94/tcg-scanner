"""Cardmarket products of One Piece cards, checked by release.

dotgg names a product per card version. The card code is right, the version sometimes not: tournament pack cards had the
product of the winner's card, which has the same code but another picture and its own gallery row. Bandai's card list names the release of every version ('Tournament Pack
2025 Vol. 3'), and a release lies in one Cardmarket set. Inside a set, the versions of a code have rising ids.
"""

from collections import Counter, defaultdict
import re

MIN_SHARE = 0.8  # of a release's cards in one Cardmarket set
CLOSE, APART = 3, 5  # price ratio between the markets: agreement, contradiction
MIN_COMPARED = 200  # cents; cheaper cards say nothing by their price


def card_code(card: str) -> str:
    return card.split('_')[0]


def version(card: str) -> int:
    found = re.search(r'_p(\d+)$', card)
    return int(found[1]) if found else 0


def match_onepiece_cardmarket(releases: dict[str, str], products: list[dict], listed: dict[str, int],
                              us: dict[str, float], eu: dict[int, float]) -> tuple[dict[str, int], dict[str, str]]:
    """Card id -> product, and card id -> 'confirmed', 'corrected', 'added' or 'unsure'.

    `releases`: card id -> release text. `us` (card) and `eu` (product): prices in cents of one currency.
    """
    by_id = {p['idProduct']: p for p in products}
    offered: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for p in products:
        code = re.search(r'\(([A-Z]+\d*-\d+)\)', p['name'])
        if code:
            offered[code[1]][p['idExpansion']].append(p['idProduct'])

    def agree(card, product, limit):
        a, b = us.get(card), eu.get(product)
        if not a or not b:
            return None
        return max(a, b) < MIN_COMPARED / 2 or max(a, b) / min(a, b) < limit

    groups = defaultdict(list)
    for card, release in releases.items():
        if release:
            groups[release].append(card)
    found: dict[str, int] = {}
    for cards in groups.values():
        linked = [by_id[listed[c]]['idExpansion'] for c in cards if listed.get(c) in by_id]
        home, count = Counter(linked).most_common(1)[0] if linked else (None, 0)
        if count >= 10 and count >= MIN_SHARE * len(linked):
            # A main set. Its versions of a code pair up with the products in order when there are as many.
            versions = defaultdict(list)
            for card in cards:
                versions[card_code(card)].append(card)
            for code, same in versions.items():
                ids = sorted(offered[code].get(home, ()))
                if len(ids) == len(same):
                    found.update(zip(sorted(same, key=version), ids))
            continue
        # A pack: the one set in which every card has a single product that fits the American price.
        fits = {}
        for e in {e for c in cards for e in offered[card_code(c)]}:
            single = {c: offered[card_code(c)][e][0] for c in cards if len(offered[card_code(c)].get(e, ())) == 1}
            votes = [agree(c, p, CLOSE) for c, p in single.items()]
            if votes.count(True) >= 3 and False not in votes:
                fits[e] = single
        if len(fits) == 1:
            found.update(next(iter(fits.values())))
    claimed = Counter(found.values())
    matched, how = {}, {}
    shared = Counter(listed.values())
    for card in releases:
        old, new = listed.get(card), found.get(card)
        if new and claimed[new] > 1:
            new = None
        if not new and old and shared[old] == 1 and claimed[old] == 0 and agree(card, old, CLOSE):
            new = old  # both markets agree on the listed product
        product = new or (old if claimed[old] == 0 else None)
        if not product:
            continue
        matched[card] = product
        sure = new and agree(card, new, APART) is not False
        how[card] = 'unsure' if not sure else 'confirmed' if new == old else 'corrected' if old else 'added'
    return matched, how
