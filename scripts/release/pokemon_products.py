"""Cardmarket products of English Pokémon cards, matched instead of trusted.

TCGdex names a Cardmarket product per card, but about one in twenty belongs to another card with the same name.
Cardmarket's product list has names and attacks, no card numbers; inside a set its ids rise with the card number.
So a card's product has its name and attacks and lies between the products of its neighbours.
"""

import bisect
from collections import Counter, defaultdict
import re

# A product whose price fits TCGplayer's this many times worse than the listed one is not taken instead of it.
MAX_WORSE = 2
# Products added one after the other have ids at most this far apart.
NEXT = 5
# A product of our own finding is doubted when the two markets differ more than this.
MAX_RATIO = 10
MIN_COMPARED = 100  # cents; below, ratios are noise


def plain(text: str) -> str:
    text = text.lower().replace('delta species', '')
    for a, b in (('é', 'e'), ('δ', ''), ('★', 'star'), ('♀', 'f'), ('♂', 'm'), ('&', 'and')):
        text = text.replace(a, b)
    return re.sub(r'[^a-z0-9]', '', text)


def product_name(name: str) -> str:
    """Card name of a product like 'Dragonite Lv.55 (Delta Species) [Slam | Rage]'."""
    name = re.sub(r'\s+Lv\.\s*\w+', '', re.sub(r'\s*\[.*$', '', name))
    return plain(re.sub(r'\s*\((?!.*Delta).*?\)', '', name))


def product_moves(name: str) -> set[str]:
    found = re.search(r'\[(.*?)\]', name)
    return {plain(m) for m in found[1].split('|')} if found else set()


def rising(rows: list[tuple[str, set[int]]]) -> dict[str, int]:
    """Longest run of cards, each with one of its products, in which the ids rise."""
    tail: list[int] = []
    nodes: list[tuple] = []
    for card, ids in rows:
        for product in sorted(ids, reverse=True):
            at = bisect.bisect_left(tail, product)
            node = (product, card, nodes[at - 1] if at else None)
            tail[at:at + 1], nodes[at:at + 1] = [product], [node]
    chain, node = {}, nodes[-1] if nodes else None
    while node:
        chain[node[1]], node = node[0], node[2]
    return chain


def candidates(names: dict[str, str], products: list[dict], listed: dict[str, int]) -> tuple[dict, dict]:
    """Cards by set in order of their number, and per set its products by name."""
    by_id = {p['idProduct']: p for p in products}
    by_expansion: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    where = defaultdict(set)
    for p in products:
        by_expansion[p['idExpansion']][product_name(p['name'])].append(p['idProduct'])
        where[product_name(p['name'])].add(p['idExpansion'])
    sets = defaultdict(list)
    for card in names:
        release, number = card.rsplit('-', 1)
        parts = re.fullmatch(r'([A-Za-z]*)(\d+)([a-z]?)', number)
        if parts:
            sets[release].append(((parts[1], int(parts[2]), parts[3]), card))
    contents = {}
    for release, cards in sets.items():
        wanted = Counter(plain(names[c]) for _, c in cards)
        linked = Counter(by_id[listed[c]]['idExpansion'] for _, c in cards if listed.get(c) in by_id)
        # The Cardmarket set with the most of the names; of equal ones the one linked most, then the smaller one.
        rank = {e: (sum(min(n, len(by_expansion[e].get(name, ()))) for name, n in wanted.items()), linked[e],
                    -sum(map(len, by_expansion[e].values()))) for e in {e for name in wanted for e in where[name]}}
        contents[release] = by_expansion[max(rank, key=rank.get)] if rank else {}
    return {r: [c for _, c in sorted(cards)] for r, cards in sets.items()}, contents


def ambiguous(names: dict[str, str], products: list[dict], listed: dict[str, int]) -> set[str]:
    """Cards whose name fits several products of their set; only these need their attacks."""
    sets, contents = candidates(names, products, listed)
    return {c for release, cards in sets.items() for c in cards if len(contents[release].get(plain(names[c]), ())) > 1}


def by_order(rows: list[tuple[str, set[int]]]) -> dict[str, int]:
    """The product of each card that its neighbours leave, or that directly follows one of them."""
    chain = rising(rows)
    place = [chain.get(card) for card, _ in rows]
    below, above, low, high = [], [], None, None
    for p in place:
        below.append(low)
        low = p or low
    for p in reversed(place):
        above.append(high)
        high = p or high
    found = {}
    for (card, ids), lo, hi in zip(rows, below, reversed(above)):
        fitting = [p for p in ids if (lo is None or p > lo) and (hi is None or p < hi)]
        if len(fitting) > 1:
            away = sorted((min(abs(p - n) for n in (lo, hi) if n is not None), p) for p in fitting) if (lo or hi) else []
            fitting = [away[0][1]] if away and away[0][0] <= NEXT and away[1][0] > NEXT * 3 else []
        if len(fitting) == 1:
            found[card] = fitting[0]
    return found


def settle_with_reports(matched: dict[str, int], how: dict[str, str], listed: dict[str, int], reports: dict, known: set[int],
                        us: dict[str, float], eu: dict[int, float]) -> None:
    """Second opinion from a published comparison of TCGdex's products with CardTrader's.

    `right` names the product of cards TCGdex has wrong, `wrong` further wrong ones without the right product. A listed
    product it does not mention holds, unless another card has it or the markets contradict each other on it.
    """
    right = {c: p for c, p in reports.get('right', {}).items() if c in how and p in known and how[c] != 'looked up'}
    open_or_other = {c: p for c, p in right.items() if how[c] == 'unsure' or matched.get(c) != p}
    owner = {p: c for c, p in matched.items() if how[c] != 'unsure' and c not in open_or_other}
    for card, product in open_or_other.items():
        if product not in owner and Counter(right.values())[product] == 1:
            matched[card], how[card], owner[product] = product, 'reported', card
    shared = Counter(listed.values())
    for card, state in list(how.items()):
        product = listed.get(card)
        if state != 'unsure' or not product or card in right or card in reports.get('wrong', ()):
            continue
        a, b = us.get(card), eu.get(product)
        contradicting = a and b and max(a, b) >= MIN_COMPARED and max(a, b) > MAX_RATIO * min(a, b)
        if product in known and product not in owner and shared[product] == 1 and not contradicting:
            matched[card], how[card], owner[product] = product, 'confirmed', card
    for card, product in list(matched.items()):
        if how[card] == 'unsure' and product in owner:
            del matched[card]


def match_pokemon_cardmarket(names: dict[str, str], products: list[dict], listed: dict[str, int], moves: dict[str, list[str]],
                             us: dict[str, float], eu: dict[int, float], fixed: dict[str, int] | None = None) -> tuple[dict[str, int], dict[str, str]]:
    """Card id -> product, and card id -> how it was decided: 'confirmed', 'corrected', 'added' or 'unsure'.

    `listed`: TCGdex's products. `moves`: attack and ability names of ambiguous cards. `us` (card) and `eu`
    (product): prices in cents of one currency; they only cast doubt, they never pick a product.
    `fixed`: products a person looked up; they are taken as they are and leave the others fewer choices.
    """
    by_id = {p['idProduct']: p for p in products}
    fixed = fixed or {}
    settled = set(fixed.values())
    sets, contents = candidates(names, products, listed)
    found: dict[str, int] = {}
    choices: dict[str, set[int]] = {}
    for release, cards in sets.items():
        for card in cards:
            ids = set(contents[release].get(plain(names[card]), ()))
            known = {plain(m) for m in moves.get(card, ())}
            if known and len(ids) > 1:
                same = {p: len(product_moves(by_id[p]['name']) & known) / max(1, len(product_moves(by_id[p]['name']) | known)) for p in ids}
                ids = {p for p in ids if same[p] == max(same.values())}
            choices[card] = {fixed[card]} if card in fixed else ids - settled
        kinds = defaultdict(list)
        for card in cards:
            kinds[re.match(r'[A-Za-z]*', card.rsplit('-', 1)[1])[0]].append(card)
        done: dict[str, int] = {}
        for _ in range(3):  # a product found for one card is no choice for the others
            owner = {p: c for c, p in done.items()}
            left = {c: {p for p in choices[c] if owner.get(p, c) == c} for c in cards}
            step = {}
            for group in kinds.values():
                step.update(by_order([(c, left[c]) for c in group]))
            step.update({c: next(iter(left[c])) for c in cards if len(left[c]) == 1})
            claimed = Counter(step.values())
            step = {c: p for c, p in step.items() if claimed[p] == 1}
            if step == done:
                break
            done = step
        promo = release.endswith('p')  # reissued promos: several products, and their order says little
        found.update({c: p for c, p in done.items() if not promo or len(choices[c]) == 1})

    def gap(card, product):
        a, b = us.get(card), eu.get(product)
        return max(a, b) / min(a, b) if a and b and max(a, b) >= MIN_COMPARED else None

    matched, how = {}, {}
    taken, shared = set(found.values()) | settled, Counter(listed.values())
    for card in names:
        old, new = listed.get(card), found.get(card)
        if card in fixed:
            matched[card], how[card] = fixed[card], 'looked up'
            continue
        if new and old and new != old and old not in taken and shared[old] == 1:
            before, after = gap(card, old), gap(card, new)
            if before and after and after > before * MAX_WORSE:
                new = None
        if new and new != old and (gap(card, new) or 0) > MAX_RATIO:
            how[card] = 'unsure'  # the shops contradict each other on a product nobody else named
            continue
        if new:
            matched[card], how[card] = new, 'confirmed' if new == old else 'corrected' if old else 'added'
        elif old and (old in taken or shared[old] > 1):
            how[card] = 'unsure'  # another card's product
        elif old:
            matched[card] = old
            how[card] = 'confirmed' if choices.get(card) == {old} else 'unsure'
    return matched, how
