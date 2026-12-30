"""The fixed pattern the user planned: diagonal corner pairs, then opposite edge pairs, then the other pairs. The lower number sends; no pair in both directions.
Open in the user's plan and chosen on adaptive training plates only: in which order the frequencies come, whether a pair gets all of them at once, and the order of the other pairs (REPORT.md, Later work 34)."""
import itertools

import numpy as np

from .core import FREQ, OPT

DIAGONAL, EDGES = [(0, 4), (2, 6)], [(1, 5), (3, 7)]; REST = [p for p in itertools.combinations(range(8), 2) if p not in DIAGONAL+EDGES]
AT = {(int(a), int(b), int(f)): o for o, (a, b, f) in enumerate(zip(OPT.tx, OPT.rx, FREQ))}
AT_ONCE, ONE_BY_ONE, GROUPS, CHANGING = 'all frequencies of a pair at once', 'one frequency after the other', 'group by group, one frequency after the other', 'the frequency changes from pair to pair'; NUMBERED, LONG, SHORT, SPREAD = 'by number', 'long first', 'short first', 'spread over the plate'


def others(order):
    """The 24 other pairs in one of four orders; equal ones by number."""
    s = np.asarray(OPT.sensors, float); far = lambda p: float(np.hypot(*(s[p[0]]-s[p[1]]))); mid = lambda p: (s[p[0]]+s[p[1]])/2
    if order == NUMBERED: return list(REST)
    if order in (LONG, SHORT): return sorted(REST, key=lambda p: (round(-far(p) if order == LONG else far(p), 3), p))
    used, left = [mid(p) for p in DIAGONAL+EDGES], list(REST); out = []
    while left: p = max(left, key=lambda p: (round(min(float(np.hypot(*(mid(p)-m))) for m in used), 3), round(far(p), 3), -left.index(p))); left.remove(p); used.append(mid(p)); out.append(p)
    return out


def pattern(way, order, first):
    """All 140 recordings (every pair and frequency once). first: number of the frequency that comes first; the others follow from low to high."""
    groups = [DIAGONAL, EDGES, others(order)]; pairs = sum(groups, []); F = [first]+[f for f in range(5) if f != first]
    if way == AT_ONCE: v = [(p, f) for p in pairs for f in F]
    elif way == ONE_BY_ONE: v = [(p, f) for f in F for p in pairs]
    elif way == GROUPS: v = [(p, f) for g in groups for f in F for p in g]
    elif way == CHANGING: v = [(p, F[(k+j) % 5]) for j in range(5) for k, p in enumerate(pairs)]
    else: raise ValueError(way)
    return [AT[(*p, f)] for p, f in v]


def variants():
    """Everything that is tried. With all frequencies at once their order hardly matters: only lowest or highest first."""
    return [dict(way=w, order=o, first=f) for w in (AT_ONCE, ONE_BY_ONE, GROUPS, CHANGING) for o in (NUMBERED, LONG, SHORT, SPREAD) for f in ((0, 4) if w == AT_ONCE else range(5))]
