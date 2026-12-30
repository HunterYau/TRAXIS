"""Two things for reading a result: the safeguard "not enough recordings", and how often the user's strict targets are met, each by itself."""
import numpy as np

NOT_ENOUGH = 'not enough recordings'; COUNTS = (3, 5, 7, 10, 12, 15, 20, 25, 30, 35); FOUND, FALSE = 80., 10.          # percent of the holes; false holes per 100 scans
FEWEST = 25          # chosen with `smallest` on 240 adaptive training plates on 2026-12-29 (repeat.py, REPORT.md, Later work 33)
TARGETS = dict(position_mm=3., width=.10, depth_mm=.2, dice=.80); E = 1e-9
NAMES = ('all holes found', 'no false hole', 'position', 'width', 'depth', 'Dice'); ALL = 'all targets'


def answer(maps, used, fewest=FEWEST):
    """maps of one scan made from `used` good recordings -> the maps, or no map at all."""
    if used < fewest: return dict(status=NOT_ENOUGH, maps=None, good_recordings=used, needed=fewest)
    return dict(status='ok', maps=maps, good_recordings=used, needed=fewest)


def smallest(table):
    """table {condition: {number of good recordings: dict(found, false_per_100)}} -> the smallest number from which on both limits always hold in every condition, or None."""
    ns = sorted(next(iter(table.values()))); good = [all(t[n]['found'] >= FOUND-E and t[n]['false_per_100'] <= FALSE+E for t in table.values()) for n in ns]; best = None
    for n, ok in zip(reversed(ns), reversed(good)):
        if not ok: break
        best = n
    return best


def targets(defects, each, false, dice):
    """One scan of a plate with holes -> {target: True, False or None}. None: position, width and depth can't be judged, because a hole is missing."""
    found = all(e is not None for e in each); v = {NAMES[0]: found, NAMES[1]: not false}
    if found: v.update({NAMES[2]: all(e[0] <= TARGETS['position_mm']+E for e in each), NAMES[3]: all(e[1] <= TARGETS['width']*d[2]+E for e, d in zip(each, defects)), NAMES[4]: all(e[2] <= TARGETS['depth_mm']+E for e in each)})
    else: v.update(dict.fromkeys(NAMES[2:5]))
    v[NAMES[5]] = dice >= TARGETS['dice']-E; v[ALL] = all(v[k] for k in NAMES); return v


def of_row(r): return targets(r['defects'], r['each'], r['facts'][2], 1-r['errors'][1])


def share(list_of_targets):
    """-> {target: percent of the scans that meet it}, position, width and depth among the scans with all holes found; and how many scans these are."""
    out = dict(scans=len(list_of_targets), scans_with_all_holes_found=sum(v[NAMES[0]] for v in list_of_targets))
    for k in (*NAMES, ALL): q = [v[k] for v in list_of_targets if v[k] is not None]; out[k] = 100*float(np.mean(q)) if q else None
    q = [k for k in NAMES if out[k] is not None]; out['fails most'] = min(q, key=lambda k: out[k]) if q else None; return out


def groups(rows, of=of_row, key=lambda r: r['plate']):
    """All plates, one-hole and two-hole plates. For two holes, "all holes found" means both; also how often exactly one and none."""
    out = {}
    for name, want in (('all plates', (1, 2)), ('one-hole plates', (1,)), ('two-hole plates', (2,))):
        R = [r for r in rows if len(r['defects']) in want]
        if not R: continue
        out[name] = dict(share([of(r) for r in R]), plates=len({key(r) for r in R}))
        if want == (2,): n = [sum(e is not None for e in r['each']) for r in R]; out[name].update({f'{w} found': 100*float(np.mean([k == i for k in n])) for i, w in enumerate(('none', 'only one', 'both'))})
    return out


def of_step(defects, step): return targets(defects, step['each'], step['false'], step['dice'])
