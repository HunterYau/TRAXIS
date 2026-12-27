"""The simulator's own split. Every plate file says "train", "validation" or "test"; the plan behind it keeps training holes at least 7 mm away from validation and test holes.

  train       -> reconstruction_training, adaptive_training
  validation  -> reconstruction_checking, adaptive_checking
  test        -> final_test

Training plates with a hole close to a hole of the REAL test plates (split.real_test_plates) get no part at all, so no training ever sees them.

Train and validation are divided by hole position. A two-hole plate links its two positions, so linked plates stay together. verify() runs at every split and whenever plates are used.
Distances count turned and mirrored copies: all 8 copies of a position fold onto one point of one eighth of the plate, and the distance there is the distance to the nearest copy."""
import numpy as np
from scipy.spatial import cKDTree

from .core import PARTS, PLATE, seed_of

LABELS = dict(train=('reconstruction_training', 'adaptive_training'), validation=('reconstruction_checking', 'adaptive_checking'), test=('final_test',)); OLD = "OLD METHOD: these plates have no split label from the simulator, so they are divided by position only. Nothing keeps training holes 7 mm away from checking and test holes."


def labelled(plates):
    """True: every plate has a label. False: none has one (an old dataset). Anything else stops."""
    none = [p['id'] for p in plates if not p.get('split')]
    if none and len(none) < len(plates): raise SystemExit(f'{len(none)} of {len(plates)} plates have no split label, for example {none[0]}: labelled and unlabelled plates can not share a dataset')
    wrong = [p for p in plates if p.get('split') and p['split'] not in LABELS]
    if wrong: raise SystemExit(f"{wrong[0]['id']}: unknown split label {wrong[0]['split']!r}, expected one of {', '.join(LABELS)}")
    return bool(plates) and not none


def fold(xy): return np.sort(np.abs(np.asarray(xy, float).reshape(-1, 2)-PLATE/2), 1)


def holes(plates): return [(i, d) for i, p in enumerate(plates) for d in p['defects']]


def positions(plates, limit):
    """For every plate the numbers of its hole positions; the same number means the same position (within `limit` mm, also turned or mirrored). All healthy plates of one label count as one position."""
    from .store import same_places
    H = holes(plates); g = same_places([dict(defects=[d]) for _, d in H], limit); out = [set() for _ in plates]
    for (i, _), k in zip(H, g): out[i].add(k)
    return [v or {f"healthy {p.get('split')}"} for v, p in zip(out, plates)]


def nearest(A, B):
    """Smallest distance in mm between a hole of plates A and a hole of plates B -> (distance, plate of A, plate of B), or None."""
    a, b = holes(A), holes(B)
    if not a or not b: return None
    d, j = cKDTree(fold([q[:2] for _, q in b])).query(fold([q[:2] for _, q in a])); k = int(d.argmin()); return float(d[k]), A[a[k][0]]['id'], B[b[j[k]][0]]['id']


def near_real(plates, real):
    """Plates with a hole close to a hole of a real test plate, turned and mirrored copies included: {plate: number of the real hole, nearest first}. real: split.real_test_plates."""
    H = holes(plates)
    if not H or not real or not real['holes_mm']: return {}
    d, j = cKDTree(fold(real['holes_mm'])).query(fold([q[:2] for _, q in H])); out = {}
    for k in np.argsort(d, kind='stable'):
        if d[k] <= real['keep_away_mm']+1e-6: out.setdefault(plates[H[k][0]]['id'], int(j[k]))
    return out


def report_real(plates, near, real):
    P = [p for p in plates if p['id'] in near]; n = lambda s: sum(p['split'] == s for p in P); T = [p for p in P if p['split'] == 'train']; at = lambda v: ' and '.join(f'({x:g}, {y:g})' for x, y in v)
    return dict(training_plates_left_out=len(T), with_one_hole=sum(len(p['defects']) == 1 for p in T), with_two_holes=sum(len(p['defects']) == 2 for p in T), by_real_hole={at([h]): sum(near[p['id']] == i for p in T) for i, h in enumerate(real['holes_mm'])}, within_mm=real['keep_away_mm'], validation_plates_near=n('validation'), test_plates_near=n('test'), plates=sorted(p['id'] for p in T))


def verify(plates, parts, shapes, within, same, apart, real=None):
    """Stops if a label and its part disagree, a position is in two parts, a final-test shape is in another part, a training hole is less than `apart` mm from a validation or test hole, or a
    training plate has a hole near one of a real test plate (`real`).
    -> smallest distances"""
    from .store import has_new
    used = [p for p in plates if p['id'] in parts]; bad = []; labelled(used); some = lambda v: '; '.join(v[:3])+(f'; and {len(v)-3} more' if len(v) > 3 else '')
    if v := [f"{p['id']} is labelled {p['split']} but is in {parts[p['id']]}" for p in used if parts[p['id']] not in LABELS[p['split']]]: bad.append('label and part disagree: '+some(v))
    if v := [f"{p['id']} in {parts[p['id']]}" for p in used if parts[p['id']] != 'final_test' and has_new(p, shapes, within)]: bad.append('a hole shape kept for the final test is in another part: '+some(v))
    close = near_real(used, real)
    if v := [f"{p['id']} in {parts[p['id']]}" for p in used if p['split'] == 'train' and p['id'] in close]: bad.append('a training plate has a hole near a hole of a real test plate: '+some(v))
    H = holes(used); q = lambda k: used[H[k][0]]
    if H:
        if v := [f"{q(a)['id']} in {parts[q(a)['id']]} and {q(b)['id']} in {parts[q(b)['id']]}" for a, b in sorted(cKDTree(fold([d[:2] for _, d in H])).query_pairs(same+1e-6, p=np.inf)) if parts[q(a)['id']] != parts[q(b)['id']]]: bad.append('a hole position is in two parts: '+some(v))
    by = {k: [p for p in used if p['split'] == k] for k in LABELS}; at = {k: [p for p in used if parts[p['id']] == k] for k in PARTS}; out = {}
    for a, b, A, B in [(a, b, by[a], by[b]) for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))]+[(a, b, at[a], at[b]) for a, b in (LABELS['train'], LABELS['validation'])]:
        r = nearest(A, B); out[f'{a} - {b}'] = r and round(r[0], 3)
        if r and a == 'train' and r[0] < apart-1e-6: bad.append(f'a training hole is only {r[0]:.2f} mm from a {b} hole (at least {apart:g} mm, mirrored copies included): {r[1]} and {r[2]}')
    if bad: raise SystemExit('WRONG SPLIT, stopped. '+' | '.join(bad))
    return out


def break_up(ps, at, need):
    """A linked group too large for its part: grows a piece with at least `need` plates around one position, always adding the position that cuts fewest links. -> (plates of the piece, plates that link it to
    the rest), the best of 20 starting positions, or None."""
    on = {}; [on.setdefault(c, []).append(p['id']) for p in ps for c in at[p['id']]]; best = None; full = lambda t, i: at[i] <= t
    for start in sorted(on, key=lambda c: seed_of('break up', c))[:20]:
        t = {start}; near = set()
        while True:
            hit = {i for c in t for i in on[c]}; inside = {i for i in hit if full(t, i)}; near = {c for i in hit for c in at[i]}-t
            if len(inside) >= need or not near: break
            t.add(min(sorted(near), key=lambda c: sum(not full(t | {c}, i) for i in on[c])-sum(full(t | {c}, i) for i in on[c])))
        if len(inside) >= need and len(inside) < len(ps) and (best is None or len(hit)-len(inside) < len(best[1])): best = inside, hit-inside
    return best


def hand_out_evenly(groups, shares, kind, have):
    """store.hand_out with 100 different orders; keeps the one in which plates, kinds of plates and hole shapes come closest to the wanted shares."""
    from .store import hand_out
    def off(out):
        n, total = dict(have), {}
        for (k, _), v in have.items(): total[k] = total.get(k, 0)+v
        for ps, q in out:
            for p in ps:
                for k in (kind(p), *[(d[2], d[3]) for d in p['defects']]): n[k, q] = n.get((k, q), 0)+1; total[k] = total.get(k, 0)+1
        return sum((n.get((k, q), 0)-s*v)**2/(s*v) for k, v in total.items() for q, s in shares.items())
    return min((hand_out(groups, shares, kind, have, f'split {i}') for i in range(100)), key=off)


def divide(plates, old, shares, limit, most_left_out=0.):
    """-> parts, left out, hints. Plates in `old` keep their part. New plates at an old position join it, and so do the plates linked to them. A new plate that links two different parts fits in none and is left out.
    A linked group that is too large stays whole, unless at most this share of the label's plates has to be left out to break it up (split.most_left_out).
    A part with share 0 gets no new plates, except those at a position it already has."""
    from .store import same_places
    kind = lambda p: (len(p['defects']), len(p['senders'])); parts = {p['id']: old[p['id']] for p in plates if p['id'] in old}; have = {}; left, hints = [], []; at = {p['id']: c for p, c in zip(plates, positions(plates, limit))}
    def give(p, part): parts[p['id']] = part; have[kind(p), part] = have.get((kind(p), part), 0)+1
    for label, names in LABELS.items():
        mine = [p for p in plates if p['split'] == label]; where = {c: parts[p['id']] for p in mine if p['id'] in old for c in at[p['id']]}; rest = [p for p in mine if p['id'] not in old]; [give(p, old[p['id']]) for p in mine if p['id'] in old]
        if len(names) == 1: [give(p, names[0]) for p in rest]; continue
        while hit := [p for p in rest if at[p['id']] & where.keys()]:                       # outwards from the old positions, one step at a time
            for p in hit:
                to = {where[c] for c in at[p['id']] if c in where}
                if len(to) == 1: give(p, *to); where.update(dict.fromkeys(at[p['id']], *to))
                else: left.append(p['id'])
            done = {p['id'] for p in hit}; rest = [p for p in rest if p['id'] not in done]
        if not rest: continue
        if not any(shares[q] > 0 for q in names): raise SystemExit(f'{label}: the shares of {" and ".join(names)} are both 0, so {len(rest)} new plates have no part')
        by = {}; [by.setdefault(g, []).append(p) for g, p in zip(same_places(rest, limit), rest)]; G = sorted(by.values(), key=len); total = sum(shares[q] for q in names); small = min(names, key=lambda q: shares[q]); big = G[-1]
        need = round(shares[small]/total*len(mine))-sum(map(len, G[:-1]))-sum(parts.get(p['id']) == small for p in mine)
        if need > .1*shares[small]/total*len(mine) and len(big) > 1 and (cut := break_up(big, at, need)):
            if len(cut[1]) <= most_left_out*len(mine): left += sorted(cut[1]); G[-1:] = [[p for p in big if p['id'] in cut[0]], [p for p in big if p['id'] not in cut[0] | cut[1]]]
            else: hints.append(f'{label}: two-hole plates link {len(big)} of {len(mine)} plates into one group, so {small} gets too few. Leaving out {len(cut[1])} plates would break it up: split.most_left_out={np.ceil(100*len(cut[1])/len(mine))/100:g}')
        for ps, part in hand_out_evenly(G, {q: shares[q]/total for q in names if shares[q] > 0}, kind, {k: v for k, v in have.items() if k[1] in names}): [give(p, part) for p in ps]
    return parts, left, hints


def report(plates, parts, shares, limit):
    """Plates, positions, holes and shapes in every part, the largest linked group, and in words everything that is uneven."""
    from .store import same_places
    at = dict(zip((p['id'] for p in plates), positions(plates, limit))); size = lambda d: f'{d[2]:g}x{d[3]:g}'; count, uneven, links = {}, [], {}
    for q in PARTS:
        P = [p for p in plates if parts.get(p['id']) == q]; D = [size(d) for p in P for d in p['defects']]
        count[q] = dict(plates=len(P), positions=len({c for p in P for c in at[p['id']] if not isinstance(c, str)}), by_number_of_defects={str(n): sum(len(p['defects']) == n for p in P) for n in sorted({len(p['defects']) for p in plates})}, holes_by_shape={s: D.count(s) for s in sorted(set(D), key=lambda s: [float(v) for v in s.split('x')])})
    for label, names in LABELS.items():
        mine = [p for p in plates if p['split'] == label]; g = same_places(mine, limit); big = max(set(g), key=g.count) if g else None; G = [p for p, k in zip(mine, g) if k == big]; links[label] = dict(plates=len(mine), linked_groups=len(set(g)), largest_group_plates=len(G), largest_group_positions=len({c for p in G for c in at[p['id']]})); total = sum(shares[q] for q in names)
        for q in names if len(names) > 1 else ():
            s = shares[q]/total; all_ = lambda f: sum(f(count[r]) for r in names); wrong = []; off = lambda got, want, few, part: abs(got-want) > max(few, part*want); n = all_(lambda c: c['plates'])
            if off(count[q]['plates'], s*n, 1, .1): uneven += [f"{q}: {count[q]['plates']} plates, wanted {s*n:.0f}"]*all(shares[r] > 0 for r in names); s = count[q]['plates']/max(n, 1)
            if not count[q]['plates']: continue
            for k, got in count[q]['by_number_of_defects'].items():
                a = all_(lambda c: c['by_number_of_defects'][k])
                if off(got, s*a, 2, .1): wrong.append(f'{got} plates with {k} hole{"s"[:int(k) != 1]} (even would be {s*a:.0f})')
            for k in sorted({k for r in names for k in count[r]['holes_by_shape']}):
                a = all_(lambda c: c['holes_by_shape'].get(k, 0)); got = count[q]['holes_by_shape'].get(k, 0)
                if (s*a >= 1 and not got) or off(got, s*a, 2, .3): wrong.append(f'{got} holes of {k} mm (even would be {s*a:.0f})')
            if wrong: uneven.append(f"{q}: {', '.join(wrong)}")
    return count, links, uneven
